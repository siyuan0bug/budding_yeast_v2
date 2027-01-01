"""Prepare, preview, run or verify the 5k to 30k common-round benchmark."""
from contextlib import ExitStack
from datetime import datetime, timezone
import csv
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from budding_yeast_v2.scripts.launch.common_rounds_30k import (
    BATCH as QUEUE_DIR, COMMON_FILES, CONFIG, RUN_ROOT as OUTPUT,
    SCHEDULE, SEEDS, LHS_SPEC, SHARED as PROTOCOL_ROOT, expected_files, prepare, verify_result,
)
from budding_yeast_v2.data.dataset_archive import atomic_json
from budding_yeast_v2.utils.experiments.memory_guard import BatchMemoryGuard
from budding_yeast_v2.utils.experiments.resources import memory_status
from budding_yeast_v2.utils.sampling.layout import profile
from budding_yeast_v2.scripts.launch.round_evidence import POOL_METHODS, GENERATED_METHODS, check_identity

PYTHON = '/home/users/zsy/.conda/envs/neuralop/bin/python'
PROFILE = profile(CONFIG)
GPUS = (0, 1, 2, 3)
GPU_CAPACITY = {gpu: 3 for gpu in GPUS}
MAX_TOTAL_JOBS = sum(GPU_CAPACITY.values())
MAX_ODE_GEN_JOBS = 5
NTK_FREE_GPU_MIB = 24576  # Full trace-kernel selection reserved ~18 GiB in the standalone probe.
STAGGER_SECONDS = 25.0
MIN_DISK_GIB = 20
MAX_LOAD_PER_CPU = 3.5
MIN_FREE_RAM_GIB = 100
MIN_FREE_GPU_MIB = 10000

POOLS = ('lhs',)
METHODS = tuple(('continual', method) for method in POOL_METHODS + GENERATED_METHODS)
ODE_METHODS = frozenset(GENERATED_METHODS)


# Keep the cross-process semaphore stable when the dispatch limit changes.
SLOT_COUNT = 12


def runtime_limits():
    """Optional, read on every scheduling tick. An invalid file pauses new work."""
    path = QUEUE_DIR / 'runtime.json'
    try:
        data = json.loads(path.read_text())
    except FileNotFoundError:
        data = {}
    if not isinstance(data, dict) or data.keys() - {'total', 'ode', 'per_gpu'}:
        raise ValueError('Expected total, ode and per_gpu')
    caps = data.get('per_gpu', {})
    if not isinstance(caps, dict) or caps.keys() - {str(i) for i in GPUS}:
        raise ValueError('Invalid GPU index')

    def limit(x, maximum):
        if type(x) is not int or not 0 <= x <= maximum:
            raise ValueError(f'Expected integer in [0,{maximum}]')
        return x
    return (limit(data.get('total', MAX_TOTAL_JOBS), SLOT_COUNT),
            limit(data.get('ode', MAX_ODE_GEN_JOBS), MAX_ODE_GEN_JOBS),
            {i: limit(caps.get(str(i), GPU_CAPACITY[i]), SLOT_COUNT) for i in GPUS})


def busy(directory):
    """A live flock, not the presence of a persistent lock file, indicates ownership."""
    try:
        with (directory/'.run.lock').open('rb') as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
    except FileNotFoundError:
        pass
    return False


def task_dir(task):
    return task_output_dir(task['pool'], task['seed'], task['kind'], task['method'])


def ownership_conflict(job):
    """Check this launch only, including the race between probing and worker startup."""
    if 'log_offset' not in job:
        return False
    try:
        with Path(job['log_fh'].name).open('rb') as handle:
            handle.seek(max(job['log_offset'], os.fstat(handle.fileno()).st_size - 4096))
            marker = f"RuntimeError: Another process owns {task_dir(job['task'])}"
            return marker in handle.read().decode(errors='replace').splitlines()
    except OSError:
        return False


def phase(directory):
    try:
        with (directory / 'train.log').open('rb') as f:
            f.seek(max(0, os.fstat(f.fileno()).st_size - 16384))
            lines = f.read().decode(errors='replace').splitlines()
    except OSError:
        return 'starting'
    for line in reversed(lines):
        if '[WAIT]' in line:
            return 'waiting_resource'
        if 'evaluation |' in line or '[COMPLETE]' in line:
            return 'evaluating'
        if 'ODE queries' in line or 'selection |' in line:
            return 'sampling'
        if '[Epoch ' in line or 'stage training |' in line:
            return 'training'
        if 'Loading dataset' in line or 'Loaded successfully' in line:
            return 'loading'
    return 'starting'


def eligible_gpus(method, gpus, running, free_vram, capacities=None):
    capacities = GPU_CAPACITY if capacities is None else capacities
    choices = []
    ntk = 'ntk_minvar_ll'
    needed = NTK_FREE_GPU_MIB if method == ntk else MIN_FREE_GPU_MIB
    for gpu in gpus:
        active = [r['task']['method'] for r in running if r['gpu'] == gpu]
        if len(active) >= capacities[gpu] or free_vram.get(gpu, 0) < needed:
            continue
        if ntk in active or (method == ntk and active):
            continue
        # Charge one local job per 40 points of current GPU utilization.
        utilization = getattr(free_vram, 'utilization', {}).get(gpu, 0)
        choices.append((len(active) + utilization / 40, -free_vram[gpu], gpu))
    return [gpu for _, _, gpu in sorted(choices)]


def choose_job(pending, gpus, running, free_vram, limits=None):
    total, ode, capacities = limits or (MAX_TOTAL_JOBS, MAX_ODE_GEN_JOBS, GPU_CAPACITY)
    if len(running) >= total:
        return None
    ode_running = sum(r['task']['method'] in ODE_METHODS for r in running)
    for task in pending:
        if task['method'] in ODE_METHODS and ode_running >= ode:
            continue
        available = eligible_gpus(task['method'], gpus, running, free_vram, capacities)
        if available:
            return task, available[0]
    return None


def now_iso():
    return datetime.now(timezone.utc).astimezone().strftime('%Y-%m-%d %H:%M:%S')


def host_blockers():
    limits = dict(ram=MIN_FREE_RAM_GIB, disk=MIN_DISK_GIB)
    readings = dict(ram=memory_status()[1] / 2**30, disk=shutil.disk_usage(QUEUE_DIR).free / 2**30)
    reasons = [f'{k}={v:.1f}GiB' for k, v in readings.items() if v < limits[k]]
    load = os.getloadavg()[0] / len(os.sched_getaffinity(0))
    if load > MAX_LOAD_PER_CPU:
        reasons.append(f'load/cpu={load:.2f}')
    return reasons


def admission(pending, gpus, running):
    try:
        reasons = host_blockers()
        if reasons:
            return None, ', '.join(reasons)
        job = choose_job(pending, gpus, running, gpu_free_mib(), runtime_limits())
        return job, '' if job else 'runtime limit, GPU memory, occupied card or ODE limit'
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        return None, f'resource probe unavailable: {error}'


class DeviceMemory(dict):
    def __init__(self):
        super().__init__()
        self.utilization = {}


def gpu_free_mib():
    out = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,memory.free,utilization.gpu', '--format=csv,noheader,nounits'],
        text=True, timeout=15,
    )
    free = DeviceMemory()
    for line in out.strip().splitlines():
        idx, mib, util = [x.strip() for x in line.split(',')]
        free[int(idx)] = int(mib)
        free.utilization[int(idx)] = int(util) if util.isdigit() else 100
    return free


def task_output_dir(pool, seed, kind, method):
    from budding_yeast_v2.utils.sampling.layout import method_name
    return OUTPUT / 'fno' / pool / method_name(method, kind='continual_rounds') / PROFILE / f'seed_{seed}'


def is_completed(pool, seed, kind, method):
    d = task_output_dir(pool, seed, kind, method)
    if (d / 'completion.json').exists() or (d / '_state/completion.json').exists():
        verify_result(d, method)
        return True
    if (d/'config.json').exists() or (d/'_state').exists():
        check_identity(d, method, PROTOCOL_ROOT/f'seed_{seed}', SCHEDULE, LHS_SPEC)
    return False


def build_command(pool, seed, kind, method, gpu=0):
    proto = PROTOCOL_ROOT / f'seed_{seed}'
    base = [PYTHON, '-m', 'budding_yeast_v2.utils.sampling.benchmark.cli', kind]
    # Each child process gets its own CUDA_VISIBLE_DEVICES=<physical_gpu>, so local ordinal is always cuda:0.
    cmd = base + ['--protocol', str(proto), '--pool', pool, '--method', method,
                  '--continual-config', str(QUEUE_DIR/'schedule.json'), '--output', str(OUTPUT), '--device', 'cuda:0', '--plots']
    if pool == 'lhs':
        cmd += ['--lhs-config', str(LHS_SPEC)]
    return cmd


def make_env(gpu=None):
    env = os.environ.copy()
    env.update({
        'PYTHONPATH': str(REPO),
        'CUDA_VISIBLE_DEVICES': str(gpu) if gpu is not None else ','.join(map(str, GPUS)),
        'CUDA_DEVICE_ORDER': 'PCI_BUS_ID',
        'OMP_NUM_THREADS': '2',
        'MKL_NUM_THREADS': '2',
        'OPENBLAS_NUM_THREADS': '2',
        'NUMEXPR_NUM_THREADS': '2',
        'SAMPLING_PLOT_WORKERS': '2',
        'SAMPLING_ORACLE_CACHE_CHUNKS': '2',
        'SAMPLING_IO_GUARD_POLICY': 'disk_correlated',
        'SAMPLING_MAX_IO_PSI': '5',
        'SAMPLING_MAX_MEMORY_PSI': '1',
        'SAMPLING_MEMORY_PRESSURE_POLICY': 'available',
        'SAMPLING_IO_ADMISSION': 'strict',
        'SAMPLING_MAX_LOAD_PER_CPU': str(MAX_LOAD_PER_CPU),
        'SAMPLING_IO_CONCURRENCY': '2',
        'SAMPLING_MIN_AVAILABLE_GIB': str(MIN_FREE_RAM_GIB),
        'SAMPLING_MAX_TOTAL_JOBS': str(SLOT_COUNT),
        'SAMPLING_SCORING_CONCURRENCY': '3',
        'WANDB_MODE': 'offline',
    })
    return env


def write_status(tasks, running):
    for r in running:
        task = r['task']
        task['phase'] = phase(task_dir(task))
    summary = {
        'updated_at': now_iso(),
        'counts': {
            'total': len(tasks),
            'done': sum(1 for t in tasks if t['status'] in ('done', 'skipped_done')),
            'running': len(running),
            'pending': sum(1 for t in tasks if t['status'] == 'pending'),
            'failed': sum(1 for t in tasks if t['status'] == 'failed'),
        },
        'running': [
            {'id': r['task']['id'], 'gpu': r['gpu'], 'pid': r['proc'].pid, 'started': r['started']}
            for r in running
        ],
        'tasks': tasks,
    }
    tmp = QUEUE_DIR / 'queue_status.json.tmp'
    tmp.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    os.replace(tmp, QUEUE_DIR / 'queue_status.json')
    domains = ('real_mutants', 'mutation_test', 'lhs_test')
    tmp = QUEUE_DIR/'results.csv.tmp'
    with tmp.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['method', 'seed', 'status', 'gpu', *[k+'_NRMSE' for k in domains], 'phase'])
        for t in tasks:
            scores = [''] * 3
            if t['status'] in ('done', 'skipped_done'):
                metrics = json.loads((task_dir(t)/'completion.json').read_text())['stream_metrics']
                scores = [metrics[k]['nrmse'] for k in domains]
            writer.writerow([t['method'], t['seed'], t['status'], t['gpu'], *scores,
                             t.get('phase', '') if t['status'] in ('running', 'pending') else ''])
    os.replace(tmp, QUEUE_DIR/'results.csv')


def main():
    sys.path.insert(0, str(REPO))
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    for name in ('prepare','dry-run','run','verify'):
        action.add_argument('--'+name, action='store_true')
    parser.add_argument('--pools', nargs=1, choices=POOLS, default=list(POOLS))
    parser.add_argument('--gpus', type=int, nargs='+', choices=GPUS,
                        help='Authorized physical GPU indices for this batch')
    args = parser.parse_args()
    pools = tuple(args.pools)
    gpus = tuple(dict.fromkeys(args.gpus or GPUS))
    taskspec = [(p,s,k,m) for p in pools for s in SEEDS for k,m in METHODS]
    if args.prepare or args.run:
        QUEUE_DIR.mkdir(parents=True, exist_ok=True)
        lock = (QUEUE_DIR/'.queue.lock').open('a')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if args.prepare:
        prepare(SEEDS, LHS_SPEC)
    if not (QUEUE_DIR/'schedule.json').is_file():
        parser.error('Missing LHS batch schedule. Run --prepare first.')
    if json.loads((QUEUE_DIR/'schedule.json').read_text()) != SCHEDULE:
        raise ValueError('Schedule mismatch')
    from budding_yeast_v2.utils.sampling.continual.runner import CONTINUAL_METHODS
    manifest = []
    for pool,seed,kind,method in taskspec:
        protocol = json.loads((PROTOCOL_ROOT/f'seed_{seed}'/'protocol.json').read_text())
        cfg = protocol['config']
        if (cfg['budgets'] != [5000,30000] or cfg['seed'] != seed or cfg['batch_size'] != 128
                or cfg['loss'] != CONFIG.loss or method not in CONTINUAL_METHODS):
            raise ValueError('Protocol or selector mismatch')
        directory = task_output_dir(pool, seed, kind, method)
        command = build_command(pool, seed, kind, method, GPUS[0])
        manifest.append(dict(pool=pool, seed=seed, method=method, output=str(directory), command=command,
                             acquisition='pool' if method in POOL_METHODS else 'generated',
                             unique_labels=35000 if method == 'hggs_full_z' else 30000,
                             main_updates=47000, protocol=protocol['fingerprint']))
        if args.dry_run:
            print(json.dumps(manifest[-1]))
        if args.verify:
            verify_result(directory, method)
    if len({row['output'] for row in manifest}) != len(taskspec):
        raise ValueError('Output path collision')
    if args.prepare:
        atomic_json(QUEUE_DIR/'plan.json', dict(schedule=SCHEDULE, required_files=COMMON_FILES,
                    method_files={m:expected_files(m) for _,m in METHODS},
                    expected_real_plots_per_task=126, tasks=manifest))
    if not args.run:
        return
    if json.loads((QUEUE_DIR/'plan.json').read_text())['tasks'] != manifest:
        raise ValueError('Batch plan changed. Check shared inputs and repeat --prepare.')
    # The watchdog runs in the parent, outside the worker environment.
    env = make_env()
    for key in ('SAMPLING_IO_GUARD_POLICY', 'SAMPLING_MEMORY_PRESSURE_POLICY',
                'SAMPLING_MAX_IO_PSI', 'SAMPLING_MAX_MEMORY_PSI'):
        os.environ[key] = env[key]
    with BatchMemoryGuard(QUEUE_DIR/'resources.jsonl', minimum_available_gib=MIN_FREE_RAM_GIB) as guard:
        run_queue(pools, gpus, guard, lock)


def run_queue(pools, gpus, guard, lock, *, attached=None):
    log_dir = QUEUE_DIR / 'logs'
    log_dir.mkdir(exist_ok=True)
    qlog = (QUEUE_DIR / 'queue.log').open('a', buffering=1)

    def log(msg):
        line = f'[{now_iso()}] {msg}'
        print(line, flush=True)
        qlog.write(line + '\n')

    attached = dict(attached or {})
    running = []
    tasks = []
    for pool in pools:
        for seed in SEEDS:
            for kind, method in METHODS:
                tid = f'{pool}_s{seed}_{kind}_{method}'
                existing = attached.pop(tid, None)
                directory = task_output_dir(pool, seed, kind, method)
                done_already = not existing and not busy(directory) and is_completed(pool, seed, kind, method)
                tasks.append({
                    'id': tid,
                    'pool': pool,
                    'seed': seed,
                    'kind': kind,
                    'method': method,
                    'status': 'skipped_done' if done_already else 'pending',
                    'gpu': None,
                    'exit_code': 0 if done_already else None,
                    'started': None,
                    'finished': None,
                })

                if existing:
                    task = tasks[-1]
                    task.update(status='running', gpu=existing['gpu'], started=existing['started'])
                    running.append(dict(existing, task=task))
    if attached:
        raise ValueError(f'Unknown attached tasks {list(attached)}')
    stop_requested = {'flag': False}

    def handle_signal(signum, _frame):
        log(f'Received signal {signum}; terminating {len(running)} active jobs...')
        stop_requested['flag'] = True
        for r in running:
            if r.get('attached'):
                continue
            try:
                os.killpg(r['proc'].pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    last_launch = last_wait = float("-inf")
    log(f'Queue initialized: {len(tasks)} total, {sum(t["status"]=="pending" for t in tasks)} pending, GPUs={gpus}')
    write_status(tasks, running)

    last_status = time.monotonic()
    while not stop_requested['flag'] and not guard.aborted:
        # 1. Reap finished jobs
        still_running = []
        changed = False
        for r in running:
            rc = r['proc'].poll()
            if rc is None:
                still_running.append(r)
            else:
                r['tracking'].close()
                r['log_fh'].close()
                t = r['task']
                if rc != 0 and ownership_conflict(r):
                    log(f"WAIT {t['id']} acquired by another worker")
                    t.update(status='pending', phase='waiting_owner', gpu=None, started=None)
                    changed = True
                    continue
                if rc == 0:
                    try:
                        verify_result(task_output_dir(t['pool'], t['seed'], t['kind'], t['method']), t['method'])
                    except (ValueError, KeyError, OSError, TypeError, IndexError, EOFError) as error:
                        log(f"Output check failed for {t['id']}: {error}")
                        rc = 1
                t.pop('phase', None)
                t['exit_code'] = rc
                t['finished'] = now_iso()
                t['status'] = 'done' if rc == 0 else 'failed'
                elapsed = time.monotonic() - r['t0']
                log(f'FINISH {t["id"]} on GPU {r["gpu"]} rc={rc} elapsed={elapsed/60:.1f}m')
                changed = True
        running = still_running

        pending = [t for t in tasks if t['status'] == 'pending']
        if not pending and not running:
            break

        # 2. Try to launch at most ONE new job per loop iteration (enforcing stagger)
        if pending and len(running) < MAX_TOTAL_JOBS and (time.monotonic() - last_launch) >= STAGGER_SECONDS:
            ready = []
            for task in pending:
                directory = task_dir(task)
                if busy(directory):
                    task['phase'] = 'waiting_owner'
                    continue
                task.pop('phase', None)
                if (directory/'completion.json').exists() or (directory/'_state/completion.json').exists():
                    try:
                        verify_result(directory, task['method'])
                    except (ValueError, KeyError, OSError, TypeError, IndexError, EOFError) as exc:
                        log(f"Output check failed for {task['id']}: {exc}")
                        task.update(status='failed', exit_code=1, finished=now_iso())
                    else:
                        task.update(status='skipped_done', exit_code=0, finished=now_iso())
                    changed = True
                else:
                    ready.append(task)
            job, reason = admission(ready, gpus, running) if ready else (None, 'waiting for owner')
            if job is None:
                if time.monotonic() - last_wait >= 60:
                    log(f'WAIT {reason}')
                    last_wait = time.monotonic()
            elif not stop_requested['flag'] and not guard.aborted:
                chosen_task, gpu = job
                directory = task_dir(chosen_task)
                if busy(directory) or (directory/'completion.json').exists() or (directory/'_state/completion.json').exists():
                    time.sleep(1.)
                    continue
                cmd = build_command(
                    chosen_task['pool'], chosen_task['seed'], chosen_task['kind'], chosen_task['method'], gpu
                )
                if shutil.which('ionice'):
                    cmd = ['ionice', '-c', '2', '-n', '7', *cmd]
                if shutil.which('nice'):
                    cmd = ['nice', '-n', '10', *cmd]
                lf = (log_dir / f'{chosen_task["id"]}.log').open('a', buffering=1)
                log_offset = os.fstat(lf.fileno()).st_size
                job_env = make_env(gpu=gpu)
                proc = subprocess.Popen(cmd, cwd=str(REPO), env=job_env, stdout=lf, stderr=subprocess.STDOUT,
                                        start_new_session=True, pass_fds=(lock.fileno(),))
                tracking = ExitStack()
                tracking.enter_context(guard.track(proc))
                chosen_task['status'] = 'running'
                chosen_task['gpu'] = gpu
                chosen_task['started'] = now_iso()
                running.append({
                    'task': chosen_task,
                    'gpu': gpu,
                    'proc': proc,
                    'tracking': tracking,
                    'log_fh': lf,
                    'log_offset': log_offset,
                    'started': chosen_task['started'],
                    't0': time.monotonic(),
                })
                last_launch = time.monotonic()
                log(f'START  {chosen_task["id"]} on GPU {gpu} pid={proc.pid}')
                changed = True

        if changed or time.monotonic() - last_status >= 20:
            write_status(tasks, running)
            last_status = time.monotonic()
        time.sleep(5.0)

    if guard.aborted:
        log(f'STOP {guard.reason}')
    for r in running:
        if r.get('attached'):
            r['tracking'].close()
            r['log_fh'].close()
            continue
        try:
            r['proc'].wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(r['proc'].pid, signal.SIGKILL)
            r['proc'].wait()
        r['tracking'].close()
        r['log_fh'].close()
        r['task'].update(status='interrupted', finished=now_iso(), exit_code=r['proc'].returncode)
    write_status(tasks, [])
    log('Queue finished.')
    qlog.close()
    if guard.aborted or stop_requested['flag'] or any(t['status'] == 'failed' for t in tasks):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
