"""Prepare, preview, run or verify the 5k to 30k common-round benchmark."""
from contextlib import ExitStack
from datetime import datetime, timezone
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


def eligible_gpus(method, gpus, running, free_vram):
    choices = []
    ntk = 'ntk_minvar_ll'
    needed = NTK_FREE_GPU_MIB if method == ntk else MIN_FREE_GPU_MIB
    for gpu in gpus:
        active = [r['task']['method'] for r in running if r['gpu'] == gpu]
        if len(active) >= GPU_CAPACITY[gpu] or free_vram.get(gpu, 0) < needed:
            continue
        if ntk in active or (method == ntk and active):
            continue
        choices.append((len(active), -free_vram[gpu], gpu))
    return [gpu for _, _, gpu in sorted(choices)]


def choose_job(pending, gpus, running, free_vram):
    if len(running) >= MAX_TOTAL_JOBS:
        return None
    ode_running = sum(r['task']['method'] in ODE_METHODS for r in running)
    for task in pending:
        if task['method'] in ODE_METHODS and ode_running >= MAX_ODE_GEN_JOBS:
            continue
        available = eligible_gpus(task['method'], gpus, running, free_vram)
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
        job = choose_job(pending, gpus, running, gpu_free_mib())
        return job, '' if job else 'GPU memory, occupied card or ODE limit'
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        return None, f'resource probe unavailable: {error}'


def gpu_free_mib():
    out = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'],
        text=True, timeout=15,
    )
    free = {}
    for line in out.strip().splitlines():
        idx, mib = [x.strip() for x in line.split(',')]
        free[int(idx)] = int(mib)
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
        'SAMPLING_MAX_TOTAL_JOBS': str(MAX_TOTAL_JOBS),
        'SAMPLING_SCORING_CONCURRENCY': '3',
        'WANDB_MODE': 'offline',
    })
    return env


def write_status(tasks, running):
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


def run_queue(pools, gpus, guard, lock):
    log_dir = QUEUE_DIR / 'logs'
    log_dir.mkdir(exist_ok=True)
    qlog = (QUEUE_DIR / 'queue.log').open('a', buffering=1)

    def log(msg):
        line = f'[{now_iso()}] {msg}'
        print(line, flush=True)
        qlog.write(line + '\n')

    tasks = []
    for pool in pools:
        for seed in SEEDS:
            for kind, method in METHODS:
                tid = f'{pool}_s{seed}_{kind}_{method}'
                done_already = is_completed(pool, seed, kind, method)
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

    running = []
    stop_requested = {'flag': False}

    def handle_signal(signum, _frame):
        log(f'Received signal {signum}; terminating {len(running)} active jobs...')
        stop_requested['flag'] = True
        for r in running:
            try:
                os.killpg(r['proc'].pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    last_launch = last_wait = float("-inf")
    log(f'Queue initialized: {len(tasks)} total, {sum(t["status"]=="pending" for t in tasks)} pending, GPUs={gpus}')
    write_status(tasks, running)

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
                if rc == 0:
                    try:
                        verify_result(task_output_dir(t['pool'], t['seed'], t['kind'], t['method']), t['method'])
                    except (ValueError, KeyError, OSError, TypeError, IndexError, EOFError) as error:
                        log(f"Output check failed for {t['id']}: {error}")
                        rc = 1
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
            job, reason = admission(pending, gpus, running)
            if job is None:
                if time.monotonic() - last_wait >= 60:
                    log(f'WAIT {reason}')
                    last_wait = time.monotonic()
            elif not stop_requested['flag'] and not guard.aborted:
                chosen_task, gpu = job
                cmd = build_command(
                    chosen_task['pool'], chosen_task['seed'], chosen_task['kind'], chosen_task['method'], gpu
                )
                if shutil.which('ionice'):
                    cmd = ['ionice', '-c', '2', '-n', '7', *cmd]
                if shutil.which('nice'):
                    cmd = ['nice', '-n', '10', *cmd]
                lf = (log_dir / f'{chosen_task["id"]}.log').open('a', buffering=1)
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
                    'started': chosen_task['started'],
                    't0': time.monotonic(),
                })
                last_launch = time.monotonic()
                log(f'START  {chosen_task["id"]} on GPU {gpu} pid={proc.pid}')
                changed = True

        if changed:
            write_status(tasks, running)
        time.sleep(5.0)

    if guard.aborted:
        log(f'STOP {guard.reason}')
    for r in running:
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
