"""Safe, resource-bounded multi-GPU (0-3) queue for 17 common-round baselines and the random generation control across 3 seeds.

Guards against server/GPU overload:
- GPUs 0, 1, 2, 3 with max 2 concurrent jobs per GPU (max 8 total)
- Max 2 concurrent ODE-generation jobs (workers=2 each)
- OMP/MKL/OPENBLAS threads capped at 2 per job
- SAMPLING_DATA_CONCURRENCY=1 to serialize 100k pool disk reads
- Live MemAvailable (>=120 GiB) & per-GPU free VRAM (>=12 GiB) admission check
- 20s launch stagger between new jobs
- Automatic resume: skips any task that already has completion.json / completed state.json
"""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

REPO = Path('/home/users/zsy/projects/budding_yeast_cell_cycle')
PYTHON = '/home/users/zsy/.conda/envs/neuralop/bin/python'
DATA = Path('/home/users/zsy/mydata/budding_yeast')
OUTPUT = DATA / 'experiments/budding_sampling'
PROTOCOL_ROOT = OUTPUT / 'shared/pool100k_rel_l2_safe'
PROFILE = 'w192_n4_m24_b128_lr0.0005_rel_l2_safe_e100-100-100-100-200'
LHS_SPEC = DATA / 'offline_pools/lhs_matched_100000_seed42/lhs_specification.json'
QUEUE_DIR = OUTPUT / 'batches' / 'r31_common_rounds'

GPUS = (0, 1, 2, 3)
JOBS_PER_GPU = 2
MAX_TOTAL_JOBS = 8
MAX_ODE_GEN_JOBS = 2
MAX_PEAKS_JOBS = 2
STAGGER_SECONDS = 20.0
MIN_FREE_RAM_GIB = 120.0
MIN_FREE_GPU_MIB = 12000

POOLS = ('mutation', 'lhs')
SEEDS = (42, 123, 1024)

# Ordered fastest/core first, slowest (peaks_regression) last per (pool, seed).
METHODS = tuple(('continual', method) for method in (
    'random', 'power', 'topk', 'lcmd_ll', 'max_dist_pred', 'coreset_ll',
    'vessal_penultimate', 'physics_pre_power', 'bait_ll', 'lev_input', 'low_rank',
    'clustering_sensitivity', 'eracs_regression', 'hggs_gf_mgs', 'ogas_round',
    'oed_temporal', 'random_generate', 'peaks_regression'))
ODE_METHODS = {'hggs_gf_mgs', 'ogas_round', 'oed_temporal', 'random_generate'}


def now_iso():
    return datetime.now(timezone.utc).astimezone().strftime('%Y-%m-%d %H:%M:%S')


def free_ram_gib():
    with open('/proc/meminfo') as f:
        for line in f:
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) / (1024.0 * 1024.0)
    return 0.0


def gpu_free_mib():
    out = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'],
        text=True,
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
    if (d / '_state/completion.json').exists():
        return True
    st = d / '_state/state.json'
    if st.exists():
        try:
            if json.loads(st.read_text()).get('completion') is not None:
                return True
        except Exception:
            pass
    return False


def build_command(pool, seed, kind, method, gpu):
    proto = PROTOCOL_ROOT / f'seed_{seed}' / 'configurations' / PROFILE
    base = [PYTHON, '-m', 'budding_yeast_v2.utils.sampling.benchmark.cli', kind]
    cmd = base + ['--protocol', str(proto), '--pool', pool, '--method', method,
                  '--output', str(OUTPUT), '--device', f'cuda:{gpu}', '--plots']
    if pool == 'lhs':
        cmd += ['--lhs-config', str(LHS_SPEC)]
    return cmd


def make_env():
    env = os.environ.copy()
    env.update({
        'PYTHONPATH': str(REPO),
        'OMP_NUM_THREADS': '2',
        'MKL_NUM_THREADS': '2',
        'OPENBLAS_NUM_THREADS': '2',
        'NUMEXPR_NUM_THREADS': '2',
        'SAMPLING_IO_GUARD_POLICY': 'disk_correlated',
        'SAMPLING_MEMORY_PRESSURE_POLICY': 'available',
        'SAMPLING_IO_ADMISSION': 'warn',
        'SAMPLING_MAX_LOAD_PER_CPU': '3.5',
        'SAMPLING_DATA_CONCURRENCY': '1',
        'SAMPLING_SCORING_CONCURRENCY': '4',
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
    parser.add_argument('--dry-run', action='store_true')
    if parser.parse_args().dry_run:
        for pool in POOLS:
            for seed in SEEDS:
                for kind, method in METHODS:
                    print(json.dumps(build_command(pool, seed, kind, method, GPUS[0])))
        return
    QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    log_dir = QUEUE_DIR / 'logs'
    log_dir.mkdir(exist_ok=True)
    qlog = (QUEUE_DIR / 'queue.log').open('a', buffering=1)

    def log(msg):
        line = f'[{now_iso()}] {msg}'
        print(line, flush=True)
        qlog.write(line + '\n')

    tasks = []
    for pool in POOLS:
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
                r['proc'].terminate()
            except Exception:
                pass

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    env = make_env()
    last_launch = 0.0
    log(f'Queue initialized: {len(tasks)} total, {sum(t["status"]=="pending" for t in tasks)} pending, GPUs={GPUS}, jobs/gpu={JOBS_PER_GPU}')
    write_status(tasks, running)

    while not stop_requested['flag']:
        # 1. Reap finished jobs
        still_running = []
        changed = False
        for r in running:
            rc = r['proc'].poll()
            if rc is None:
                still_running.append(r)
            else:
                r['log_fh'].close()
                t = r['task']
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
            ram_ok = free_ram_gib() >= MIN_FREE_RAM_GIB
            if ram_ok:
                gpu_counts = {g: sum(1 for r in running if r['gpu'] == g) for g in GPUS}
                ode_running = sum(1 for r in running if r['task']['method'] in ODE_METHODS)
                peaks_running = sum(1 for r in running if r['task']['method'] == 'peaks_regression')
                free_vram = gpu_free_mib()
                avail_gpus = [
                    g for g in GPUS
                    if gpu_counts[g] < JOBS_PER_GPU and free_vram.get(g, 0) >= MIN_FREE_GPU_MIB
                ]
                # Prefer least-loaded GPU first
                avail_gpus.sort(key=lambda g: (gpu_counts[g], -free_vram.get(g, 0)))
                if avail_gpus:
                    chosen_task = None
                    for t in pending:
                        if t['method'] in ODE_METHODS and ode_running >= MAX_ODE_GEN_JOBS:
                            continue
                        if t['method'] == 'peaks_regression' and peaks_running >= MAX_PEAKS_JOBS:
                            continue
                        chosen_task = t
                        break
                    if chosen_task is not None:
                        gpu = avail_gpus[0]
                        cmd = build_command(
                            chosen_task['pool'], chosen_task['seed'], chosen_task['kind'], chosen_task['method'], gpu
                        )
                        lf = (log_dir / f'{chosen_task["id"]}.log').open('a', buffering=1)
                        proc = subprocess.Popen(cmd, cwd=str(REPO), env=env, stdout=lf, stderr=subprocess.STDOUT)
                        chosen_task['status'] = 'running'
                        chosen_task['gpu'] = gpu
                        chosen_task['started'] = now_iso()
                        running.append({
                            'task': chosen_task,
                            'gpu': gpu,
                            'proc': proc,
                            'log_fh': lf,
                            'started': chosen_task['started'],
                            't0': time.monotonic(),
                        })
                        last_launch = time.monotonic()
                        log(f'START  {chosen_task["id"]} on GPU {gpu} pid={proc.pid} (free_vram={free_vram.get(gpu,0)}MiB, free_ram={free_ram_gib():.0f}GiB)')
                        changed = True

        if changed:
            write_status(tasks, running)
        time.sleep(5.0)

    write_status(tasks, running)
    log('Queue finished.')
    qlog.close()


if __name__ == '__main__':
    main()
