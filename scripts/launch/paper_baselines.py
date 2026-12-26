"""Preview or run the locked ten-configuration comparison sequentially on one GPU."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from budding_yeast_v2.models.baselines import PAPER_CONFIGS, PAPER_PROTOCOL, paper_precision
from budding_yeast_v2.utils.experiments.paths import clean_dataset_tag

ROOT = Path(__file__).resolve().parents[2]


def plan(dataset, root, batch_size, seeds):
    dataset = Path(dataset).resolve()
    base = Path(root).resolve() / clean_dataset_tag(dataset) / f'{PAPER_PROTOCOL}_b{batch_size}'
    for seed in seeds:
        for label, (width, depth, modes) in PAPER_CONFIGS.items():
            name = 'fno' if label == 'fno_48' else label
            output = base / label / f'seed_{seed}'
            shared = ['--dataset_name', str(dataset), '--batch_size', str(batch_size),
                      '--seed', str(seed), '--norm_type', 'log1p', '--device', 'cuda']
            train = [sys.executable, 'train.py', *shared, '--baseline_profile', 'paper_v1',
                     '--model', name, '--loss_type', 'rel_l2_safe', '--al_strategy', 'none',
                     '--rollout_type', 'one_time', '--system', 'budding', '--devices', '1',
                     '--width', str(width), '--n_blocks', str(depth), '--modes', str(modes),
                     '--val_batch_size', str(batch_size), '--max_epochs', '200', '--paper_train_rows', '30000',
                     '--warmup_epochs', '10', '--lr', '0.0005', '--min_lr', '1e-5',
                     '--weight_decay', '0.0001', '--no_wandb', '--exp_dir', str(output)]
            evaluate = [sys.executable, 'eval.py', *shared, '--save_dir', str(output / 'eval')]
            yield dict(model=name, width=width, label=label, seed=seed, output=str(output), train=train, evaluate=evaluate)


def verified_checkpoint(job):
    output = Path(job['output'])
    config = json.loads((output / 'config.json').read_text())['args']
    summary = json.loads((output / 'updates.json').read_text())
    if (config['model'] != job['model'] or config['seed'] != job['seed']
            or config['baseline_profile'] != 'paper_v1' or config['width'] != job['width']
            or summary['precision'] != paper_precision(job['model'])
            or summary['protocol'] != PAPER_PROTOCOL):
        raise RuntimeError(f'Unexpected protocol in {output}')
    expected = summary['expected_steps']
    if expected != 47000 or any(summary[k] != expected for k in
                            ('positive_lr_steps', 'optimizer_steps', 'global_step')):
        raise RuntimeError(f'Incomplete update budget in {output}')
    path = Path(summary['best_checkpoint']).resolve()
    if path.parent != (output / 'checkpoints').resolve() or not path.is_file():
        raise RuntimeError(f'Missing or foreign best checkpoint in {output}')
    return path, (expected, config['data_identity'])


def run_jobs(jobs, gpu):
    for job in jobs:
        if os.path.lexists(job['output']):
            raise FileExistsError(job['output'])
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), WANDB_MODE='offline')
    evaluations = []
    per_seed = {}
    for job in jobs:
        output = Path(job['output'])
        output.mkdir(parents=True, exist_ok=False)
        with (output / 'train.log').open('x') as log:
            subprocess.run(job['train'], env=env, cwd=ROOT, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        path, identity = verified_checkpoint(job)
        if per_seed.setdefault(job['seed'], identity) != identity:
            raise RuntimeError(f'Unequal data or update budgets for seed {job["seed"]}')
        evaluations.append((output, job['evaluate'] + ['--ckpt', str(path)]))
    # Keep all test results hidden until every checkpoint has been selected.
    for output, command in evaluations:
        with (output / 'eval.log').open('x') as log:
            subprocess.run(command, env=env, cwd=ROOT, stdout=log,
                           stderr=subprocess.STDOUT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=Path(os.environ.get(
        'EXP_ROOT', '/home/users/zsy/mydata/budding_yeast/experiments')) / 'operators')
    parser.add_argument('--batch-size', type=int, choices=[128], default=128)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 123, 1024])
    parser.add_argument('--gpu', type=int)
    parser.add_argument('--run', action='store_true', help='Execute. Default is preview only.')
    args = parser.parse_args()
    if args.batch_size < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error('Use a positive batch size and distinct seeds')
    jobs = list(plan(args.dataset, args.root, args.batch_size, args.seeds))
    if not args.run:
        print(json.dumps(jobs, indent=2, ensure_ascii=False))
        return
    if args.gpu is None or args.gpu < 0 or not args.dataset.is_file():
        parser.error('Execution requires an authorized --gpu and an existing dataset')
    if args.gpu in (4, 5, 6, 7):
        active = subprocess.check_output(['nvidia-smi', '-i', str(args.gpu),
            '--query-compute-apps=pid', '--format=csv,noheader'], text=True)
        if active.strip():
            parser.error('Exclusive GPU already in use')
    run_jobs(jobs, args.gpu)


if __name__ == '__main__':
    main()
