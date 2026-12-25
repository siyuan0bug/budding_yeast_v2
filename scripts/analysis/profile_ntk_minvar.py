"""Measure one NTK-MinVar round on synthetic normalized inputs, without training."""
import argparse
import hashlib
import json
import resource
import time
from types import SimpleNamespace

import numpy as np
import torch

from budding_yeast_v2.models.baselines.fno import FNO
from budding_yeast_v2.utils.evaluation.checkpoints import Predictor
from budding_yeast_v2.utils.sampling.baseline.ntk_minvar import _hidden, _posterior, _minvar_steps
from budding_yeast_v2.utils.sampling.contracts import PoolInputs


def encode(params, initial, steps):
    x = torch.empty((len(params), 39, 2, steps))
    x[:, :, 0, :] = torch.tensor(initial)[:, :, None]
    x[:, :, 1, :] = torch.linspace(0, 1, steps)
    return x, torch.tensor(params)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', required=True, help='cpu or visible CUDA device, e.g. cuda:0')
    parser.add_argument('--anchors', type=int, default=27500)
    parser.add_argument('--candidates', type=int, default=8500)
    parser.add_argument('--budget', type=int, default=2500)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if min(args.anchors, args.budget) < 1 or args.budget > args.candidates:
        parser.error('Invalid training size or candidate budget')
    device = torch.device(args.device)
    gpu = device.type == 'cuda'
    if gpu:
        torch.cuda.set_device(device)
        torch.cuda.set_per_process_memory_fraction(0.60, device)
        if torch.cuda.mem_get_info(device)[0] < 32 * 2**30:
            raise RuntimeError('Full-scale profile requires at least 32 GiB free under this probe policy')
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    start = time.monotonic()

    def report(stage, **details):
        if gpu:
            torch.cuda.synchronize(device)
        print(json.dumps(dict(stage=stage, elapsed_s=time.monotonic() - start,
                              peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
                              peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30 if gpu else None,
                              peak_reserved_gib=torch.cuda.max_memory_reserved(device) / 2**30 if gpu else None,
                              **details)), flush=True)

    def bank(n, offset):
        return PoolInputs(np.arange(offset, offset + n), rng.standard_normal((n, 141), dtype='f'),
                          rng.standard_normal((n, 39), dtype='f'))

    model = FNO(width=192, modes=24, n_blocks=4).eval()
    predictor = Predictor([model], SimpleNamespace(encode=encode), 500, device, batch_size=128)
    report('start', kernel='last_layer_ntk_trace', config=vars(args), hardware=torch.cuda.get_device_name(device) if gpu else 'cpu')
    train = _hidden(predictor, bank(args.anchors, 0))
    pool = _hidden(predictor, bank(args.candidates, args.anchors))
    report('features')
    cov, cross = _posterior(train, pool, device, model.num_vars)
    report('posterior')
    ids = []
    for j, gain in _minvar_steps(cov, cross, args.budget):
        ids.append(j)
        if len(ids) in (1, 10, 50) or len(ids) % 250 == 0:
            report('greedy', selected=len(ids), index=j, gain=gain)
    if len(set(ids)) != args.budget or min(ids) < 0 or max(ids) >= args.candidates:
        raise RuntimeError('Invalid MinVar batch')
    report('complete', selected=len(ids), ids_sha256=hashlib.sha256(str(ids).encode()).hexdigest())


if __name__ == '__main__':
    main()
