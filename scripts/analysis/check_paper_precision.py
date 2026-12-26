"""Synthetic single-batch FP32 vs outer BF16 probe. No optimizer or dataset."""
import argparse
import json
from pathlib import Path

import torch

from budding_yeast_v2.models.baselines import PAPER_V1, build_baseline
from budding_yeast_v2.utils.training.losses import SafeRelativeL2Loss
from budding_yeast_v2.utils.training.runner import configure_paper_precision


def probe(name, seed, batch_size=2, device="cpu"):
    backend = torch.device(device).type
    if backend == "cuda":
        torch.cuda.reset_peak_memory_stats()
    generator = torch.Generator().manual_seed(20261226)
    t = torch.linspace(0, 1, 500).expand(batch_size, 39, 500)
    y0 = torch.randn(batch_size, 39, 1, generator=generator)
    x = torch.stack([y0.expand_as(t), t], dim=2).to(device)
    params = torch.randn(batch_size, 141, generator=generator).to(device)
    target = torch.randn(batch_size, 39, 500, generator=generator).to(device)
    width, depth, modes = PAPER_V1[name]
    torch.manual_seed(seed)
    net = build_baseline(name, num_vars=39, param_dim=141, width=width, n_blocks=depth,
                         modes=modes, baseline_profile="paper_v1").to(device)
    criterion = SafeRelativeL2Loss()

    def run(bf16):
        torch.manual_seed(seed)
        net.zero_grad(set_to_none=True)
        with torch.autocast(backend, dtype=torch.bfloat16, enabled=bf16):
            pred = net(x, params)
            loss = criterion(pred, target)
        loss.backward()
        if pred.shape != target.shape or not torch.isfinite(loss):
            raise AssertionError(f"{name}: invalid prediction or loss")
        grads = {}
        for key, q in net.named_parameters():
            if q.grad is not None:
                g = torch.view_as_real(q.grad) if q.is_complex() else q.grad
                grads[key] = g.flatten().cpu().clone()
        vector = torch.cat(list(grads.values())).double()
        if not torch.isfinite(vector).all() or not vector.norm():
            raise AssertionError(f"{name}: invalid gradient")
        return pred.detach().cpu().float(), vector, list(grads)

    output, grad, keys = run(False)
    peak = torch.cuda.max_memory_allocated() if backend == 'cuda' else None
    other, other_grad, other_keys = run(True)
    if other_keys != keys:
        raise AssertionError(f"{name}: gradient coverage changed")
    relative = ((output - other).norm() / output.norm().clamp_min(1e-20)).item()
    cosine = torch.cosine_similarity(grad, other_grad, dim=0).item()
    if name == 'laplace_no':
        # Both calls take exactly the same FP32 path. Tolerate CUDA reduction noise.
        if relative > 1e-5 or cosine < 0.99999:
            raise AssertionError(f"Laplace precision drift: {relative=}, {cosine=}")
        if backend == 'cpu' and (not torch.equal(output, other) or not torch.equal(grad, other_grad)):
            raise AssertionError("Laplace CPU FP32 guard failed")
    return dict(model=name, seed=seed, batch_size=batch_size, relative_output_error=relative,
                gradient_cosine=cosine, gradient_tensors=len(keys), fp32_peak_allocated_bytes=peak)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--models', nargs='+', choices=list(PAPER_V1), default=list(PAPER_V1))
    parser.add_argument('--seeds', type=int, nargs='+', default=[42])
    parser.add_argument('--memory-fraction', type=float, default=0.16,
                        help='Per-process CUDA allocator limit as a fraction of device RAM')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('batch-size must be positive')
    if args.device == 'cuda' and (torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported()):
        parser.error('Expose exactly one authorized BF16-capable device via CUDA_VISIBLE_DEVICES')
    if args.device == 'cuda':
        if not 0 < args.memory_fraction <= 1:
            parser.error('Invalid CUDA allocator limit')
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    torch.set_num_threads(1)
    configure_paper_precision()
    rows = [probe(n, seed, args.batch_size, args.device) for n in args.models for seed in args.seeds]
    report = dict(torch_version=torch.__version__, device=args.device, results=rows)
    if args.device == 'cuda':
        report['device_name'] = torch.cuda.get_device_name()
        report['memory_fraction'] = args.memory_fraction
    rendered = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + '\n')
    print(rendered)


if __name__ == '__main__':
    main()
