"""Export the reviewed baseline selection, source hashes and implementation status.

Status is a human source-review conclusion, not inferred numerical equivalence.
Run --require-ready to prevent a pending/legacy entry entering a paper run list.
"""
import argparse
import hashlib
import os
import subprocess
import sys
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[2]
WORKSPACE = PROJECT.parent

SELECTION = [
    ('MLP','mlp','standard_task_adaptation','models/baselines/mlp.py','Plain concatenated-input MLP.'),
    ('U-Net','unet','standard_task_adaptation','models/baselines/unet.py','Plain temporal encoder/decoder with pooling, transposed convolution and skip concatenation.'),
    ('ResNet','resnet','standard_task_adaptation','models/baselines/resnet.py','Plain residual MLP, no channel attention.'),
    ('Efficient-KAN','kan','standard_task_adaptation','models/baselines/kan.py','Pinned efficient-kan B-spline core, pointwise full-state/parameter/time regression.'),
    ('Transformer','transformer','standard_task_adaptation','models/baselines/transformer.py','Tau_BNO per-token encoder, RMSNorm and sinusoidal positions; full conditions at every time.'),
    ('Mamba-1','mamba','standard_task_adaptation','models/baselines/mamba.py','Tau_BNO regressor with pinned official Mamba-1 initialization and selective scan; reference PyTorch backend without compiled extension.'),
    ('FEDONet','fedonet','standard_task_adaptation','models/baselines/fedonet.py','Fixed Gaussian Fourier time embedding and shared trunk.'),
    ('DeepONet','deeponet','standard_task_adaptation','models/baselines/deeponet.py','Branch/trunk with full initial state and parameters.'),
    ('FNO','fno','standard_task_adaptation','models/baselines/fno.py','1D temporal spectral/pointwise operator.'),
    ('WNO','wno','standard_task_adaptation','models/baselines/wno.py','Coarsest low/detail position-dependent kernels; ptwt backend.'),
    ('MWT','mwt','standard_task_adaptation','models/baselines/mwt.py','Polynomial filters and recursive A/B/C hierarchy.'),
    ('GNOT','gnot','standard_task_adaptation','models/baselines/gnot.py','Official heterogeneous normalized attention and geometric experts.'),
    ('Transolver','transolver','standard_task_adaptation','models/baselines/transolver.py','Official slice, slice-token self-attention, deslice.'),
    ('Latent-NO','latent_no','standard_task_adaptation','models/baselines/latent_no.py','Official PhCA encoder/decoder and latent vanilla attention (renamed from lno).'),
    ('Laplace-NO','laplace_no','standard_task_adaptation','models/baselines/laplace_no.py','Pole-residue Laplace integral operator from Cao et al. (2023) adapted to query time grids.'),
    ('FNOx','fnox','standard_task_adaptation','models/baselines/hp_fnox.py','Coupled spectral convolution (P1+L2+G_coupled+Q2c w/ LayerNorm) from Jing et al. (ICLR 2026).'),
    ('hpFNOx','hp_fnox','standard_task_adaptation','models/baselines/hp_fnox.py','Coupled FNOx with lightweight hypernetwork additive shifts from Jing et al. (ICLR 2026).'),
    ('hpFNOc','hp_fnoc','standard_task_adaptation','models/baselines/hp_fnox.py','Standard multi-channel FNO with lightweight hypernetwork additive shifts from Jing et al. (ICLR 2026).'),
    ('SAOT','saot','standard_task_adaptation','models/baselines/saot.py','Official 1D Fourier Attention + Haar Wavelet Attention + Gated Fusion from Zhou et al. (AAAI 2026).'),
    ('CoEvol-NO','coevol_no','standard_task_adaptation','models/baselines/coevol_no.py','Official DualExactStateAttention with analytical Predictor-Corrector updates from Zeng et al. (ICML 2026).'),
    ('KANO','kano','standard_task_adaptation','models/baselines/kano.py','Factored O(N^2) Kohn-Nirenberg PDO with KAN dual-domain symbol network from Lee et al. (ICLR 2026).'),
    ('NeuralODE','neural_ode','standard_task_adaptation','models/baselines/neural_ode.py','Learned conditional vector field with actual query times.'),
    ('SC-FNO','sc_fno','standard_task_adaptation','models/baselines/sc_fno.py','Same FNO architecture; training requires sc_sensitivity and explicit reference Jacobians.'),
    ('Bregman-FNO','bregman_fno','standard_task_adaptation','models/baselines/bregman_fno.py','Dual-state postactivation, zero linear updates; configured without optional channel MLP or norm.'),
    ('LaMO','lamo','standard_task_adaptation','models/baselines/lamo.py','Official latent slice/Hydra/deslice; exact unfused SSD tensor backend.'),
    ('KoNODE','konode','standard_task_adaptation','models/baselines/konode.py','Augmented observed state, evolving field weights and Koopman modes.'),
]

SOURCES = [
    'baselines/neural_model/Tau_BNO-main/models/OperatorFree/KAN.py',
    'baselines/neural_model/Tau_BNO-main/models/OperatorFree/TransformerBackbone.py',
    'baselines/neural_model/Tau_BNO-main/models/OperatorFree/MambaBackbone.py',
    'baselines/neural_model/Tau_BNO-main/models/OperatorFree/NN.py',
    'baselines/neural_model/Tau_BNO-main/models/OperatorFree/layers.py',
    'baselines/neural_model/RealPDEBench/realpdebench/model/fno.py',
    'baselines/neural_model/RealPDEBench/realpdebench/model/MWT_libs/models.py',
    'baselines/neural_model/Tau_BNO-main/models/WNO/wno.py',
    'baselines/neural_model/Tau_BNO-main/models/WNO/wavelet_convolution.py',
    'baselines/neural_model/Tau_BNO-main/models/MWNO/models.py',
    'baselines/neural_model/Tau_BNO-main/models/MWNO/utils.py',
    'baselines/neural_model/GNOT/models/mmgpt.py',
    'baselines/neural_model/transolver/Physics_Attention.py',
    'baselines/neural_model/LatentNeuralOperator/LNO-PyTorch/ForwardProblem/module/model.py',
    'baselines/neural_model/bregmano/neuraloperator/neuralop/layers/fno_block.py',
    'baselines/neural_model/LaMO/model/Latent_SSM_unshared.py',
    'baselines/neural_model/LaMO/model/mamba_2D_v2.py',
    'baselines/neural_model/KoNODE/main.py',
    'baselines/neural_model/SC_Neural_Operators/AMBehroozi-SC_Neural_Operators-3423864/fno_ode /ODEs/ODE1/ode_FNO_IG_EQ_auto_loss.ipynb',
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='Optional JSON report path')
    parser.add_argument('--models', nargs='+', help='Filter by current training registry names')
    parser.add_argument('--require-ready', action='store_true',
                        help='Verify all paper_v1 sources, run CPU contract tests and author comparisons')
    parser.add_argument('--paper', action='store_true', help='Check paper_v1 only')
    args = parser.parse_args()
    pins = json.loads((PROJECT/'models/baselines/_upstream/paper_v1_sources.json').read_text())
    if args.paper or args.require_ready:
        sys.path.insert(0, str(WORKSPACE))
        from budding_yeast_v2.models.baselines import PAPER_V1, PAPER_CONFIGS, PAPER_PROTOCOL
        if args.models and set(args.models) - PAPER_V1.keys():
            parser.error('Readiness review is limited to paper_v1')
        args.models = args.models or list(PAPER_V1)
    entries = [dict(method=method, registry=name, status=status, implementation=path,
                    sha256=digest(PROJECT / path), note=note)
               for method, name, status, path, note in SELECTION]
    if args.models:
        unknown = set(args.models) - {e['registry'] for e in entries}
        if unknown:
            parser.error(f'Names outside the reviewed selection: {sorted(unknown)}')
        entries = [e for e in entries if e['registry'] in args.models]
    paper = args.paper or args.require_ready
    report = dict(review_date='2026-12-27', profile='paper_v1' if paper else 'inventory',
                  meaning='Standard cores with declared task I/O and numerical backend adaptations; not a training performance claim.',
                  selected=entries,
                  official_sources={path: digest(WORKSPACE / path) for path in (pins if paper else sorted(set(SOURCES).union(pins)))},
                  pinned_remote_sources=json.loads((PROJECT/'models/baselines/_upstream/operatorfree_sources.json').read_text()),
                  retained_core_sources={str(path.relative_to(PROJECT)):digest(path)
                      for path in sorted((PROJECT/'models/baselines/_upstream').glob('*.py'))})
    report['ready'] = None
    if paper:
        report['configurations'] = PAPER_CONFIGS
        report['protocol'] = PAPER_PROTOCOL
        report['scope'] = 'CPU contract, synthetic step, precision and upstream parity only'
        report['protocol_files'] = {
            path: digest(PROJECT / path) for path in (
                'train.py', 'eval.py', 'data/yeast_datamodule.py', 'models/baselines/__init__.py', 'models/yeast_lit_module.py',
                'utils/training/runner.py', 'scripts/launch/paper_baselines.py',
                'scripts/analysis/check_paper_precision.py', 'tests/check_paper_upstream.py',
                'tests/test_paper_baselines.py', 'tests/test_baseline_cli_chain.py')}

    if paper:
        report['source_mismatch'] = [path for path, expected in pins.items()
                                     if report['official_sources'][path] != expected]
        for entry in entries:
            entry['width_depth_modes'] = PAPER_V1[entry['registry']]
    if args.require_ready:
        report['ready'] = all(report['protocol_files'].values()) and bool(pins) and not report['source_mismatch'] and all(e['sha256'] for e in entries)
        if report['ready']:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES='', WANDB_MODE='offline', OMP_NUM_THREADS='1',
                       OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
            env['PYTHONPATH'] = os.pathsep.join([str(WORKSPACE), env.get('PYTHONPATH', '')])
            # Always exercise all nine even when only a subset is printed.
            for command in (['-m', 'pytest', '-q', 'tests/test_paper_baselines.py',
                             'tests/test_baseline_cli_chain.py', '-k', 'test_paper_baselines or paper_v1'],
                            ['tests/check_paper_upstream.py']):
                run = subprocess.run([sys.executable, *command], cwd=PROJECT, env=env,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                report.setdefault('checks', []).append(dict(
                    args=command, exit_code=run.returncode, output=run.stdout.splitlines()))
                print(run.stdout, file=sys.stderr)
                if run.returncode or ' skipped' in run.stdout:
                    report['ready'] = False
                    break
    rendered = json.dumps(report, indent=2, ensure_ascii=False) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    else:
        print(rendered, end='')
    if args.require_ready and not report['ready']:
        parser.exit(1, 'Source, contract or numerical comparison failed.\n')


if __name__ == '__main__':
    main()
