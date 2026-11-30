"""CLI subcommand for unified 200-epoch continual AL baselines."""
import json
from pathlib import Path

from .runner import CONTINUAL_METHODS, ContinualConfig, run_continual


def add_parser(subparsers):
    p = subparsers.add_parser(
        'continual',
        help='Unified 200-epoch (120 acq + 80 decay) WSD continual AL (zero cold-start resets)',
    )
    p.add_argument('--protocol', type=Path, required=True, help='Frozen shared splits, initial set and real reference')
    p.add_argument('--pool', choices=('mutation', 'lhs'), required=True)
    p.add_argument('--method', choices=CONTINUAL_METHODS, required=True)
    p.add_argument('--output', type=Path, default=Path('/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling'))
    p.add_argument('--device', default='cpu')
    p.add_argument('--continual-config', type=Path, help='Continual schedule/WSD/candidate pool JSON overrides')
    p.add_argument('--lhs-config', type=Path, help='Optional frozen LHS specification')
    p.add_argument('--plots', action='store_true')
    p.add_argument('--wandb', action='store_true')
    p.add_argument('--diagnostic-only', action='store_true')
    p.add_argument('--dry-run', action='store_true')


def execute(args):
    configuration = {} if args.continual_config is None else json.loads(args.continual_config.read_text())
    cfg = ContinualConfig(**configuration).validate()
    if args.dry_run:
        print(
            json.dumps(
                dict(
                    method=args.method,
                    pool=args.pool,
                    protocol=str(args.protocol),
                    workflow='continual_pool_al_wsd_v1',
                    continual=cfg.__dict__,
                ),
                ensure_ascii=False,
            )
        )
        return
    path = run_continual(
        args.protocol,
        args.pool,
        args.method,
        args.output,
        device=args.device,
        continual_config=configuration,
        lhs_config=args.lhs_config,
        diagnostic_only=args.diagnostic_only,
        plots=args.plots,
        wandb_enabled=args.wandb,
    )
    print(path)
