"""CLI subcommand for unified 200-epoch continual AL baselines."""
import json
from pathlib import Path

from .runner import CONTINUAL_METHODS, ContinualConfig, run_continual


def add_parser(subparsers):
    p = subparsers.add_parser(
        'continual',
        help='Round-based continual AL with a configurable acquisition and finish schedule',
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
    from ..ours.compass_lite import validate
    validate(args.method, args.pool, cfg)
    if args.dry_run:
        extra = {}
        from ..baseline.hggs_full import HGGS_DISTANCE
        if args.method in HGGS_DISTANCE:
            from ..baseline.hggs_full import gf_plan
            from .runner import continual_schedule
            if args.pool != 'lhs' or cfg.generation_mode != 'continuous' or args.lhs_config is None:
                raise ValueError(f'{args.method} needs continuous mode, lhs and --lhs-config')
            root = args.protocol if args.protocol.is_dir() else args.protocol.parent
            training = json.loads((root / 'protocol.json').read_text())['config']
            n = int(training['budgets'][-1])
            coarse, gf = gf_plan(training['budgets'][0])
            epochs = cfg.epochs or int(training['epochs'][-1])
            acq = cfg.acquisition_epochs or max(1, round(epochs * .6))
            _, budgets, durations = continual_schedule(gf[-1], n, epochs, acq, cfg.acquisition_rounds)
            extra[args.method] = dict(distance_mode=HGGS_DISTANCE[args.method], coarse_labels=coarse, gf_budgets=gf, gf_epochs=[durations[0]] * len(gf),
                                      mgs_budgets=budgets, mgs_epochs=durations, unique_labels=coarse + n - gf[-1])
        print(
            json.dumps(
                dict(
                    method=args.method,
                    pool=args.pool,
                    protocol=str(args.protocol),
                    workflow='continual_rounds_wsd_v2',
                    continual=cfg.__dict__,
                    **extra,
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
