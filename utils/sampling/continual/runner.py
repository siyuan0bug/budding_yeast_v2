"""Unified 200-epoch continual AL runner for AL4PDE/BMDAL/VeSSAL/Physics-PRE baselines.

Matches OGAS, HGGS, PEAKS, and ERACS on a single shared continual contract:
- 200 total epochs = 120 acquisition epochs (10 rounds x 12 ep) + 80 decay epochs
- WSD learning-rate schedule (warmup -> stable peak LR -> cosine decay over final 80 ep)
- Fixed steps/epoch = ceil(final_budget / batch_size) via balanced shuffled-tile draws
- Single persistent model (or M=2 synchronized ensemble members for uncertainty methods)
  with zero weight/optimizer resets across all 200 epochs
- Full unlabelled candidate pool scoring by default (optional candidate_pool_size cap)
"""
from dataclasses import asdict, dataclass, replace
import json
import math
import os
import shutil
from pathlib import Path
import time

import numpy as np
import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback
import torch

from budding_yeast_v2.data.dataset_archive import TrajectoryStore, atomic_json, file_sha256, fingerprint
from budding_yeast_v2.data.normalization import NormalizationStats
from budding_yeast_v2.data.preprocessing_contract import TRAIN_FIT_SCOPE
from budding_yeast_v2.data.yeast_datamodule import YeastDataModule
from budding_yeast_v2.models.yeast_lit_module import YeastLitModule
from budding_yeast_v2.utils.evaluation.checkpoints import Predictor, load_model_from_checkpoint
from budding_yeast_v2.utils.experiments.curves import loss_figure
from budding_yeast_v2.utils.experiments.logging import log_event, log_stage, tee_experiment_log
from budding_yeast_v2.utils.experiments.resources import exclusive_gpu_slot, resource_slot
from budding_yeast_v2.utils.training.artifacts import read_history, write_history
from budding_yeast_v2.utils.training.monitoring import EpochTestMonitor
from budding_yeast_v2.utils.training.runner import EpochSummaryCallback, make_trainer
from ..benchmark.protocol import BenchmarkConfig, child_seed
from ..benchmark.reports import save_progress_reports
from ..benchmark.rounds import fit_round
from ..benchmark.runner import _json_safe, experiment_lock, input_view, source_inventory
from ..contracts import QueriedTraining, SamplingContext
from ..generation.cohorts import FrozenCohorts
from ..generation.hggs_stages import GrowingDataset, checkpoint as atomic_checkpoint
from ..query import LabelOracle
from ..registry import METHODS, Method, method_spec
from .artifacts import publish_file, write_acquisitions
from .hggs import RoundGF
from .hggs_full import prepare_gf
from ..baseline.hggs_full import HGGS_DISTANCE, gf_plan
from ..ours import compass_lite
from ...evaluation.metrics import channel_reference_scales
from .selectors import RoundSelector, FIXED_UNIVERSE, WEIGHTED, REFERENCE_DESIGNS, training_rows
from .generation import GeneratedRounds, GENERATORS
from .ogas_feedback import BreedFeedback, FeedbackDataset, OnlineOGASFeedback


CONTINUAL_METHODS = tuple(
    name for name, spec in METHODS.items()
    if spec.status == 'implemented' and spec.mode == 'incremental'
) + tuple(sorted(FIXED_UNIVERSE | GENERATORS | {'peaks_regression', 'eracs_regression'} | set(REFERENCE_DESIGNS) | set(compass_lite.POOL_METHODS)))


def continual_sources():
    from budding_yeast_v2.data.systems.budding.offline_pool import source_hashes
    return source_inventory() | source_hashes()


@dataclass(frozen=True)
class ContinualConfig:
    epochs: int | None = None  # Default None -> cfg.epochs[-1] (= 200).
    acquisition_epochs: int | None = None  # Default None -> round(epochs * 0.6) (= 120).
    warmup: int | None = None  # Default None -> min(cfg.warmup[-1], epochs - 1).
    acquisition_rounds: int = 10  # 10 rounds x 800 samples (= 8,000 new; 12 ep/round).
    steps_per_epoch: int | None = None  # Only for step_mode='fixed'; None -> ceil(final_budget / batch_size).
    step_mode: str = 'fixed'  # 'fixed' (constant steps_per_epoch) or 'natural' (1 pass over stage budget per epoch).
    candidate_pool_size: int | None = None  # Default None -> score full 90k candidate pool.
    lr_schedule: str = 'wsd'  # 'wsd' (120 stable + 80 cosine decay) or 'cosine'.
    ensemble_members: int | None = None  # Default None -> cfg.ensemble_members (= 2) for ensemble methods, else 1.
    workers: int = 2
    test_scope: str = 'both'
    retrain_final: bool = False  # Optional cold-start 200-epoch retrain on final 10k cohort.
    candidate_window: str = 'persistent'  # 'persistent' (full 85k) or 'disjoint_shard' (10 x 8.5k per seed random_order).
    generation_mode: str = 'projected'  # 'projected' (legacy legal bank) or 'continuous' (pool-free Track 2 synthesis).
    compass_permute_step_b: bool = False  # R35 ablation: within-context permutation of Step B 2-way epistasis scores.
    compass_permute_step5: bool = False  # R35 ablation: within-(order,context) permutation of Step 5 g_epi_norm.

    def validate(self):
        if self.test_scope not in ('source', 'both'):
            raise ValueError('test_scope must be source or both')
        if self.workers < 1:
            raise ValueError('ODE workers must be positive')
        if self.epochs is not None and self.epochs < 2:
            raise ValueError('Continual epochs must be >= 2')
        if self.acquisition_epochs is not None and self.acquisition_epochs < 1:
            raise ValueError('Continual acquisition_epochs must be >= 1')
        if self.epochs is not None and self.acquisition_epochs is not None and self.acquisition_epochs >= self.epochs:
            raise ValueError('Continual acquisition_epochs must be strictly less than epochs')
        if self.warmup is not None and self.warmup < 0:
            raise ValueError('Continual warmup must be non-negative')
        if self.acquisition_rounds < 1:
            raise ValueError('Continual acquisition_rounds must be >= 1')
        if self.steps_per_epoch is not None and self.steps_per_epoch < 1:
            raise ValueError('Continual steps_per_epoch must be >= 1')
        if self.step_mode not in ('fixed', 'natural'):
            raise ValueError('Continual step_mode must be fixed or natural')
        if self.step_mode == 'natural' and self.steps_per_epoch is not None:
            raise ValueError('Continual step_mode="natural" cannot be combined with fixed steps_per_epoch')
        if self.candidate_pool_size is not None and self.candidate_pool_size < 1:
            raise ValueError('Continual candidate_pool_size must be >= 1')
        if self.lr_schedule not in ('wsd', 'cosine'):
            raise ValueError('Continual lr_schedule must be wsd or cosine')
        if self.ensemble_members is not None and self.ensemble_members < 1:
            raise ValueError('Continual ensemble_members must be >= 1')
        if self.candidate_window not in ('persistent', 'disjoint_shard'):
            raise ValueError('Continual candidate_window must be persistent or disjoint_shard')
        if self.generation_mode not in ('projected', 'continuous'):
            raise ValueError('Continual generation_mode must be projected or continuous')
        return self


def _distribute(total, parts):
    total = max(int(total), int(parts))
    values = np.full(int(parts), total // int(parts), dtype=int)
    values[:total % int(parts)] += 1
    return values.tolist()


def continual_schedule(initial_budget, final_budget, total_epochs, acq_epochs, acq_rounds):
    initial_budget, final_budget = int(initial_budget), int(final_budget)
    remaining = final_budget - initial_budget
    if remaining < 1:
        raise ValueError('Continual AL requires final_budget > initial_budget')
    rounds = min(int(acq_rounds), remaining)
    additions = np.full(rounds, remaining // rounds, dtype=int)
    additions[:remaining % rounds] += 1
    budgets = tuple(np.r_[initial_budget, initial_budget + np.cumsum(additions)].astype(int).tolist())
    total = max(int(total_epochs), rounds + 1)
    acq = max(rounds, min(total - 1, int(acq_epochs)))
    finish = total - acq
    epochs = tuple(_distribute(acq, rounds) + [int(finish)])
    return rounds, budgets, epochs


class _ContinualMemberTracker(Callback):
    """Track overall best validation weights and persist live end-of-stage weights."""

    def __init__(self, best_path, last_path, monitor, *, best_score=float('inf'), best_epoch=None):
        super().__init__()
        self.best_path = Path(best_path)
        self.last_path = Path(last_path)
        self.monitor = monitor
        self.best_score = float(best_score)
        self.best_epoch = best_epoch
        self.final_score = float('inf')
        self.final_epoch = None
        self.final_start = None

    def on_train_epoch_end(self, trainer, pl_module):
        epoch = int(trainer.current_epoch) + 1
        value = float(trainer.callback_metrics[self.monitor])
        if not math.isfinite(value):
            raise FloatingPointError(f'Nonfinite continual validation metric {self.monitor}')
        if value < self.best_score:
            self.best_score = value
            self.best_epoch = epoch
            atomic_checkpoint(trainer, self.best_path, weights_only=True)
        if self.final_start is not None and epoch > self.final_start and value < self.final_score:
            self.final_score, self.final_epoch = value, epoch
            atomic_checkpoint(trainer, self.best_path.with_name('model.ckpt'), weights_only=True)
        if epoch == trainer.max_epochs:
            atomic_checkpoint(trainer, self.last_path, weights_only=True)


def _prepare_frozen_datamodule(dataset_path, cfg, validation, reference, reference_ids, training, fixed_draws, *, feedback_rows=False):
    dm = YeastDataModule(
        dataset_path=str(dataset_path),
        batch_size_synth=cfg.batch_size,
        val_batch_size=cfg.prediction_batch_size,
        num_workers=0,
        seed=cfg.seed,
        use_adj_matrix=False,
        norm_type='log1p',
        fit_scope=TRAIN_FIT_SCOPE,
    )
    dm.setup('fit')
    norm = NormalizationStats.from_datamodule(dm)
    for key in ('mean_y', 'std_y', 'p_mean', 'p_std', 's_c'):
        value = getattr(reference, key)
        setattr(norm, key, None if value is None else value.detach().cpu().clone())
    norm.bind(dm)
    dm._dataset_contract = dict(
        dm._dataset_contract,
        normalization_reference=dict(
            scope='already_revealed_shared_initial_training',
            count=len(reference_ids),
            rows_sha256=fingerprint(list(map(int, reference_ids))),
            version='continual_al_v1',
        ),
    )
    dm.set_validation_data(validation, metric=cfg.validation_metric)
    dataset = (FeedbackDataset if feedback_rows else GrowingDataset)(norm, draws=fixed_draws)
    dataset.refresh(training)
    dm.train_dataset_synth = dataset
    dm.num_workers = 0
    dm.drop_last_train = False
    return dm, norm


def _advance_member(
    member_index,
    stage_end,
    total_epochs,
    warmup,
    lr_schedule,
    stable_epochs,
    cfg,
    dm,
    member_dir,
    model_seed,
    identity,
    device,
    monitor,
    monitoring,
    wandb_run,
    plot_context,
    feedback=None,
):
    member_dir = Path(member_dir)
    member_dir.mkdir(parents=True, exist_ok=True)
    resume_path = member_dir / f'resume_{stage_end}.ckpt'
    best_path = member_dir / 'global_best.ckpt'
    last_path = member_dir / 'last_weights.ckpt'
    meta_path = member_dir / 'member_state.json'
    state = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    best_score = float(state.get('best_score', float('inf')))
    best_epoch = state.get('best_epoch')
    completed_epoch = int(state.get('completed_epoch', 0))

    if completed_epoch >= stage_end and last_path.exists() and best_path.exists():
        if feedback is not None:
            feedback.restore(state['feedback_sha256'])
        history = read_history(member_dir / 'history.csv')
        return dict(
            completed_epoch=completed_epoch,
            best_score=best_score,
            best_epoch=best_epoch,
            optimizer_steps=int(state['optimizer_steps']),
            adam_step=float(state['adam_step']),
            history=history,
        )

    pl.seed_everything(model_seed, workers=True)
    dm.loader_generator = torch.Generator().manual_seed(model_seed)
    model = YeastLitModule(
        model_name=cfg.model,
        num_vars=dm.num_vars,
        param_dim=dm.num_params,
        width=cfg.width,
        modes=cfg.modes,
        n_blocks=cfg.n_blocks,
        loss_type=cfg.loss,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        max_epochs=int(total_epochs),
        warmup_epochs=int(warmup),
        min_lr=cfg.min_lr,
        norm_type=dm.norm_type,
        seq_len=dm.T_STEPS,
        system_id=dm.system_id,
        lr_schedule=lr_schedule,
        stable_epochs=int(stable_epochs),
    )
    if cfg.loss == 'rel_l2':
        model.criterion.eps = cfg.relative_l2_eps

    test_monitor = EpochTestMonitor(monitoring, batch_size=dm.val_batch_size) if (monitoring and member_index == 0) else None
    recorder = EpochSummaryCallback(
        output=member_dir,
        identity=identity,
        generator=dm.loader_generator,
        wandb_run=wandb_run if member_index == 0 else None,
        round_index=0,
        member=member_index,
        monitor=monitor,
        test_monitor=test_monitor,
    )
    tracker = _ContinualMemberTracker(
        best_path, last_path, monitor, best_score=best_score, best_epoch=best_epoch
    )
    tracker.final_start = stable_epochs
    callbacks = ([test_monitor] if test_monitor is not None else []) + [recorder, tracker]
    if feedback is not None:
        callbacks.append(feedback)
    accelerator = 'gpu' if str(device).startswith('cuda') else 'cpu'
    device_index = int(str(device).split(':')[1]) if ':' in str(device) else 0
    trainer = make_trainer(
        max_epochs=int(stage_end),
        logger=False,
        enable_checkpointing=False,
        callbacks=callbacks,
        accelerator=accelerator,
        devices=[device_index] if accelerator == 'gpu' else 1,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    previous_resume = member_dir / f'resume_{completed_epoch}.ckpt'
    ckpt_arg = str(previous_resume) if completed_epoch else None
    trainer.fit(model, datamodule=dm, ckpt_path=ckpt_arg, weights_only=False)
    atomic_checkpoint(trainer, resume_path, weights_only=False)
    opt = trainer.optimizers[0]
    adam_steps = [float(s['step']) for s in opt.state.values() if 'step' in s]
    adam_step = max(adam_steps, default=0.0)
    steps = int(trainer.global_step)
    history = recorder.history
    write_history(member_dir / 'history.csv', history)
    if member_index == 0:
        loss_figure(
            history,
            member_dir / 'loss.png',
            title=f'Continual AL ({identity.get("method", "")})',
            context=dict(
                plot_context,
                training_rows=len(dm.train_dataset_synth.training.inputs.ids),
                warmup=warmup,
            ),
        )
    model.cpu()
    del trainer, model
    if str(device).startswith('cuda'):
        torch.cuda.empty_cache()

    updated = dict(
        completed_epoch=int(stage_end),
        best_score=float(tracker.best_score),
        best_epoch=int(tracker.best_epoch) if tracker.best_epoch is not None else None,
        optimizer_steps=steps,
        adam_step=adam_step,
        last_weights_sha256=file_sha256(last_path),
        best_weights_sha256=file_sha256(best_path),
        final_best_epoch=tracker.final_epoch,
        final_best_score=tracker.final_score if tracker.final_epoch is not None else None,
    )
    if feedback is not None:
        updated['feedback_sha256'] = feedback.save()
    atomic_json(meta_path, updated)
    previous_resume.unlink(missing_ok=True)
    return dict(updated, history=history)


def run_continual(
    protocol,
    pool,
    method,
    output,
    *,
    device='cpu',
    continual_config=None,
    lhs_config=None,
    diagnostic_only=False,
    plots=False,
    wandb_enabled=False,
):
    if method not in CONTINUAL_METHODS:
        raise ValueError(f'Unsupported continual method {method!r}; choose from {CONTINUAL_METHODS}')
    generating = method in GENERATORS
    continual = ContinualConfig(**(continual_config or {})).validate()
    compass_lite.validate(method, pool, continual)
    full_hggs = method in HGGS_DISTANCE
    if full_hggs and (pool != 'lhs' or continual.generation_mode != 'continuous' or lhs_config is None):
        raise ValueError(f'{method} requires continuous generation with the frozen LHS specification')
    labelled_gf = full_hggs or (method == 'hggs_gf_mgs' and continual.generation_mode != 'continuous')
    if method in REFERENCE_DESIGNS or method in compass_lite.POOL_METHODS:
        spec = Method(method, family='ours', mutation_only=True)
    else:
        spec = Method(method, track='B' if labelled_gf else 'C') if generating else method_spec(method)
    if spec.mutation_only and pool != 'mutation':
        raise ValueError(f'{method} requires mutation pool metadata; not supported on {pool}')
    if method in FIXED_UNIVERSE and continual.candidate_window == 'persistent' and continual.candidate_pool_size is not None:
        raise ValueError('This selector requires its fixed training-side universe')
    root = Path(protocol).resolve()
    root = root if root.is_dir() else root.parent
    definition = json.loads((root / 'protocol.json').read_text())
    cfg = BenchmarkConfig(**definition['config']).validate()
    if pool not in definition['pools']:
        raise ValueError(f'Unknown pool {pool!r}')
    if cfg.budgets[-1] <= cfg.budgets[0]:
        raise ValueError('Continual experiment requires final budget > initial budget')

    total_epochs = int(cfg.epochs[-1]) if continual.epochs is None else int(continual.epochs)
    acq_epochs = (
        max(1, int(round(total_epochs * 0.6)))
        if continual.acquisition_epochs is None
        else int(continual.acquisition_epochs)
    )
    warmup = (
        min(int(cfg.warmup[-1]), max(0, total_epochs - 1))
        if continual.warmup is None
        else int(continual.warmup)
    )
    if not 0 <= warmup < total_epochs or not 1 <= acq_epochs < total_epochs:
        raise ValueError('Invalid resolved continual epochs/warmup/acquisition_epochs')

    initial_budget, final_budget = int(cfg.budgets[0]), int(cfg.budgets[-1])
    acq_rounds, stage_budgets, stage_epochs = continual_schedule(
        initial_budget, final_budget, total_epochs, acq_epochs, continual.acquisition_rounds
    )
    stage_ends = np.cumsum(stage_epochs).astype(int).tolist()
    if continual.step_mode == 'natural':
        steps_per_epoch = None
        stage_steps_per_epoch = [math.ceil(b / cfg.batch_size) for b in stage_budgets]
        stage_draws = [int(b) for b in stage_budgets]
        total_optimizer_steps = int(sum(ep * sp for ep, sp in zip(stage_epochs, stage_steps_per_epoch)))
        training_exposure = 'continual_natural_epochs'
    else:
        steps_per_epoch = (
            int(continual.steps_per_epoch)
            if continual.steps_per_epoch is not None
            else math.ceil(final_budget / cfg.batch_size)
        )
        stage_steps_per_epoch = [steps_per_epoch] * len(stage_budgets)
        stage_draws = [steps_per_epoch * cfg.batch_size] * len(stage_budgets)
        total_optimizer_steps = int(steps_per_epoch * total_epochs)
        training_exposure = 'continual_fixed_steps'
    n_members = (
        int(continual.ensemble_members)
        if continual.ensemble_members is not None
        else (int(cfg.ensemble_members) if spec.ensemble else 1)
    )
    if spec.ensemble and n_members < 2:
        raise ValueError(f'Ensemble continual method {method!r} requires at least 2 members')

    monitor = {
        'normalized_loss': 'val_loss_synth',
        'sample_channel_rel_l2': 'val_sample_channel_rel_l2',
        'macro_trajectory_rel_l2': 'val_macro_rel_l2',
    }[cfg.validation_metric]

    settings = dict(
        workflow='continual_rounds_wsd_v2',
        protocol=definition['fingerprint'],
        pool=pool,
        method=method,
        seed=cfg.seed,
        training=asdict(cfg),
        continual=asdict(continual),
        resolved=dict(
            total_epochs=total_epochs,
            acquisition_epochs=int(sum(stage_epochs[:-1])),
            finish_epochs=int(stage_epochs[-1]),
            warmup=warmup,
            acquisition_rounds=acq_rounds,
            stage_budgets=list(stage_budgets),
            stage_epochs=list(stage_epochs),
            step_mode=continual.step_mode,
            steps_per_epoch=steps_per_epoch,
            stage_steps_per_epoch=stage_steps_per_epoch,
            total_optimizer_steps=total_optimizer_steps,
            lr_schedule=continual.lr_schedule,
            ensemble_members=n_members,
            candidate_pool_size=continual.candidate_pool_size,
            candidate_window=continual.candidate_window,
            generation_mode=continual.generation_mode if generating else None,
        ),
        normalization='initial_train_frozen',
        training_exposure=training_exposure,
        sources=continual_sources(),
        diagnostic_only=diagnostic_only,
        lhs_config_sha256=None if lhs_config is None else file_sha256(lhs_config),
    )

    from ..layout import experiment_directory
    directory = experiment_directory(output, cfg, pool, method, kind='continual_rounds')
    with (
        experiment_lock(directory),
        resource_slot('experiment', 'continual pool AL experiment'),
        exclusive_gpu_slot(device),
        tee_experiment_log(directory / 'train.log'),
    ):
        state_dir = directory / '_state'
        data_dir = directory / 'data'
        config_path = directory / 'config.json'
        if config_path.exists() and json.loads(config_path.read_text()) != settings:
            raise ValueError('Continual AL configuration/source changed; use a new experiment directory')
        done = directory / 'completion.json'
        if (state_dir / 'completion.json').exists():
            done = state_dir / 'completion.json'
        if done.exists():
            report = json.loads(done.read_text())
            if report.get('accepted') != final_budget:
                raise ValueError('Completed continual AL budget mismatch')
            for relative, digest in report['artifacts'].items():
                if file_sha256(directory / relative) != digest:
                    raise ValueError(f'Completed continual artifact changed: {relative}')
            for relative, digest in definition['artifacts'].items():
                if file_sha256(root / relative) != digest:
                    raise ValueError('Frozen protocol artifact changed')
            if done.parent == directory and state_dir.exists():
                shutil.rmtree(state_dir)
            return directory

        state_dir.mkdir(parents=True, exist_ok=True)
        data_dir.mkdir(exist_ok=True)
        atomic_json(config_path, settings)
        with resource_slot('data', 'continual AL frozen cohorts'):
            cohorts = FrozenCohorts(
                root, pool, cfg, diagnostic_only=diagnostic_only, lhs_config=lhs_config, verify_generation=generating,
                test_scope=continual.test_scope,
            )
            with np.load(root / f'{pool}_inputs.npz', allow_pickle=False) as z:
                inputs = {k: z[k] for k in z.files}
            with np.load(root / f'{pool}_split.npz') as z:
                allowed = z['candidates']
                random_order = z['random_order'] if 'random_order' in z.files else allowed
            if not generating and method not in {'low_rank', 'clustering_sensitivity'} and final_budget > len(allowed):
                raise ValueError('Continual final budget exceeds candidate pool size')
            oracle = LabelOracle(cohorts.source, allowed, data_dir / 'label_access.json', track=spec.track)
            reference_ids = cohorts.initial_rows.copy()
            ref_set = set(map(int, reference_ids))
            ordered_pool = np.asarray([int(r) for r in random_order if int(r) not in ref_set], dtype=int)
            shards = [np.asarray(s, dtype=int) for s in np.array_split(ordered_pool, acq_rounds)]
            if not generating and continual.candidate_window == 'disjoint_shard':
                for r_idx, (shard, add_n) in enumerate(zip(shards, np.diff(stage_budgets))):
                    if len(shard) < int(add_n):
                        raise ValueError(f'Disjoint shard {r_idx} size {len(shard)} < round budget {int(add_n)}')
            metadata = None
            if method in compass_lite.POOL_METHODS:
                metadata = compass_lite.read_metadata(cohorts.source, allowed)
            elif spec.family == 'ours' and method not in REFERENCE_DESIGNS:
                keys = ('candidate_metadata_json', 'overrides_json') if 'overrides_json' in cohorts.source.fields else ('candidate_metadata_json',)
                raw = cohorts.source.read(np.arange(cohorts.source.count), keys)
                metadata = [json.loads(str(row)) for row in raw['candidate_metadata_json']]
                if 'overrides_json' in raw:
                    for row, override in zip(metadata, raw['overrides_json']):
                        row['_effective_overrides'] = json.loads(str(override))
                metadata = tuple(metadata)

        initial_truth = oracle.reveal(reference_ids)['data']
        reference = NormalizationStats.fit(cohorts.initial_inputs.params, initial_truth)
        full_gf = None
        if full_hggs:
            full_gf = prepare_gf(directory, cfg, cohorts, inputs, oracle, reference,
                                 device, stage_epochs[0], stage_draws[0] if steps_per_epoch else None,
                                 distance_mode=HGGS_DISTANCE[method])
        stream = state_dir / 'main'
        stream.mkdir(exist_ok=True)
        init_snapshot = data_dir / 'initial_dataset.json'
        if not init_snapshot.exists():
            cohorts.source.snapshot(
                init_snapshot,
                cohorts.initial_rows if full_hggs else reference_ids,
                provenance=dict(role='hggs_retained_gf' if full_hggs else 'continual_initial_normalization_fit',
                                source_trajectories_copied=False),
            )

        surrogate_gf = (method == 'hggs_gf_mgs' and continual.generation_mode == 'continuous')
        gf = (RoundGF(directory, cfg, cohorts, inputs, oracle, stage_budgets,
                      surrogate_gf=surrogate_gf, shards=shards if surrogate_gf else None)
              if method == 'hggs_gf_mgs' else None)
        oed_search_size = len(shards[0]) if shards else max(1, len(ordered_pool) // acq_rounds)
        generator = (GeneratedRounds(directory, cfg, method, cohorts, pool, lhs_config, device, continual.workers, gf,
                                     generation_mode=continual.generation_mode, oed_search_size=oed_search_size,
                                     compass_permute_step_b=continual.compass_permute_step_b,
                                     compass_permute_step5=continual.compass_permute_step5)
                     if generating else None)
        selector = RoundSelector(method, final_budget-initial_budget, child_seed(cfg.seed, 'selection', 0), state_dir,
                                 initial_budget=initial_budget, candidate_window=continual.candidate_window)
        if method in compass_lite.POOL_METHODS:
            selector.lite_prior = compass_lite.frequencies(input_view(inputs, allowed, metadata))
            selector.lite_scales = channel_reference_scales(initial_truth).numpy()
        state_file = state_dir / 'continual_state.json'
        if state_file.exists():
            saved_state = json.loads(state_file.read_text())
            selected = list(map(int, saved_state['selected_ids']))
            stage_records = list(saved_state['stage_records'])
            factors = saved_state['slot_factors']
        else:
            selected = list(range(initial_budget)) if generating else list(map(int, reference_ids))
            factors = [1.] * initial_budget
            stage_records = []

        context_base = dict(
            model=cfg.model,
            loss=cfg.loss,
            pool=pool,
            method=f'{method}_continual',
            training_rows=final_budget,
            seed=cfg.seed,
            warmup=warmup,
            final_window_start=stage_ends[-2]+1,
        )
        wandb_run = None
        started = time.monotonic()
        try:
            if wandb_enabled:
                import wandb
                os.environ['WANDB_MODE'] = 'offline'
                wandb_run = wandb.init(
                    project='budding_sampling_continual',
                    mode='offline',
                    dir=str(directory),
                    config=settings,
                )

            primary_history = read_history(stream / 'history.csv') if (stream / 'history.csv').exists() else []
            for stage_idx, (budget, stage_end) in enumerate(zip(stage_budgets, stage_ends)):
                if stage_idx < len(stage_records):
                    continue
                if len(selected) != budget:
                    raise RuntimeError(f'Continual stage {stage_idx} row count {len(selected)} != expected {budget}')
                rows, weights = (training_rows(selected, factors) if method in WEIGHTED and stage_idx else (selected, None))
                stage_training = (generator.training(budget) if generating else
                    QueriedTraining(input_view(inputs, rows, metadata), oracle.reveal(rows)['data']))
                feedback = None
                if method in ('ogas_round', 'breed') and continual.generation_mode == 'continuous' and stage_idx < acq_rounds:
                    callback = BreedFeedback if method == 'breed' else OnlineOGASFeedback
                    stem = 'breed' if method == 'breed' else 'ogas'
                    feedback = callback(
                        generator.policy.controller, stream / f'{stem}_feedback_{stage_end}.npz',
                        budget, stage_budgets[stage_idx + 1],
                        stage_steps_per_epoch[stage_idx] * stage_epochs[stage_idx],
                        stage_draws[stage_idx] * stage_epochs[stage_idx], loss_name=cfg.loss)
                    if method == 'ogas_round':
                        feedback.bind(generator.policy, stage_training.inputs)
                stage_data = stage_training.trajectories
                dm, norm = _prepare_frozen_datamodule(
                    init_snapshot, cfg, cohorts.validation, reference, reference_ids, stage_training,
                    stage_draws[stage_idx], feedback_rows=feedback is not None,
                )
                if weights is not None:
                    dm.train_dataset_synth.set_weights(weights)
                member_summaries = []
                for m in range(n_members):
                    member_dir = stream if m == 0 else state_dir / f'member_{m}'
                    m_identity = dict(
                        workflow=settings['workflow'],
                        configuration=fingerprint(settings),
                        method=method,
                        member=m,
                        experiment_seed=cfg.seed,
                    )
                    with log_stage(
                        'continual stage training',
                        method=method,
                        stage=stage_idx,
                        member=m,
                        samples=budget,
                        end_epoch=stage_end,
                    ):
                        summary = _advance_member(
                            m,
                            stage_end,
                            total_epochs,
                            warmup,
                            continual.lr_schedule,
                            int(sum(stage_epochs[:-1])),
                            cfg,
                            dm,
                            member_dir,
                            child_seed(cfg.seed, 'continual_model', 0, m),
                            m_identity,
                            device,
                            monitor,
                            cohorts.monitoring,
                            wandb_run,
                            context_base,
                            feedback=feedback if m == 0 else None,
                        )
                    member_summaries.append(summary)
                    if m == 0:
                        primary_history = summary['history']

                selection_info = None
                if stage_idx < acq_rounds:
                    next_budget = stage_budgets[stage_idx + 1]
                    add_count = next_budget - len(selected)
                    live_members = []
                    predictor = None
                    if feedback is None:
                        for m in range(n_members):
                            m_dir = stream if m == 0 else state_dir / f'member_{m}'
                            m_model, _ = load_model_from_checkpoint(m_dir / 'last_weights.ckpt', device=device)
                            live_members.append(m_model)
                        predictor = Predictor(
                            live_members,
                            norm,
                            stage_data.shape[-1],
                            device,
                            cfg.prediction_batch_size,
                            child_seed(cfg.seed, 'continual_feature_sketch', stage_idx),
                        )
                    selected_set = set(selected)
                    sel_started = time.monotonic()
                    if generating:
                        chosen, new_factors, details = generator.acquire(budget, next_budget, predictor, feedback=feedback)
                        candidate_count = details.get('available_candidates')
                    else:
                        if continual.candidate_window == 'disjoint_shard':
                            remaining = shards[stage_idx]
                        else:
                            excluded = set(reference_ids) if method in FIXED_UNIVERSE else selected_set
                            remaining = np.asarray([int(r) for r in allowed if int(r) not in excluded], dtype=int)
                        if continual.candidate_pool_size is not None and len(remaining) > continual.candidate_pool_size:
                            cand_rng = np.random.default_rng(child_seed(cfg.seed, 'continual_candidate_subsample', stage_idx))
                            remaining = np.sort(cand_rng.choice(remaining, continual.candidate_pool_size, replace=False))
                        sel_ctx = SamplingContext(
                            input_view(inputs, remaining, metadata),
                            stage_training,
                            predictor,
                            child_seed(cfg.seed, 'continual_selection', stage_idx),
                            device,
                            cfg.sketch_dim,
                            oracle.scoring_reader if spec.track == 'B' else None,
                        )
                        candidate_count = len(remaining)
                        with resource_slot('scoring', f'continual AL selection ({method})'):
                            chosen, new_factors, details = selector.choose(sel_ctx, add_count, budget-initial_budget)
                    sel_seconds = time.monotonic() - sel_started
                    for m_model in live_members:
                        m_model.cpu()
                    del live_members, predictor
                    if str(device).startswith('cuda'):
                        torch.cuda.empty_cache()

                    chosen = list(map(int, chosen))
                    if len(new_factors) != add_count or not np.isfinite(new_factors).all() or np.min(new_factors)<0:
                        raise RuntimeError('Invalid selection weights')
                    factors.extend(map(float, new_factors))
                    if len(chosen) != add_count or (method not in {'low_rank', 'clustering_sensitivity'} and
                        (len(set(chosen)) != add_count or set(chosen) & selected_set)):
                        raise RuntimeError('Continual selector returned duplicate or wrong-sized batch')
                    selected.extend(chosen)
                    selection_info = dict(
                        added=add_count,
                        candidate_pool_evaluated=candidate_count,
                        seconds=sel_seconds,
                        diagnostics=_json_safe(details),
                        unique_training_rows=len(set(selected)),
                    )
                    log_event(
                        'ACQUIRE',
                        'continual pool AL batch selected',
                        method=method,
                        stage=stage_idx,
                        end_epoch=stage_end,
                        added=add_count,
                        total_selected=len(selected),
                        seconds=round(sel_seconds, 2),
                    )

                stage_records.append(
                    dict(
                        stage=stage_idx,
                        training_rows=budget,
                        stage_epochs=int(stage_epochs[stage_idx]),
                        end_epoch=int(stage_end),
                        optimizer_steps_total=int(member_summaries[0]['optimizer_steps']),
                        adam_step=float(member_summaries[0]['adam_step']),
                        best_validation_error=float(member_summaries[0]['best_score']),
                        best_epoch=member_summaries[0]['best_epoch'],
                        selection=selection_info,
                    )
                )
                atomic_json(state_file, dict(selected_ids=selected, slot_factors=factors, stage_records=stage_records))

            final_snapshot = data_dir / 'dataset.json'
            rows, weights = training_rows(selected, factors) if method in WEIGHTED else (selected, None)
            source = TrajectoryStore(generator.store.publish(acq_rounds)) if generating else cohorts.source
            source.snapshot(
                final_snapshot,
                rows, weights=weights,
                provenance=dict(
                    role='continual_final_cohort',
                    method=method,
                    workflow=settings['workflow'],
                    source_trajectories_copied=False,
                ),
            )
            primary_model, _ = load_model_from_checkpoint(stream / 'model.ckpt', device=device)
            primary_predictor = Predictor(
                [primary_model], reference, initial_truth.shape[-1], device, cfg.prediction_batch_size
            )
            with log_stage('continual independent evaluation', method=method, samples=len(selected)):
                metrics = cohorts.evaluate(
                    primary_predictor,
                    directory / 'eval',
                    0,
                    len(selected),
                    plots=plots,
                    context={k: v for k, v in context_base.items() if k not in ('warmup', 'loss')},
                )
            save_progress_reports(
                directory,
                [dict(round=0, training_rows=len(rows), metrics=metrics, training_draw_slots=len(selected),
                      unique_training_inputs=len(rows), optimizer_steps=stage_records[-1]['optimizer_steps_total'])],
                [(0, primary_history)],
                {0: context_base},
                directory,
            )
            primary_model.cpu()
            if wandb_run is not None:
                wandb_run.log({
                    f'evaluation/{k}/sample_channel_rel_l2_physical': v['sample_channel_rel_l2']
                    for k, v in metrics.items()
                })

            ensemble_metrics = None
            if n_members > 1:
                ens_models = []
                for m in range(n_members):
                    m_dir = stream if m == 0 else state_dir / f'member_{m}'
                    m_model, _ = load_model_from_checkpoint(m_dir / 'model.ckpt', device=device)
                    ens_models.append(m_model)
                ens_predictor = Predictor(
                    ens_models, reference, initial_truth.shape[-1], device, cfg.prediction_batch_size
                )
                with log_stage('continual ensemble evaluation', method=method, members=n_members):
                    ensemble_metrics = cohorts.evaluate(
                        ens_predictor,
                        directory / 'eval_ensemble',
                        0,
                        len(selected),
                        plots=False,
                        context={k: v for k, v in context_base.items() if k not in ('warmup', 'loss')},
                    )
                for m_model in ens_models:
                    m_model.cpu()

            retrain_metrics = None
            retrain_dir = directory / 'retrain'
            if continual.retrain_final:
                if str(device).startswith('cuda'):
                    torch.cuda.empty_cache()
                retrain_dir.mkdir(exist_ok=True)
                full_training = (generator.training(final_budget) if generating else
                    QueriedTraining(input_view(inputs, rows, metadata), source.read(rows)['data']))
                retrain_epochs = int(cfg.epochs[-1])
                retrain_warmup = min(int(cfg.warmup[-1]), max(0, retrain_epochs - 1))
                retrain_cfg = replace(cfg, budgets=(len(rows),), epochs=(retrain_epochs,), warmup=(retrain_warmup,))
                retrain_context = dict(
                    model=cfg.model,
                    loss=cfg.loss,
                    pool=pool,
                    method=f'{method}_continual_retrain',
                    training_rows=len(selected),
                    seed=cfg.seed,
                    warmup=retrain_warmup,
                )
                with log_stage('continual collected-set cold-start retrain', method=method, epochs=retrain_epochs):
                    rmodel, rnorm, _ = fit_round(
                        retrain_cfg,
                        0,
                        full_training,
                        cohorts.validation,
                        retrain_dir,
                        child_seed(cfg.seed, 'retrain', 0, 0),
                        device=device,
                        dataset_path=final_snapshot, weights=weights,
                        identity=dict(
                            workflow=settings['workflow'],
                            role='cold_start_final_retrain',
                            configuration=fingerprint(settings),
                        ),
                        state_dir=state_dir / 'retrain_primary',
                        plot_context=retrain_context,
                        monitoring=cohorts.monitoring,
                        wandb_run=wandb_run,
                    )
                rpredictor = Predictor([rmodel], rnorm, initial_truth.shape[-1], device, cfg.prediction_batch_size)
                with log_stage('continual collected-set cold-start evaluation', samples=len(selected)):
                    retrain_metrics = cohorts.evaluate(
                        rpredictor,
                        retrain_dir / 'eval',
                        0,
                        len(selected),
                        plots=plots,
                        context={k: v for k, v in retrain_context.items() if k not in ('warmup', 'loss')},
                    )
                rmodel.cpu()


            if continual_sources() != settings['sources']:
                raise RuntimeError('Sampling source changed during continual experiment')
            report = dict(
                status='complete',
                accepted=len(selected),
                shared_initial_labels=len(reference_ids),
                newly_accepted=len(selected) - initial_budget,
                training_draw_slots=len(selected),
                unique_training_inputs=len(rows),
                unique_labels_accessed=len(oracle.revealed) + (generator.store.count-len(generator.store.initial_rows) if generating else 0),
                final_best_epoch=json.loads((stream/'member_state.json').read_text())['final_best_epoch'],
                global_best_epoch=stage_records[-1]['best_epoch'],
                result_layout=2,
                global_best_score=stage_records[-1]['best_validation_error'],
                primary_checkpoint='model/model.ckpt',
                last_checkpoint='model/last_weights.ckpt',
                generation_costs=generator.costs() if generating else None,
                auxiliary_fno_optimizer_steps=(n_members-1)*stage_records[-1]['optimizer_steps_total'],
                logical_label_reads=oracle.accesses,
                optimizer_steps=int(stage_records[-1]['optimizer_steps_total']),
                adam_step=float(stage_records[-1]['adam_step']),
                main_model_resets=0,
                ensemble_members=n_members,
                lr_schedule=continual.lr_schedule,
                total_epochs=total_epochs,
                acquisition_epochs=int(sum(stage_epochs[:-1])),
                finish_epochs=int(stage_epochs[-1]),
                step_mode=continual.step_mode,
                steps_per_epoch=steps_per_epoch,
                stage_steps_per_epoch=stage_steps_per_epoch,
                acquisition_rounds=acq_rounds,
                stage_budgets=list(stage_budgets),
                stage_epochs=list(stage_epochs),
                stage_records=stage_records,
                stream_metrics=metrics,
                ensemble_metrics=ensemble_metrics,
                retrain_final=continual.retrain_final,
                retrain_epochs=int(cfg.epochs[-1]) if continual.retrain_final else None,
                retrain_metrics=retrain_metrics,
                normalization='initial_train_frozen',
                training_exposure=training_exposure,
                candidate_window=continual.candidate_window,
                generation_mode=continual.generation_mode if generating else None,
                unique_unlabeled_candidates_seen=(
                    sum(int(r['selection']['candidate_pool_evaluated']) for r in stage_records
                        if r.get('selection') and r['selection'].get('candidate_pool_evaluated') is not None)
                    if (continual.candidate_window == 'disjoint_shard' or generating)
                    else len(ordered_pool)
                ),
                total_selection_seconds=float(sum(
                    r['selection']['seconds'] for r in stage_records if r.get('selection')
                )),
                seconds=time.monotonic() - started,
                sources_unchanged=True,
                source_trajectories_copied=False,
            )
            if full_hggs:
                coarse_count, _ = gf_plan(initial_budget)
                if (len(oracle.revealed) != coarse_count
                        or report['unique_labels_accessed'] != coarse_count + final_budget - initial_budget
                        or len(selected) != final_budget):
                    raise RuntimeError('Full HGGS query or training budget mismatch')
                report.update(gf_count=initial_budget, coarse_labels=coarse_count,
                              gf_distance_mode=full_gf['distance_mode'], gf_boundary_count=len(full_gf['boundary_ids']),
                              gf_optimizer_steps=full_gf['pilot_optimizer_steps'],
                              gf_seconds=full_gf['pilot_seconds'], mgs_cycles=acq_rounds,
                              gf_to_main_resets=1, main_model_resets=1,
                              total_seconds_including_gf=report['seconds'] + full_gf['pilot_seconds'])
                report['auxiliary_fno_optimizer_steps'] += full_gf['pilot_optimizer_steps']
                publish_file(state_dir/'hggs_full_gf.json', data_dir/'hggs_full_gf.json')
            write_acquisitions(directory/'acquisitions.csv', selected, factors, stage_records, pool,
                               generator.store if generating else None)
            publish_file(stream/'history.csv', directory/'history.csv')
            for name in ('model.ckpt', 'last_weights.ckpt'):
                publish_file(stream/name, directory/'model'/name)
            for m in range(1, n_members):
                name = f'member_{m}'
                publish_file(state_dir/name/'model.ckpt', directory/'model'/name/'model.ckpt')
            for name in ('cluster_distribution.npz', 'hggs_round_gf.json', 'ode_attempts.jsonl', 'acquisition.jsonl'):
                if (state_dir/name).exists():
                    publish_file(state_dir/name, data_dir/name)
            artifact_paths = [directory/name for name in (
                'config.json', 'loss.png', 'performance.csv', 'history.csv', 'acquisitions.csv')]
            for name in ('model', 'data', 'eval', 'eval_ensemble', 'retrain'):
                artifact_paths.extend((directory/name).rglob('*'))
            report['artifacts'] = {
                str(p.relative_to(directory)): file_sha256(p)
                for p in artifact_paths if p.is_file()
            }
            # Keep recovery available until the durable completion marker exists.
            log_event('CHECKPOINT', 'primary selected by terminal synthetic validation',
                      best_epoch=report['final_best_epoch'], global_diagnostic_epoch=report['global_best_epoch'],
                      optimizer_steps=report['optimizer_steps'], checkpoint=report['primary_checkpoint'])
            atomic_json(done, report)
            shutil.rmtree(state_dir)
            log_event('COMPLETE', 'continual pool AL experiment', path=directory, samples=len(selected))
            return directory
        finally:
            if wandb_run is not None:
                wandb_run.finish()
