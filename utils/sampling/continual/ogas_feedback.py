"""Training-only Breed and OGAS feedback for one continual stage, independent of model gradients."""
from collections import deque

import numpy as np
from pytorch_lightning.callbacks import Callback
import torch

from budding_yeast_v2.data.dataset_archive import file_sha256
from ..generation.hggs_stages import GrowingDataset


def feedback_nrmse(pred, truth):
    """Author nRMSE for reference checks only. Formal runs follow criterion.per_sample."""
    y = truth.float().flatten(1)
    rmse = (pred.float().flatten(1) - y).square().mean(1).sqrt()
    return rmse / y.square().mean(1).sqrt().clamp_min(1e-6)


def breed_delta(errors):
    """Melissa breed_utils.calculate_delta_loss, with a zero-spread guard."""
    centered = errors - errors.mean()
    spread = errors.std(unbiased=False)
    return centered.clamp_min(0) / torch.where(spread == 0, torch.ones_like(spread), spread)


class FeedbackDataset(GrowingDataset):
    """Keep the local store row even when fixed-size tiled draws repeat a sample."""

    def __getitems__(self, indices):
        batch = super().__getitems__(indices)
        for item, index in zip(batch, indices, strict=True):
            item['feedback_row'] = int(index) % len(self.training.inputs.ids)
        return batch


class _BatchFeedback(Callback):
    """Listen only to the training criterion, leaving its inputs and gradients intact."""

    def __init__(self, path, rows, target, expected_batches, expected_draws, *, loss_name):
        self.path = path
        self.loss_name = loss_name
        self.rows, self.target = rows, target
        self.expected_batches, self.expected_draws = expected_batches, expected_draws
        self.batches = self.draws = 0
        self.handle = self.pending = None

    @torch.no_grad()
    def _capture(self, module, args):
        if self.pending is not None:
            raise RuntimeError('Expected one criterion invocation per training batch')
        pred, truth = args[:2]
        values = module.per_sample(pred, truth)
        if values.shape != (len(pred),):
            raise ValueError('Training criterion must produce one scalar per trajectory')
        self.pending = values.detach().float()

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        criterion = pl_module.criterion
        if not callable(getattr(criterion, 'per_sample', None)):
            raise TypeError(f'{self.loss_name} must expose per_sample(pred, target) for sampling feedback')
        if pl_module.hparams.loss_type != self.loss_name:
            raise ValueError('Training objective and feedback configuration disagree')
        self.handle = criterion.register_forward_pre_hook(self._capture)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.handle.remove()
        self.handle = None
        if self.pending is None:
            raise RuntimeError('Feedback missed the training forward pass')
        self.observe(batch['feedback_row'].detach().cpu().numpy(), self.pending.cpu().numpy())
        self.pending = None

    def teardown(self, trainer, pl_module, stage):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None


class OGASFeedback(_BatchFeedback):
    """Collect per-example training loss from the actual criterion inputs, never from validation or a second pass.

    Only new FIFO entries and the updated moving statistics are staged here.
    The generator commits these together with its trained state at the round boundary.
    """

    def __init__(self, controller, path, rows, target, expected_batches, expected_draws, *, loss_name):
        super().__init__(path, rows, target, expected_batches, expected_draws, loss_name=loss_name)
        self.config = controller.config
        self.mean, self.scale = controller.signal_mean, controller.signal_scale
        self.bounds = deque(controller.signal_bounds, maxlen=self.config.signal_window)
        self.tail = deque(maxlen=self.config.capacity)

    def observe(self, rows, losses):
        # Melissa HistoryManager._zscore_losses: EMA starts at (0, 1),
        # uses population std and caps the upper tail only.
        losses = np.asarray(losses, dtype=np.float32)
        if (losses.ndim != 1 or not len(losses) or not np.isfinite(losses).all()
                or (losses < 0).any() or rows.shape != losses.shape
                or rows.min() < 0 or rows.max() >= self.rows):
            raise ValueError('Invalid OGAS training feedback')
        d = self.config.ema_decay
        self.mean = d * self.mean + (1 - d) * float(losses.mean())
        self.scale = d * self.scale + (1 - d) * float(losses.std())
        scores = np.minimum((losses - self.mean) / (self.scale + 1e-8), self.config.maximum_signal)
        self.bounds.append((float(scores.min()), float(scores.max())))
        self.tail.extend(zip(rows, scores))
        self.batches += 1
        self.draws += len(rows)

    def save(self):
        if (self.batches, self.draws) != (self.expected_batches, self.expected_draws):
            raise RuntimeError('OGAS feedback counts do not match stage')
        rows, signals = zip(*self.tail)
        tmp = self.path.with_suffix('.tmp')
        with tmp.open('wb') as handle:
            np.savez(handle, metric="training_loss", loss_name=self.loss_name, rows=rows, signals=signals, mean=self.mean, scale=self.scale,
                     bounds=list(self.bounds), target=self.target, budget=self.rows,
                     batches=self.batches, draws=self.draws)
        tmp.replace(self.path)
        return file_sha256(self.path)

    def restore(self, digest):
        if file_sha256(self.path) != digest:
            raise ValueError('Changed OGAS training feedback')
        with np.load(self.path, allow_pickle=False) as saved:
            if (saved['metric'].item() != 'training_loss' or saved['loss_name'].item() != self.loss_name):
                raise ValueError('Incompatible OGAS feedback metric')
            if (int(saved['target']), int(saved['budget']), int(saved['batches']), int(saved['draws'])) != (
                    self.target, self.rows, self.expected_batches, self.expected_draws):
                raise ValueError('OGAS feedback stage mismatch')
            self.batches, self.draws = self.expected_batches, self.expected_draws
            self.mean, self.scale = float(saved['mean']), float(saved['scale'])
            self.bounds = deque(map(tuple, saved['bounds'].tolist()), maxlen=self.config.signal_window)
            self.tail = deque(zip(saved['rows'], saved['signals'], strict=True), maxlen=self.config.capacity)

    def apply(self, controller, encoded, reference_flags, target):
        if (target != self.target or len(encoded) != self.rows or len(reference_flags) != self.rows
                or self.batches != self.expected_batches or self.draws != self.expected_draws
                or len(self.tail) != min(self.draws, self.config.capacity)):
            raise ValueError('Incomplete or misaligned OGAS training history')
        rows, signals = zip(*self.tail)
        ids = np.asarray(rows, dtype=np.int64)
        controller.signal_mean, controller.signal_scale = self.mean, self.scale
        controller.signal_initialized = True
        controller.signal_bounds = list(self.bounds)
        controller.append_standardized(encoding=encoded[ids], scores=signals,
                                       flags=np.asarray(reference_flags, dtype=bool)[ids])


class BreedFeedback(_BatchFeedback):
    """Melissa LastN and running moments with one whole trajectory per store row.

    Stage-local increments keep interrupted training independent of a partly
    committed generation round. The frozen controller applies them once.
    """

    def __init__(self, controller, path, rows, target, expected_batches, expected_draws, *, loss_name):
        super().__init__(path, rows, target, expected_batches, expected_draws, loss_name=loss_name)
        self.sums = np.zeros(rows, dtype=np.float64)
        self.counts = np.zeros(rows, dtype=np.int64)
        self.last = np.zeros(rows, dtype=np.int64)

    def observe(self, rows, losses):
        rows = np.asarray(rows)
        losses = np.asarray(losses, dtype=np.float32)
        if (rows.ndim != 1 or not len(rows) or rows.dtype.kind not in 'iu'
                or rows.shape != losses.shape or rows.min() < 0 or rows.max() >= self.rows
                or not np.isfinite(losses).all() or (losses < 0).any()):
            raise ValueError('Invalid Breed training feedback')
        delta = breed_delta(torch.from_numpy(losses)).numpy()
        # Repeated rows within one batch contribute multiple observations.
        np.add.at(self.sums, rows, delta)
        np.add.at(self.counts, rows, 1)
        np.maximum.at(self.last, rows, self.draws + np.arange(1, len(rows) + 1))
        self.draws += len(rows)
        self.batches += 1

    def _check(self):
        seen = self.last[self.counts > 0]
        if ((self.batches, self.draws) != (self.expected_batches, self.expected_draws)
                or any(a.shape != (self.rows,) for a in (self.sums, self.counts, self.last))
                or not np.isfinite(self.sums).all() or (self.sums < 0).any()
                or (self.counts < 0).any() or self.counts.sum() != self.draws
                or not len(seen) or seen.min() < 1 or seen.max() != self.draws
                or len(np.unique(seen)) != len(seen) or self.last[self.counts == 0].any()):
            raise ValueError('Incomplete or misaligned Breed training history')

    def save(self):
        self._check()
        tmp = self.path.with_suffix('.tmp')
        with tmp.open('wb') as handle:
            np.savez(handle, metric='batch_delta_training_loss', loss_name=self.loss_name, sums=self.sums, counts=self.counts,
                     last=self.last, target=self.target, budget=self.rows,
                     batches=self.batches, draws=self.draws)
        tmp.replace(self.path)
        return file_sha256(self.path)

    def restore(self, digest):
        if file_sha256(self.path) != digest:
            raise ValueError('Changed Breed training feedback')
        with np.load(self.path, allow_pickle=False) as saved:
            if (saved['metric'].item() != 'batch_delta_training_loss'
                    or saved['loss_name'].item() != self.loss_name
                    or (int(saved['target']), int(saved['budget'])) != (self.target, self.rows)):
                raise ValueError('Breed feedback stage mismatch')
            self.sums, self.counts, self.last = saved['sums'], saved['counts'], saved['last']
            self.batches, self.draws = int(saved['batches']), int(saved['draws'])
        self._check()

    def apply(self, controller, encoded, reference_flags, target):
        self._check()
        if target != self.target or len(encoded) != self.rows or len(reference_flags) != self.rows:
            raise ValueError('Breed feedback stage mismatch')
        controller.update_fitness(encoded, self.sums, self.counts, self.last)


class OnlineOGASFeedback(OGASFeedback):
    """Spread the auxiliary budget across batches. Replay only an uncommitted stage."""

    def __init__(self, controller, path, rows, target, expected_batches, expected_draws, *, loss_name):
        super().__init__(controller, path, rows, target, expected_batches, expected_draws, loss_name=loss_name)
        self.controller = controller
        self.update_batches = []
        self.ids = np.empty(expected_draws, dtype=np.int64)
        self.errors = np.empty(expected_draws, dtype=np.float32)
        self.ends = np.empty(expected_batches, dtype=np.int64)

    def bind(self, policy, inputs):
        self.prepared = policy.prepared_target == self.target
        if self.prepared:
            return
        n = len(policy.encoded_rows)
        if n < self.rows:
            added = policy.domain.encode(inputs.params[n:], rng=policy.rng)
            policy.encoded_rows = np.concatenate((policy.encoded_rows, added))
        self.encoded = policy.encoded_rows
        self.flags = np.asarray(policy.reference_flags, dtype=bool)
        if len(self.encoded) != self.rows or len(self.flags) != self.rows:
            raise ValueError('Misaligned OGAS feedback rows')

    def observe(self, rows, losses):
        if self.prepared:
            raise RuntimeError('Cannot train a frozen OGAS round')
        start = self.draws
        super().observe(rows, losses)
        self.ids[start:self.draws] = rows
        self.errors[start:self.draws] = losses
        self.ends[self.batches-1] = self.draws
        due = self.batches * self.config.updates // self.expected_batches
        if due > len(self.update_batches):
            # Commit only the new FIFO suffix. Earlier records already reside in the controller.
            previous = self.ends[self.update_batches[-1]-1] if self.update_batches else 0
            suffix = list(self.tail)[-int(self.draws-previous):]
            ids, scores = zip(*suffix)
            ids = np.asarray(ids, dtype=np.int64)
            self.controller.append_standardized(encoding=self.encoded[ids], scores=scores, flags=self.flags[ids])
            with torch.enable_grad():
                while len(self.update_batches) < due:
                    self.controller.online_step()
                    self.update_batches.append(self.batches)

    def save(self):
        if (self.batches, self.draws, len(self.update_batches)) != (
                self.expected_batches, self.expected_draws, self.config.updates):
            raise RuntimeError('OGAS auxiliary budget mismatch')
        tmp = self.path.with_suffix('.tmp')
        with tmp.open('wb') as f:
            np.savez(f, metric="training_loss", loss_name=self.loss_name, ids=self.ids, errors=self.errors, ends=self.ends, target=self.target,
                     rows=self.rows, updates=self.update_batches)
        tmp.replace(self.path)
        return file_sha256(self.path)

    def restore(self, digest):
        if file_sha256(self.path) != digest:
            raise ValueError('Changed OGAS feedback')
        with np.load(self.path, allow_pickle=False) as saved:
            if ('metric' not in saved or saved['metric'].item() != 'training_loss'
                    or saved['loss_name'].item() != self.loss_name):
                raise ValueError('OGAS feedback loss mismatch')
            ids, errors, ends = saved['ids'], saved['errors'], saved['ends']
            updates = saved['updates'].tolist()
            if (int(saved['target']) != self.target or int(saved['rows']) != self.rows
                    or len(ends) != self.expected_batches or ends[-1] != self.expected_draws
                    or len(ids) != len(errors) or len(ids) != ends[-1]):
                raise ValueError('OGAS feedback stage mismatch')
        if self.prepared:
            # Partial ODE recovery already loaded the post-training policy and RNG.
            self.batches, self.draws = self.expected_batches, self.expected_draws
            self.update_batches = updates
            return
        start = 0
        for end in ends:
            self.observe(ids[start:end], errors[start:end])
            start = end
        if self.update_batches != updates:
            raise ValueError('OGAS update schedule changed during recovery')

    def apply(self, controller, encoded, reference_flags, target):
        if (controller is not self.controller or self.prepared or target != self.target
                or len(self.update_batches) != self.config.updates or self.batches != self.expected_batches
                or self.draws != self.expected_draws):
            raise ValueError('Incomplete online OGAS stage')
        controller.signal_mean, controller.signal_scale = self.mean, self.scale
        controller.signal_initialized = True
        controller.signal_bounds = list(self.bounds)
        controller.cycles += 1
