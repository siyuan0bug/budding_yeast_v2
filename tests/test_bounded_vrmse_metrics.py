"""Unit tests for all-channel Bounded VRMSE, R2+, and fit_pass evaluation metrics."""
import csv
import json
import numpy as np
import pytest
import torch

from budding_yeast_v2.utils.evaluation import reporting
from budding_yeast_v2.utils.evaluation.metrics import (
    BOUNDED_VRMSE_FIT_THRESHOLD,
    bounded_vrmse_channels,
    calculate_metrics,
    channel_r2_metrics,
    channel_reference_scales,
    normalized_channel_errors,
    per_sample_metrics,
    safe_sample_channel_relative_errors,
    summarize,
)


def test_bounded_vrmse_is_scale_invariant_and_capped_at_one():
    t = np.linspace(0, 2 * np.pi, 200)
    y1 = np.sin(t)[None, None, :]
    p1 = (np.sin(t) + 0.1)[None, None, :]
    y2 = 500.0 * y1
    p2 = 500.0 * p1
    b1 = bounded_vrmse_channels(p1, y1)
    b2 = bounded_vrmse_channels(p2, y2)
    torch.testing.assert_close(b1, b2)
    assert float(b1[0, 0]) == pytest.approx(0.1 / np.std(np.sin(t)), rel=1e-6)
    # Catastrophic single-channel outlier caps cleanly at 1.0
    p_bad = (np.sin(t) + 100.0)[None, None, :]
    assert float(bounded_vrmse_channels(p_bad, y1)[0, 0]) == pytest.approx(1.0)


def test_zero_variance_fallback_ignores_small_const_jitter_and_catches_ko_flip():
    # 2 samples x 3 channels x 50 steps:
    # ch0: varying oscillator
    # ch1: conserved constant 2.0 everywhere (like CDC14T)
    # ch2: 1.0 in sample 0 (WT), 0.0 in sample 1 (KO, like CDH1T)
    t = np.linspace(0, 2 * np.pi, 50)
    y = np.zeros((2, 3, 50), dtype=np.float64)
    y[0, 0] = np.sin(t); y[1, 0] = np.cos(t)
    y[:, 1] = 2.0
    y[0, 2] = 1.0; y[1, 2] = 0.0

    p = y.copy()
    p[0, 1] += 0.002   # harmless 0.1% jitter on conserved total
    p[0, 2] += 0.003   # harmless 0.3% jitter on WT constant
    p[1, 2] = 0.8      # catastrophic 0 -> 0.8 KO flip on sample 1

    scales = channel_reference_scales(y)
    assert float(scales[1]) == pytest.approx(2.0)
    assert float(scales[2]) == pytest.approx(0.5)
    bv = bounded_vrmse_channels(p, y, channel_scales=scales)
    assert float(bv[0, 1]) < 0.005
    assert float(bv[0, 2]) < 0.01
    assert float(bv[1, 2]) == pytest.approx(1.0)


def test_summarize_and_export_consistency_budding_and_fission(tmp_path):
    rng = np.random.default_rng(42)
    t = np.linspace(0, 4 * np.pi, 60)
    for v_cnt, sys_id in [(39, 'budding'), (16, 'fission')]:
        y = np.sin(t)[None, None, :] * rng.uniform(0.5, 50.0, size=(4, v_cnt, 1))
        y[:, 1, :] = 2.0  # conserved constant channel
        p = y.copy()
        p[:2] += 0.05 * y[:2].std(axis=2, keepdims=True)  # 2 good samples
        p[2:] += 1.50 * np.maximum(y[2:].std(axis=2, keepdims=True), 1.0)  # 2 bad samples
        out_dir = tmp_path / sys_id
        summary = reporting.save_real_evaluation(p, y, [f'm{i}' for i in range(4)], out_dir)
        rows = list(csv.DictReader((out_dir / 'per_mutant_metrics.csv').open()))
        assert len(rows) == 4
        bvs = [float(r['bounded_vrmse']) for r in rows]
        r2s = [float(r['r2_pos']) for r in rows]
        passes = [r['fit_pass'] == 'True' for r in rows]
        assert summary['mean_bounded_vrmse'] == pytest.approx(np.mean(bvs), rel=1e-6)
        assert summary['mean_r2_pos'] == pytest.approx(np.mean(r2s), rel=1e-6)
        assert summary['fit_pass_count'] == sum(passes) == 2
        assert summary['fit_pass_rate'] == pytest.approx(0.5)
        assert summary['fit_pass_threshold'] == pytest.approx(BOUNDED_VRMSE_FIT_THRESHOLD)
        saved = json.loads((out_dir / 'global_metrics_denorm.json').read_text())['real_mutants']
        assert saved['primary_metric'] == 'mean_bounded_vrmse'
        assert saved['trajectory_metrics']['mean_bounded_vrmse'] == pytest.approx(summary['mean_bounded_vrmse'])
        assert saved['trajectory_metrics']['fit_pass_count'] == 2
        assert saved['trajectory_metrics']['safe_sample_channel_rel_l2'] == pytest.approx(
            np.mean([float(r['safe_rel_l2']) for r in rows]), rel=1e-6)
        assert saved['trajectory_metrics']['rmse'] == pytest.approx(np.sqrt(summary['all_variables']['MSE']), rel=1e-6)
        assert 'wape' not in summary
        if sys_id == 'budding':
            assert 0.0 <= saved['pattern_metrics']['six_group_accuracy'] <= 1.0


def test_safe_physical_rel_l2_scale_invariant_and_zero_knockout_safe():
    t = np.linspace(0, 2 * np.pi, 50)
    y = np.zeros((2, 3, 50), dtype=np.float64)
    y[0, 0] = np.sin(t) + 2.0; y[1, 0] = np.cos(t) + 2.0
    y[:, 1] = 2.0  # conserved constant
    y[0, 2] = 1.0; y[1, 2] = 0.0  # KO channel

    p = y.copy()
    p[0, 0] += 0.2
    p[0, 1] += 0.002
    p[1, 2] = 0.01  # tiny noise on KO=0 channel (old eps=0.01 would explode to 7.07!)

    s1 = safe_sample_channel_relative_errors(p, y)
    s2 = safe_sample_channel_relative_errors(500.0 * p, 500.0 * y)
    torch.testing.assert_close(s1, s2)
    assert float(s1[1, 2]) == pytest.approx(0.01 / 0.5, rel=1e-6)  # 0.02 instead of 7.07
    assert float(s1[0, 1]) < 0.001


def test_safe_relative_l2_loss_and_lit_module_validation_and_layout():
    import math
    from dataclasses import replace
    from types import SimpleNamespace
    from budding_yeast_v2.models.yeast_lit_module import YeastLitModule
    from budding_yeast_v2.utils.sampling.benchmark.protocol import BenchmarkConfig
    from budding_yeast_v2.utils.sampling.layout import profile
    from budding_yeast_v2.utils.training.losses import SafeRelativeL2Loss

    crit = SafeRelativeL2Loss(seq_len=500)
    assert crit.eps == pytest.approx(math.sqrt(500.0))
    y = torch.zeros(2, 39, 500)
    p = torch.ones_like(y, requires_grad=True)
    val = crit(p, y)
    assert val.item() == pytest.approx(1.0, rel=1e-6)
    torch.testing.assert_close(val, crit.per_sample(p, y).mean())
    val.backward()
    assert torch.isfinite(p.grad).all() and (p.grad > 0).all()

    exact = torch.zeros_like(y, requires_grad=True)
    zero_val = crit(exact, y)
    zero_val.backward()
    assert zero_val.item() == 0.0 and torch.isfinite(exact.grad).all() and exact.grad.abs().max().item() == 0.0

    # Weighted sample mean support (required by coreset / low_rank)
    w = torch.tensor([0.5, 1.5])
    weighted = crit(p.detach(), y, batch_weights=w)
    torch.testing.assert_close(weighted, (crit.per_sample(p.detach(), y) * w).mean())

    # YeastLitModule validation_step must select checkpoints using rel_l2_safe, NOT MSE
    model = YeastLitModule(model_name='fno', width=4, modes=2, n_blocks=1, loss_type='rel_l2_safe', seq_len=11)
    assert isinstance(model.criterion, SafeRelativeL2Loss)
    assert model.criterion.eps == pytest.approx(math.sqrt(11.0))
    model._trainer = SimpleNamespace(datamodule=SimpleNamespace(validation_metric='normalized_loss'), logger=None)
    logs = {}
    model.log = lambda key, value, **kwargs: logs.update({key: float(value)})
    model.forward_ic_time = lambda x, p: x[:, :, 0, :]
    model.denormalize_y = lambda y: y * 100
    pred = torch.full((3, 39, 11), 0.4)
    truth = torch.full_like(pred, 0.3)
    model.on_validation_epoch_start()
    model.validation_step((pred[:, :, None, :], torch.zeros(3, 141), truth, torch.full_like(pred, 200.0)), 0)
    model.on_validation_epoch_end()
    assert logs['val_loss_synth'] == pytest.approx(float(model.criterion(pred, truth)), rel=1e-6)
    assert logs['val_mse_norm'] == pytest.approx(float(torch.nn.functional.mse_loss(pred, truth)), rel=1e-6)
    assert logs['val_loss_synth'] != pytest.approx(logs['val_mse_norm'])

    # Checkpoint metadata
    ckpt = {}
    model.on_save_checkpoint(ckpt)
    assert ckpt['training_objective_definition']['name'] == 'safe_relative_l2_sample_channel'
    assert ckpt['training_objective_definition']['seq_len'] == 11

    # Layout profile cleanly isolates rel_l2_safe without misleading _eps0.01
    p_old = profile(BenchmarkConfig(loss='rel_l2'))
    p_new = profile(BenchmarkConfig(loss='rel_l2_safe'))
    assert 'rel_l2_eps0.01' in p_old
    assert 'rel_l2_safe_e' in p_new and '_eps' not in p_new and p_old != p_new


def test_channel_normalized_metrics_equivalence_and_zero_variance_protection(tmp_path):
    rng = np.random.default_rng(7)
    t = np.linspace(0, 4 * np.pi, 80)
    # 5 samples x 39 channels x 80 steps:
    # ch0..36: varying oscillators at wildly different physical magnitudes (0.01 .. 1000)
    # ch37: conserved constant non-zero channel (Var=0, RMS=2.5)
    # ch38: identically zero channel everywhere (Var=0, RMS=0)
    y = np.zeros((5, 39, 80), dtype=np.float64)
    scales_true = np.geomspace(0.01, 1000.0, 37)
    for v in range(37):
        phase = rng.uniform(0, 2 * np.pi, size=(5, 1))
        amp = rng.uniform(0.5, 1.5, size=(5, 1)) * scales_true[v]
        y[:, v, :] = amp * (1.2 + np.sin(t[None, :] + phase))
    y[:, 37, :] = 2.5
    y[:, 38, :] = 0.0

    p = y.copy()
    p[:, :37, :] += 0.1 * y[:, :37, :].std(axis=(0, 2), keepdims=True) * rng.normal(size=(5, 37, 80))
    p[:, 37, :] += 0.025  # 1% of conserved constant 2.5
    p[:, 38, :] += 0.01   # fallback scale 1.0

    # 1. Exact equivalence to explicit Z-score normalized space (p - mu)/s vs (y - mu)/s
    scales = channel_reference_scales(y)
    assert float(scales[37]) == pytest.approx(2.5)
    assert float(scales[38]) == pytest.approx(1.0)
    mu = y.mean(axis=(0, 2), keepdims=True)
    p_hat = (p - mu) / scales.numpy().reshape(1, 39, 1)
    y_hat = (y - mu) / scales.numpy().reshape(1, 39, 1)
    err_norm = normalized_channel_errors(p, y)
    np.testing.assert_allclose(err_norm.numpy(), p_hat - y_hat, rtol=1e-12, atol=1e-12)

    m = calculate_metrics(torch.tensor(p), torch.tensor(y))
    assert m['NMSE'] == pytest.approx(float(np.mean((p_hat - y_hat) ** 2)), rel=1e-12)
    assert m['NRMSE'] == pytest.approx(float(np.sqrt(np.mean((p_hat - y_hat) ** 2))), rel=1e-12)
    assert m['NMAE'] == pytest.approx(float(np.mean(np.abs(p_hat - y_hat))), rel=1e-12)
    assert m['NMaxE'] == pytest.approx(float(np.mean(np.max(np.abs(p_hat - y_hat), axis=-1))), rel=1e-12)

    # 2. Global R^2 skips the 2 zero-variance channels (ch37, ch38) cleanly
    r2_mean, undef_cnt = channel_r2_metrics(p, y)
    assert undef_cnt == 2
    expected_r2_v = [
        1.0 - np.mean((p[:, v, :] - y[:, v, :]) ** 2) / np.var(y[:, v, :])
        for v in range(37)
    ]
    assert r2_mean == pytest.approx(float(np.mean(expected_r2_v)), rel=1e-12)

    # All-constant fixture returns None for valid_channel_r2 without crashing or NaN
    zeros = torch.zeros(2, 16, 10)
    r2_zero, undef_zero = channel_r2_metrics(torch.ones_like(zeros), zeros)
    assert r2_zero is None and undef_zero == 16

    # 3. summarize() + core_9_vars + save_real_evaluation CSV/JSON consistency
    summary = summarize(p, y, 'budding')
    assert summary['valid_channel_r2'] == pytest.approx(r2_mean, rel=1e-12)
    assert summary['undefined_r2_channels'] == 2
    assert 'NMSE' in summary['core_9_vars'] and 'NMaxE' in summary['core_9_vars']
    assert summary['core_9_undefined_r2_channels'] == 0

    out_dir = tmp_path / 'norm_eval'
    reporting.save_real_evaluation(p, y, [f'm{i}' for i in range(5)], out_dir)
    rows = list(csv.DictReader((out_dir / 'per_mutant_metrics.csv').open()))
    assert np.mean([float(r['NMSE']) for r in rows]) == pytest.approx(summary['all_39_vars']['NMSE'], rel=1e-12)
    assert np.mean([float(r['NMAE']) for r in rows]) == pytest.approx(summary['all_39_vars']['NMAE'], rel=1e-12)
    assert np.mean([float(r['NMaxE']) for r in rows]) == pytest.approx(summary['all_39_vars']['NMaxE'], rel=1e-12)
    sample_nrmses = [float(r['NRMSE']) for r in rows]
    assert np.mean(sample_nrmses) == pytest.approx(summary['mean_sample_nrmse'], rel=1e-12)
    assert np.std(sample_nrmses, ddof=0) == pytest.approx(summary['std_sample_nrmse'], rel=1e-12)
    assert np.max(sample_nrmses) == pytest.approx(summary['max_sample_nrmse'], rel=1e-12)
    saved = json.loads((out_dir / 'global_metrics_denorm.json').read_text())['real_mutants']
    assert saved['core_metrics']['nmse'] == pytest.approx(summary['nmse'], rel=1e-12)
    assert saved['core_metrics']['valid_channel_r2'] == pytest.approx(r2_mean, rel=1e-12)
