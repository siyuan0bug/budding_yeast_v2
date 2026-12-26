"""One-shot comparison contract and actual evaluation checkpoint loader."""

import pytest
import torch

from budding_yeast_v2.models.baselines import PAPER_V1, PAPER_CONFIGS, PAPER_PROTOCOL, paper_precision
from budding_yeast_v2.models.yeast_lit_module import YeastLitModule
from budding_yeast_v2.utils.evaluation.checkpoints import load_model_from_checkpoint


@pytest.mark.parametrize("label", PAPER_CONFIGS)
def test_paper_contract(label, tmp_path):
    name = "fno" if label == "fno_48" else label
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        model = YeastLitModule(
            model_name=name, width=PAPER_CONFIGS[label][0], baseline_profile="paper_v1", loss_type="rel_l2_safe"
        ).eval()
        hp = model.hparams
        assert (hp.width, hp.n_blocks, hp.modes) == PAPER_CONFIGS[label]
        y = torch.randn(1, 39)
        p = torch.randn(1, 141)
        times = torch.linspace(0, 1, 500).expand(1, 39, -1)
        x = torch.stack([y[..., None].expand_as(times), times], 2)
        with torch.no_grad():
            out = model.forward_ic_time(x, p)
            assert out.shape == (1, 39, 500)
            x[:, :, 0, 1:] = torch.nan
            assert torch.equal(out, model.forward_ic_time(x, p))
            if name == "mlp":
                point = torch.cat([y, p, times[:, :1, 277]], 1)
                torch.testing.assert_close(out[..., 277], model.model.net(point))
            if name == "laplace_no":
                assert len(model.model.convs) == 1
                with pytest.raises(ValueError, match="shared batch"):
                    model.forward_ic_time(torch.cat([x, x * 2]), p.repeat(2, 1))
            if name == "fedonet":
                assert "B" in dict(model.model.named_buffers())
                torch.testing.assert_close(
                    out[..., ::10], model.forward_ic_time(x[..., ::10], p)
                )
            path = tmp_path / "model.ckpt"
            torch.save(
                dict(hyper_parameters=dict(hp), state_dict=model.state_dict()), path
            )
            with pytest.warns(UserWarning, match="Legacy checkpoint"):
                reloaded, _ = load_model_from_checkpoint(path)
            assert torch.equal(out, reloaded.forward_ic_time(x, p))
        print(name, sum(q.numel() * (1 + q.is_complex()) for q in model.parameters()))
        model.train()
        for bf16 in [False, True]:
            model.zero_grad(set_to_none=True)
            with torch.autocast("cpu", enabled=bf16, dtype=torch.bfloat16):
                pred = model.forward_ic_time(x, p)
                loss = model.criterion(pred, torch.randn_like(out))
            loss.backward()
            assert torch.isfinite(loss)
            grads = [q.grad for q in model.parameters() if q.grad is not None]
            assert grads and all(torch.isfinite(g).all() for g in grads)


def test_legacy_profile_absent(tmp_path):
    model = YeastLitModule(model_name="deeponet", loss_type="rel_l2_safe")
    hp = dict(model.hparams)
    hp.pop("baseline_profile")
    path = tmp_path / "old.ckpt"
    torch.save(dict(hyper_parameters=hp, state_dict=model.state_dict()), path)
    with pytest.warns(UserWarning, match="Legacy checkpoint"):
        old, _ = load_model_from_checkpoint(path)
    assert isinstance(old.model.trunk_net[-1], torch.nn.Linear)


@pytest.mark.parametrize("seed", [42, 123, 1024])
def test_laplace_outer_autocast_matches_fp32(seed):
    from budding_yeast_v2.scripts.analysis.check_paper_precision import probe

    with torch.random.fork_rng(devices=[]):
        result = probe("laplace_no", seed)
    assert result["relative_output_error"] == 0
    assert result["gradient_cosine"] == pytest.approx(1, abs=1e-10)
    assert result["gradient_tensors"] == 10


@pytest.mark.parametrize("profile", ["paper_v1", "legacy"])
def test_warmup_and_actual_step_counter(profile):
    from types import SimpleNamespace
    from budding_yeast_v2.utils.training.runner import PaperUpdateCounter

    module = YeastLitModule(model_name="mlp", baseline_profile=profile,
                            loss_type="rel_l2_safe", max_epochs=100, warmup_epochs=10)
    config = module.configure_optimizers()
    optimizer = config["optimizer"]
    schedule = config["lr_scheduler"]["scheduler"]
    counter = PaperUpdateCounter()
    rates = []
    for _ in range(100):
        rates.append(optimizer.param_groups[0]["lr"])
        counter.on_before_optimizer_step(None, module, optimizer)
        optimizer.step()
        schedule.step()
    assert rates[0] == pytest.approx(module.lr / 10 if profile == "paper_v1" else 0)
    assert rates[10] == pytest.approx(module.lr)
    assert counter.summary(SimpleNamespace(global_step=100)) == dict(
        global_step=100, optimizer_steps=100, positive_lr_steps=100 if profile == "paper_v1" else 99
    )


def test_batch_protocol_preview_and_conflicts(tmp_path, monkeypatch):
    from budding_yeast_v2.scripts.launch import paper_baselines as batch
    from budding_yeast_v2.train import apply_baseline_profile
    from test_baseline_cli_chain import train_parser

    jobs = list(batch.plan(tmp_path / "demo.npz", tmp_path, 128, [42, 123, 1024]))
    assert len(jobs) == len({j["output"] for j in jobs}) == 30
    parser = train_parser()
    for job in jobs:
        argv = job["train"][2:]
        args = parser.parse_args(argv)
        apply_baseline_profile(parser, args, argv)
        assert args.precision == paper_precision(args.model)
        assert args.no_wandb and args.baseline_profile == "paper_v1"
        assert (args.width, args.n_blocks, args.modes) == PAPER_CONFIGS[job["label"]]
        assert (args.max_epochs, args.warmup_epochs, args.batch_size) == (200, 10, 128)
        assert (args.lr_schedule, args.stable_epochs, args.lr, args.min_lr) == ("wsd", 100, 5e-4, 1e-5)
        assert args.paper_train_rows == 30000
    for option in ("--width=1", "--loss_type=rel_l2", "--rollout_type=autoregressive"):
        bad = [*argv, option]
        with pytest.raises(SystemExit):
            apply_baseline_profile(parser, parser.parse_args(bad), bad)
    assert not list(tmp_path.iterdir())
    from pathlib import Path
    last = Path(jobs[-1]["output"])
    last.mkdir(parents=True)
    ckpt = last / "existing.ckpt"
    ckpt.write_bytes(b"old")
    monkeypatch.setattr(batch.subprocess, "run", lambda *a, **k: pytest.fail("no launch"))
    with pytest.raises(FileExistsError):
        batch.run_jobs(jobs, 2)
    assert ckpt.read_bytes() == b"old"


def test_batch_oom_no_retry(tmp_path, monkeypatch):
    from budding_yeast_v2.scripts.launch import paper_baselines as batch

    calls = []
    def oom(command, **kwargs):
        calls.append(command)
        raise batch.subprocess.CalledProcessError(137, command)

    monkeypatch.setattr(batch.subprocess, "run", oom)
    jobs = list(batch.plan(tmp_path / "demo.npz", tmp_path, 128, [42]))
    with pytest.raises(batch.subprocess.CalledProcessError):
        batch.run_jobs(jobs, 2)
    assert calls == [jobs[0]["train"]]


def test_batch_checks_budget_and_waits_to_evaluate(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    from budding_yeast_v2.scripts.launch import paper_baselines as batch

    jobs = list(batch.plan(tmp_path / "demo.npz", tmp_path, 128, [42]))
    calls = []
    def simulate(command, **kwargs):
        calls.append(command[1])
        assert kwargs["env"]["WANDB_MODE"] == "offline"
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "2"
        if command[1] == "eval.py":
            assert Path(command[command.index("--ckpt") + 1]).is_file()
            return
        job = jobs[len(calls)-1]
        out = Path(job["output"])
        ckpt = out / "checkpoints" / "best.ckpt"
        ckpt.parent.mkdir()
        ckpt.touch()
        config = dict(model=job["model"], width=job["width"], seed=job["seed"], baseline_profile="paper_v1", data_identity="same")
        (out / "config.json").write_text(json.dumps(dict(args=config)))
        summary = dict(precision=paper_precision(job["model"]), protocol=PAPER_PROTOCOL,
                       global_step=47000, expected_steps=47000, positive_lr_steps=47000,
                       optimizer_steps=47000, best_checkpoint=str(ckpt))
        (out / "updates.json").write_text(json.dumps(summary))

    monkeypatch.setattr(batch.subprocess, "run", simulate)
    batch.run_jobs(jobs, 2)
    assert calls == ["train.py"] * 10 + ["eval.py"] * 10
    file = Path(jobs[0]["output"]) / "updates.json"
    summary = json.loads(file.read_text())
    summary["positive_lr_steps"] -= 1
    file.write_text(json.dumps(summary))
    with pytest.raises(RuntimeError, match="Incomplete"):
        batch.verified_checkpoint(jobs[0])


def test_paper_lhs51_draws():
    from types import SimpleNamespace
    from budding_yeast_v2.train import configure_paper_data
    from budding_yeast_v2.data.yeast_datamodule import YeastDataModule

    def loader():
        dm = SimpleNamespace(train_dataset_synth=range(30000), batch_size_synth=128,
                             num_workers=0, val_dataset_synth=[])
        configure_paper_data(dm, 42)
        return YeastDataModule.train_dataloader(dm)

    a, b = loader(), loader()
    assert len(a) == 235 and len(a) * 200 == 47000
    previous = None
    for _ in range(2):
        ids = torch.cat(list(a))
        assert torch.equal(ids, torch.cat(list(b)))
        assert ids.numel() == 30080 and ids[:30000].unique().numel() == 30000
        assert ids[30000:].unique().numel() == 80
        assert previous is None or not torch.equal(previous, ids)
        previous = ids


def test_paper_lhs51_schedule():
    model = YeastLitModule(model_name='mlp', baseline_profile='paper_v1', loss_type='rel_l2_safe',
                           lr=5e-4, min_lr=1e-5, warmup_epochs=10, max_epochs=200,
                           lr_schedule='wsd', stable_epochs=100)
    cfg = model.configure_optimizers()
    assert isinstance(cfg['optimizer'], torch.optim.AdamW)
    factor = cfg['lr_scheduler']['scheduler'].lr_lambdas[0]
    assert [5e-4 * factor(i) for i in (0, 9, 99, 100, 149, 199)] == pytest.approx(
        [5e-5, 5e-4, 5e-4, 5e-4, 0.0002626956359741414, 1.012089271039576e-5])
