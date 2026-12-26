"""Read-only CPU probes. Run from workspace root with the repo parent on PYTHONPATH."""

import ast, sys, types, math, json, copy, importlib
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from budding_yeast_v2.models.baselines import build_baseline
from budding_yeast_v2.models.baselines.fno import SpectralConv1d
from budding_yeast_v2.models.baselines.hp_fnox import CoupledMLPSpectralConv1d
from budding_yeast_v2.models.baselines import PAPER_V1

U = Path(__file__).resolve().parents[2] / "baselines/neural_model"


def model(name, width=None):
    w, l, m = PAPER_V1[name]
    return build_baseline(
        name,
        num_vars=39,
        param_dim=141,
        width=width or w,
        n_blocks=l,
        modes=m,
        baseline_profile="paper_v1",
    )


def inputs(b=2, T=500):
    y = torch.randn(b, 39, requires_grad=True)
    p = torch.randn(b, 141, requires_grad=True)
    t = torch.linspace(0, 1, T).repeat(b, 1).requires_grad_()
    x = torch.stack(
        [y[:, :, None].expand(-1, -1, T), t[:, None, :].expand(-1, 39, -1)], 2
    )
    return y, p, t, x


def report(label, a, b):
    errs = [(u - v).abs().max().item() for u, v in zip(a, b)]
    scale = max(v.abs().max().item() for v in b)
    print(label, "abs", max(errs), "rel_maxnorm", max(errs) / max(scale, 1e-30))

    for u, v in zip(a, b):
        # Compare tensor-wise max norms, including both components of complex gradients.
        if not (u - v).abs().max() <= 2e-5 + 2e-4 * v.abs().max():
            raise AssertionError(label)


def compare(name, a, b, inputs, pairs):
    assert a.shape == b.shape
    report(name + " out", [a], [b])
    r = torch.randn_like(a) / a.numel() ** 0.5
    p, q = zip(*pairs)
    ga = torch.autograd.grad(
        (a * r).sum(), [*inputs, *p], allow_unused=True, retain_graph=True
    )
    gb = torch.autograd.grad(
        (b * r).sum(), [*inputs, *q], allow_unused=True, retain_graph=True
    )
    assert [i is None for i in ga] == [i is None for i in gb]
    report(name + " input_grad", ga[: len(inputs)], gb[: len(inputs)])
    u, v = zip(
        *[(i, j) for i, j in zip(ga[len(inputs) :], gb[len(inputs) :]) if i is not None]
    )
    report(name + " param_grad " + str(len(u)) + "/" + str(len(p)), u, v)


def pkg(k, path):
    mod = types.ModuleType(k)
    mod.__path__ = [str(path.resolve())]
    sys.modules[k] = mod


def pick(source, classes, **kw):
    ns = dict(torch=torch, nn=nn, F=F, math=math, np=np, **kw)
    nodes = [n for n in ast.parse(source).body if getattr(n, "name", None) in classes]
    exec(compile(ast.Module(nodes, []), "author", "exec"), ns)
    return ns


def matched(a, b, key=lambda k: k, first=None):
    ds = b.state_dict()
    for k, v in a.state_dict().items():
        assert key(k) in ds, k
        ds[key(k)] = v.roll(1, 1) if k == first else v
    b.load_state_dict(ds, strict=True)
    pairs = []
    for k, v in a.named_parameters():
        w = dict(b.named_parameters())[key(k)]
        if k == first:
            v.register_hook(lambda g: g.roll(1, 1))
        pairs.append((v, w))
    return pairs


def verify_init(module, label):
    # Do this before matching weights. Matching alone hides initializer errors.
    linear = [m for m in module.modules() if isinstance(m, nn.Linear)]
    norm = [m for m in module.modules() if isinstance(m, (nn.BatchNorm1d, nn.LayerNorm))]
    for layer in linear:
        assert layer.bias is None or not layer.bias.detach().count_nonzero(), label
        assert abs(layer.weight.detach().std().item() - 0.02) < 0.002, label
    for layer in norm:
        assert (layer.weight == 1).all() and (layer.bias == 0).all(), label
    print(label, "Linear/Norm", len(linear), len(norm))
    return len(linear), len(norm)


def attention(name, width, packed=True):
    for k in list(sys.modules):
        if k == "model" or k.startswith("model."):
            del sys.modules[k]
    base, source = (
        ("transolver/PDE-Solving-StandardBenchmark", "Transolver")
        if name == "transolver"
        else ("SAOT", "SAOT")
    )
    pkg("model", U / base / "model")
    cls = importlib.import_module("model." + source + "_Irregular_Mesh").Model
    a = model(name).eval()
    b = cls(
        space_dim=1,
        fun_dim=180,
        out_dim=39,
        n_layers=4,
        n_head=4,
        n_hidden=width,
        slice_num=32,
        Time_Input=False,
        unified_pos=False,
        mlp_ratio=1,
    ).eval()

    if name == "saot":
        assert verify_init(a, "SAOT") == verify_init(b, "author SAOT") == (23, 17)

    def key(k):
        if name == "transolver":
            return k
        return (
            k.replace("preprocess.0", "preprocess.linear_pre.0")
            .replace("preprocess.2", "preprocess.linear_post")
            .replace(".attn.", ".Attn.")
            .replace(".mlp.0", ".mlp.linear_pre.0")
            .replace(".mlp.2", ".mlp.linear_post")
            .replace("out_norm", "blocks.3.ln_3")
            .replace("out_proj", "blocks.3.mlp2")
        )

    pairs = matched(
        a,
        b,
        key,
        first=(
            None
            if packed
            else (
                "preprocess.linear_pre.0.weight"
                if name == "transolver"
                else "preprocess.0.weight"
            )
        ),
    )
    assert len(pairs) == len(list(b.parameters()))
    y, p, t, x = inputs()
    fx = torch.cat([y, p], 1)[:, None].expand(-1, 500, -1)
    for train in [False, True] if name == "saot" else [False]:
        a.train(train)
        b.train(train)
        val = a(x, p)
        ref = (
            b(torch.cat([fx, t[..., None]], 2), None) if packed else b(t[..., None], fx)
        ).transpose(1, 2)
        compare(
            name + " packed=" + str(packed) + " train=" + str(train),
            val,
            ref,
            [y, p, t],
            pairs,
        )
        if name == "transolver":
            g = torch.autograd.grad(val[0, 0, 250], t)[0]
            g[0, 250] = 0
            print(
                "Transolver other query derivative max",
                g[0].abs().max().item(),
                "nonzero",
                g[0].count_nonzero().item(),
                "other sample",
                g[1].abs().max().item(),
            )


def coevol(width=96, depth=6):
    sys.path.insert(0, str(U / "CoEvol-NO"))
    from coevol_no.models import CoEvolNOVariant

    a = model("coevol_no")
    b = CoEvolNOVariant.create(
        "s_exact",
        in_channels=180,
        coord_dim=1,
        depth=depth,
        num_latents=32,
        dim_lat=width,
        dim_tok=width,
        num_heads=4,
        qkv_bias=False,
        final_norm=False,
        drop_path_rate=0.1,
    )
    branch = copy.deepcopy(a)
    del branch.out_proj
    assert verify_init(branch, "CoEvol") == (55, 18)
    assert verify_init(b, "author CoEvol") == (61, 18)  # six unused proj_lat
    for ours, ref in zip(a.blocks, b.blocks):
        for path in (ref.drop_path_tok1, ref.drop_path_tok2):
            assert math.isclose(ours.drop_path, getattr(path, "drop_prob", 0.), abs_tol=1e-7)
    b.out_proj = copy.deepcopy(a.out_proj)
    pairs = matched(a, b)
    y, p, t, x = inputs()
    pos = torch.cat(
        [torch.cat([y, p], 1)[:, None].expand(-1, 500, -1), t[..., None]], 2
    )
    for train in (False, True):
        a.train(train)
        b.train(train)
        torch.manual_seed(27)
        val, h = a(x, p, True)
        torch.manual_seed(27)
        z = b(pos=pos)
        report("s_exact features", [h], [z.transpose(1, 2)])
        compare("s_exact", val, b.out_proj(z).transpose(1, 2), [y, p, t], pairs)


    with torch.random.fork_rng(devices=[]):
        check_coevol_wrapper(a, b)


def check_coevol_wrapper(a, b):
    """Use the original scalar wrapper independently of the copied multivariate head."""
    from coevol_no.wrapper import OperatorNet

    del b.out_proj
    ref = OperatorNet(b, num_basis=96, resolution=96)
    ref.output_proj[0].load_state_dict(a.out_proj[0].state_dict())
    with torch.no_grad():
        for key, param in ref.output_proj[2].named_parameters():
            param.copy_(getattr(a.out_proj[2], key)[13:14])
        # Stress stochastic depth with non-negligible residuals on both sides.
        for block in list(a.blocks) + list(b.blocks):
            for layer in (block.ls_tok1, block.ls_tok2):
                next(layer.parameters()).fill_(0.35)
    y, p, t, x = inputs(8, 96)
    pos = torch.cat([torch.cat([y, p], 1)[:, None].expand(-1, 96, -1), t[..., None]], 2)
    for train in (False, True):
        a.train(train)
        ref.train(train)
        torch.manual_seed(422)
        actual = a(x, p)[:, 13]
        torch.manual_seed(422)
        expected = ref(None, pos)
        pairs = [(a.out_proj[0].weight, ref.output_proj[0].weight),
                 (a.blocks[-1].cross_attn.q_lat_proj.weight,
                  b.blocks[-1].cross_attn.q_lat_proj.weight)]
        compare(f"author OperatorNet train={train}", actual, expected, [y, p], pairs)


def lap(width=4):
    y, p, t, x = inputs()
    src = (
        (U / "Laplace-Neural-Operator/1D_Duffing_c0/main.py")
        .read_text()
        .replace(".cuda()", "")
    )
    ns = pick(src, ["PR", "LNO1d"], grid_x_train=t[0].detach())
    a = model("laplace_no")
    b = ns["LNO1d"](width, 16)
    b.fc0 = nn.Linear(181, width)
    b.fc2 = nn.Linear(128, 39)
    pairs = matched(a, b, lambda k: k.replace("convs.0", "conv0").replace("ws.0", "w0"))
    h = torch.cat([torch.cat([y, p], 1)[:, None].expand(-1, 500, -1), t[..., None]], 2)
    compare("laplace" + str(width), a(x, p), b(h).transpose(1, 2), [y, p], pairs)


def fno():
    pkg("neuralop", U / "neuraloperator/neuralop")
    from neuralop.layers.spectral_convolution import SpectralConv

    a = SpectralConv1d(8, 24)
    b = SpectralConv(8, 8, (46,), bias=False, fft_norm="backward")
    print("author FNO", [(k, t.shape, t.dtype) for k, t in b.named_parameters()])
    w = next(b.parameters())
    with torch.no_grad():
        w.copy_(a.weight if w.is_complex() else torch.view_as_real(a.weight))
    for n in (508, 509):
        x = torch.randn(2, 8, n, requires_grad=True)
        v = a(x)
        u = b(x)
        r = torch.randn_like(u)
        g = torch.autograd.grad((v * r).sum(), [x, a.weight])
        h = torch.autograd.grad((u * r).sum(), [x, w])
        report("FNO " + str(n), [v], [u])
        report("FNO dx", [g[0]], [h[0]])
        report(
            "FNO dw",
            [g[1]],
            [h[1] if h[1].is_complex() else torch.view_as_complex(h[1])],
        )


def hp():
    ns = pick(
        (U / "hpFNOx/models.py").read_text(),
        ["CoupledMLPSpectralConv1d", "CoupledMLPFNO1d_hyper_shift"],
    )
    b = ns["CoupledMLPSpectralConv1d"](4, 4, 3)
    a = CoupledMLPSpectralConv1d(2, 4, 3, 4, paper=True)
    f = torch.randn(1, 2, 4, 16, requires_grad=True)
    with torch.no_grad():
        a.weights.copy_(b.weights1)
        for u, v in ((a.encoder, b.net[0]), (a.decoder, b.net2[0])):
            u.weight.copy_(v.weight)
            u.bias.copy_(v.bias)
    r = torch.randn(1, 4, 32, dtype=f.dtype)
    for zero in [False, True]:
        if zero:
            with torch.no_grad():
                b.net2[0].bias.zero_()
                a.decoder.bias.zero_()
        v = a(f).transpose(1, 2).flatten(2)
        w = b(f.transpose(1, 2).flatten(2).double())
        report("hp decoder bias zero=" + str(zero), [v], [w])
        g = torch.autograd.grad((v * r).sum(), [f, a.decoder.bias])
        h = torch.autograd.grad((w * r).sum(), [f, b.net2[0].bias])
        report("hp input grad", [g[0]], [h[0]])
        report("hp bias grad", [g[1]], [h[1]])
    hp_stack(ns)
    a = model("hp_fnox")
    y, p, t, x = inputs(1)
    # Inspect the first Fourier branch *before* joint normalization can mix fields.
    branch = []
    hook = a.spectral[0].register_forward_hook(lambda mod, args, out: branch.append(out))
    try:
        val = a(x, p)
    finally:
        hook.remove()
    direct = torch.autograd.grad(branch[0][0, 0, 0, 250], y, retain_graph=True)[0]
    assert torch.isfinite(direct).all() and direct[0, 1:].count_nonzero() == 38
    print("hp spectral-only off-diagonal initial responses", direct[0, 1:].count_nonzero().item())
    g = torch.autograd.grad(val[0, 0, 250], y)[0]
    print(
        "hp offdiag initial response",
        g[0, 1:].count_nonzero().item(),
        g[0, 1:].abs().max().item(),
        "self",
        g[0, 0].abs().item(),
    )

    assert g[0, 1:].count_nonzero() == 38
    assert a.hypernet.in_features == 143 and a.basis_dim == 128


def hp_stack(ns):
    """Check shared shifts, grouped local maps, P1 and Q2c together at V=2."""
    from budding_yeast_v2.models.baselines.hp_fnox import hpFNOx

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(77)
        a = hpFNOx(
            num_vars=2,
            param_dim=3,
            width=128,
            modes=3,
            var_width=4,
            spectral_dim=4,
            padding=0,
            paper=True,
        )
        b = ns["CoupledMLPFNO1d_hyper_shift"](
            3, 4, in_dim=5, shared_coeff=False, shared_basis=False, layer_norm=True
        ).double()
        pairs = []

        def load(target, source):
            target.load_state_dict(source.state_dict())
            pairs.extend(zip(target.parameters(), source.parameters()))

        def grouped(conv, left, right):
            weight = torch.cat([left.weight, right.weight])
            conv.weight.copy_(weight.reshape_as(conv.weight))
            conv.bias.copy_(torch.cat([left.bias, right.bias]))

        with torch.no_grad():
            load(a.lift, b.fc0)
            load(a.hypernet, b.hypernet)
            for i, layer in enumerate(a.spectral):
                source = getattr(b, f"conv{i}")
                layer.weights.copy_(source.weights1)
                pairs.append((layer.weights, source.weights1))
                load(layer.encoder, source.net[0])
                load(layer.decoder, source.net2[0])
                grouped(a.local[i], getattr(b, f"w{i}1"), getattr(b, f"w{i}2"))
            grouped(a.q_basis, b.fc11, b.fc12)
            grouped(a.q_coeff, b.fc21, b.fc22)
            # Official affine is per grid location. Compare on the tied subspace.
            b.ln.weight.copy_(a.q_norm.weight)
            b.ln.bias.copy_(a.q_norm.bias)

        y = torch.randn(2, 2, requires_grad=True)
        p = torch.randn(2, 3, requires_grad=True)
        t = torch.linspace(0, 1, 128).expand(2, 2, -1)
        x = torch.stack([y[..., None].expand_as(t), t], 2)
        packed = torch.cat(
            [
                x.transpose(2, 3)[..., :1],
                p[:, None, None].expand(-1, 2, 128, -1),
                t[..., None],
            ],
            -1,
        ).flatten(1, 2)
        compare(
            "hpFNOx two-field stack",
            a(x, p),
            b(packed.double()).reshape(2, 2, 128),
            [y, p],
            pairs,
        )


def fed():
    f = (
        U
        / "Fourier-Embedded-DeepONets/Burgers/Burgers_number_of_training_samples.ipynb"
    )
    ns = pick(
        "".join(json.loads(f.read_text())["cells"][0]["source"]),
        ["FourierEmbedding", "TrunkFourier", "DeepONet", "Branch"],
    )

    from budding_yeast_v2.models.baselines.fedonet import FEDONet

    # Execute the unmodified scalar notebook architecture on a 5x5 grid.
    # Null second coordinate reduces it to 25 one-dimensional queries.
    scalar = FEDONet(num_vars=1, param_dim=99, width=50, n_blocks=5)
    author = ns["DeepONet"](ns["TrunkFourier"](hidden=50, out_features=50), 50)
    nn.Sequential(*list(author.branch.net.children())[1:]).load_state_dict(
        scalar.branch.state_dict()
    )
    author.trunk.net.load_state_dict(scalar.trunk.state_dict())
    author.trunk.embed.B[:1].copy_(scalar.B)
    ic = torch.randn(2, 100, requires_grad=True)
    time = torch.linspace(0, 1, 25, requires_grad=True)
    coords = torch.stack((time, torch.zeros_like(time)), 1).view(5, 5, 2)
    grid = torch.stack((ic[:, :1].expand(-1, 25), time.expand(2, -1)), 1)[:, None]
    reference = author(ic, coords).reshape(2, 1, 25)
    compare(
        "FEDONet scalar",
        scalar(grid, ic[:, 1:]),
        reference,
        [ic, time],
        list(zip(scalar.parameters(), author.parameters())),
    )

    a = model("fedonet")
    # Reuse the author's embedding, adapt 2D queries to 1D, and evaluate
    # the author's scalar branch/trunk product separately for each output.
    y, p, t, x = inputs(2, 31)
    emb = ns["FourierEmbedding"](1, 64, 10.0)
    emb.B.copy_(a.B)
    ref_trunk = copy.deepcopy(a.trunk)
    ref_branch = copy.deepcopy(a.branch)
    z = ref_trunk(emb(t[..., None]))
    c = ref_branch(torch.cat((y, p), 1)).reshape(2, 39, 96)
    ref = torch.stack([c[i] @ z[i].T for i in range(2)])
    pairs = list(zip(a.branch.parameters(), ref_branch.parameters())) + list(
        zip(a.trunk.parameters(), ref_trunk.parameters())
    )
    compare("FEDONet", a(x, p), ref, [p, y, t], pairs)


def deep():
    pkg("author_nn", U / "deeponet/seq2seq/learner/nn")
    from author_nn.deeponet import DeepONet

    a = model("deeponet").double()
    b = DeepONet(180, 1, branch_depth=5, trunk_depth=6, width=96).double()
    y, p, t, x = [u.double() for u in inputs(2, 31)]
    h = torch.cat([torch.cat([p, y], 1)[:, None].expand(-1, 31, -1), t[..., None]], 2)
    # use one output row block and match hidden activation to the project
    for i in range(1, 5):
        b.modus["Branch"].modus["LinM" + str(i)].load_state_dict(
            a.branch_net[2 * i - 2].state_dict()
        )
        b.modus["Branch"].modus["NonM" + str(i)] = nn.GELU()
    with torch.no_grad():
        for k, v in a.branch_net[8].state_dict().items():
            getattr(b.modus["Branch"].modus["LinMout"], k).copy_(v[:96])
    for i in range(1, 6):
        b.modus["TrLinM" + str(i)].load_state_dict(a.trunk_net[2 * i - 2].state_dict())
        b.modus["TrActM" + str(i)] = nn.GELU()
    v = a(x, p)[:, 0]
    report("DeepONet trunk final GELU vs project", [v], [b(h).squeeze(-1)])


def fnoblocks(width):
    pkg("neuralop", U / "neuraloperator/neuralop")
    from neuralop.layers.fno_block import FNOBlocks
    from neuralop.layers.spectral_convolution import SpectralConv
    from functools import partial

    a = model("fno", width)
    b = FNOBlocks(
        width,
        width,
        (46,),
        n_layers=4,
        use_channel_mlp=False,
        conv_module=partial(SpectralConv, fft_norm="backward"),
    )
    with torch.no_grad():
        for i in range(4):
            b.fno_skips[i].conv.weight.copy_(a.local[i].weight)
            b.convs[i].bias.copy_(a.local[i].bias[:, None])
            b.convs[i].weight.tensor.copy_(a.spectral[i].weight)
        y, p, t, x = inputs()
        f = F.pad(
            a.lift(
                torch.cat(
                    [
                        y[:, :, None].expand(-1, -1, 500),
                        p[:, :, None].expand(-1, -1, 500),
                        t[:, None],
                    ],
                    1,
                )
            ),
            (0, 8),
        )
        single = f
        for i in range(4):
            single = b.convs[i](single) + b.fno_skips[i](single)
            if i < 3:
                single = F.gelu(single)
        report(f"FNO-{width} kernels with one GELU", [a(x, p)], [a.project(single[..., :-8])])


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(123)
    deep()
    fed()
    hp()
    lap(32)
    attention("transolver", 128)
    attention("saot", 96)
    coevol()
    fno()
    fnoblocks(48)
    fnoblocks(192)
