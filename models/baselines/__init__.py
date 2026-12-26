"""Selected standard baselines; only initial-state/parameter/time I/O is adapted."""
from .mlp import MLP
from .resnet import ResNet
from .unet import UNet
from .kan import KAN
from .transformer import Transformer
from .mamba import Mamba
from .deeponet import DeepONet
from .fedonet import FEDONet
from .fno import FNO
from .wno import WNO
from .mwt import MWT
from .gnot import GNOT
from .transolver import Transolver
from .latent_no import LatentNO
from .laplace_no import LaplaceNO
from .hp_fnox import FNOx, hpFNOx, hpFNOc
from .saot import SAOT
from .coevol_no import CoEvolNO
from .kano import KANO
from .neural_ode import NeuralODEModel
from .sc_fno import SCFNO
from .bregman_fno import BregmanFNO
from .lamo import LaMO
from .konode import KoNODE

BASELINE_REGISTRY = {
    'mlp':MLP, 'resnet':ResNet, 'unet':UNet, 'deeponet':DeepONet, 'fedonet':FEDONet,
    'kan':KAN, 'transformer':Transformer, 'mamba':Mamba,
    'fno':FNO, 'wno':WNO, 'mwt':MWT,
    'gnot':GNOT, 'transolver':Transolver, 'latent_no':LatentNO,
    'laplace_no':LaplaceNO, 'fnox':FNOx, 'hp_fnox':hpFNOx, 'hp_fnoc':hpFNOc,
    'saot':SAOT, 'coevol_no':CoEvolNO, 'kano':KANO,
    'neural_ode':NeuralODEModel, 'sc_fno':SCFNO,
    'bregman_fno':BregmanFNO, 'lamo':LaMO, 'konode':KoNODE,
}


# Fixed (width, depth, modes) for the one-shot comparison. Modes ignored off-spectrum.
PAPER_V1 = {
    'mlp': (352, 4, 24), 'deeponet': (96, 4, 24), 'fedonet': (96, 4, 24),
    'fno': (192, 4, 24), 'laplace_no': (32, 1, 16), 'transolver': (128, 4, 24),
    'hp_fnox': (128, 4, 24), 'saot': (96, 4, 24), 'coevol_no': (96, 6, 24),
}


PAPER_PROTOCOL = "paper_v1_lhs51_wsd_amp"
PAPER_CONFIGS = {**PAPER_V1, "fno_48": (48, 4, 24)}


def paper_precision(name):
    return "32-true" if name == "laplace_no" else "bf16-mixed"


def paper_dimensions(name, width=None):
    # Keep the earlier 48-wide paper checkpoints loadable.
    if name == "fno" and width == 48:
        return PAPER_CONFIGS["fno_48"]
    if name not in PAPER_V1:
        raise ValueError(f'{name} is outside the paper_v1 comparison')
    return PAPER_V1[name]


def build_baseline(name, *, num_vars, param_dim, width, n_blocks, modes,
                   wavelet='haar', seq_len=500, level=3,
                   ode_method='dopri5', ode_rtol=1e-3, ode_atol=1e-4,
                   baseline_profile='legacy'):
    if baseline_profile not in ('legacy', 'paper_v1'):
        raise ValueError(f'Unknown baseline profile {baseline_profile}')
    if baseline_profile == 'paper_v1':
        width, n_blocks, modes = paper_dimensions(name, width)
    cls = BASELINE_REGISTRY[name]
    args = dict(num_vars=num_vars,param_dim=param_dim)
    if name == 'deeponet':
        args.update(hidden_dim=width,p_basis=width,n_blocks=n_blocks)
    elif name == 'neural_ode':
        args.update(hidden_dim=width,n_blocks=n_blocks,method=ode_method,rtol=ode_rtol,atol=ode_atol)
    else:
        args.update(width=width,n_blocks=n_blocks)
        if name in ('fno','sc_fno','bregman_fno','mwt','laplace_no','fnox','hp_fnox','hp_fnoc','kano'):
            args['modes'] = modes
        if name == 'wno':
            args.update(wavelet=wavelet,seq_len=seq_len,level=level)
        if name == 'konode':
            args.update(method=ode_method,rtol=ode_rtol,atol=ode_atol)
    if baseline_profile == 'paper_v1':
        if name in ('deeponet', 'hp_fnox', 'coevol_no', 'laplace_no'):
            args['paper'] = True
        if name == 'hp_fnox':
            args.update(var_width=12, spectral_dim=32, padding=0)
    model = cls(**args)
    if baseline_profile == 'paper_v1' and name in ('saot', 'coevol_no'):
        from torch import nn
        for key, layer in model.named_modules():
            # The NS projection wrapper is attached after branch initialization.
            if name == 'coevol_no' and key.startswith('out_proj.'):
                continue
            if isinstance(layer, nn.Linear):
                nn.init.trunc_normal_(layer.weight, std=0.02)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
    return model


__all__ = ['MLP','ResNet','UNet','KAN','Transformer','Mamba','DeepONet','FEDONet','FNO','WNO','MWT','GNOT','Transolver',
           'LatentNO','LaplaceNO','FNOx','hpFNOx','hpFNOc','SAOT','CoEvolNO','KANO',
           'NeuralODEModel','SCFNO','BregmanFNO','LaMO','KoNODE',
           'BASELINE_REGISTRY','build_baseline']
