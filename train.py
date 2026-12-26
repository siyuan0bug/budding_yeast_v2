import os
import sys

# Ensure repository root is in sys.path and PYTHONPATH regardless of where train.py is launched from
_current_dir = os.path.dirname(os.path.abspath(__file__))
_repo_root = os.path.dirname(_current_dir)
for _p in [_repo_root, _current_dir]:
    if _p not in sys.path:
        sys.path.insert(0, _p)
if 'PYTHONPATH' in os.environ:
    if _repo_root not in os.environ['PYTHONPATH'].split(os.pathsep):
        os.environ['PYTHONPATH'] = f"{_repo_root}{os.pathsep}{os.environ['PYTHONPATH']}"
else:
    os.environ['PYTHONPATH'] = _repo_root

from budding_yeast_v2.utils.training.runner import (make_trainer, EpochSummaryCallback,
    configure_paper_precision, PaperUpdateCounter)
import time
import argparse
from budding_yeast_v2.utils.sampling.registry import CLI_STRATEGIES, STRATEGY_NAMES, strategy_spec, validate_system
import math
import json
import torch
import numpy as np
import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor, Callback, EarlyStopping
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import wandb

from budding_yeast_v2.models.yeast_lit_module import (
    YeastLitModule, SINGLE_VARIABLE_GRAPH_MODELS, RELATION_GRAPH_MODELS,
    MODULE_DIRECTION_REPAIRED_MODELS,
    BASELINE_REGISTRY, MODEL_REGISTRY,
)
from budding_yeast_v2.data.yeast_datamodule import YeastDataModule
from budding_yeast_v2.data.preprocessing_contract import TRAIN_FIT_SCOPE
from budding_yeast_v2.utils.evaluation.metrics import calculate_metrics
from budding_yeast_v2.utils.experiments.curves import TrainingCurveCallback, extract_and_plot_from_log
from budding_yeast_v2.utils.experiments.logging import (
    install_timestamped_streams, install_stack_diagnostics, log_event, log_stage,
)

from budding_yeast_v2.data.systems.budding.states import VARIABLE_NAMES

class SimToRealVisualizerCallback(Callback):
    def __init__(self, plot_every_n_epochs=10, seed=42):
        super().__init__()
        self.plot_every_n_epochs = plot_every_n_epochs
        self.seed = seed

    def on_validation_epoch_end(self, trainer, pl_module):
        if (self.plot_every_n_epochs <= 0 or trainer.sanity_checking
                or not trainer.is_global_zero or not isinstance(trainer.logger, WandbLogger)):
            return
        if (trainer.current_epoch + 1) % self.plot_every_n_epochs != 0:
            return

        dm = trainer.datamodule
        if dm is None or dm.fixed_samples_for_plot is None:
            return

        device = pl_module.device
        was_training = pl_module.training
        pl_module.eval()

        log_dict = {'epoch': trainer.current_epoch + 1}

        try:
            with torch.no_grad():
                for key, (x, p, y, name, pat_label) in dm.fixed_samples_for_plot.items():
                    x, p, y = x.to(device), p.to(device), y.to(device)
                    pred = pl_module.forward_ic_time(x, p)

                    pred_denorm = dm.denormalize_y(pred, device)
                    target_denorm = dm.denormalize_y(y, device)

                    metrics = calculate_metrics(pred_denorm.cpu(), target_denorm.cpu())
                    m_str = f"MAE: {metrics['MAE']:.4f} | MSE: {metrics['MSE']:.4e} | Rel L2: {metrics['Relative L2']:.4f} | Corr: {metrics['Correlation']:.4f}"

                    num_vars=pred_denorm.shape[1]
                    cols=8 if num_vars>16 else 4
                    rows=math.ceil(num_vars/cols)
                    fig, axes = plt.subplots(rows, cols, figsize=(cols*3.5, rows*3.2))
                    axes = axes.flatten()

                    for var_idx in range(num_vars):
                        ax = axes[var_idx]
                        pred_np = pred_denorm[0, var_idx, :].cpu().numpy()
                        target_np = target_denorm[0, var_idx, :].cpu().numpy()

                        T_len = len(pred_np)
                        t_max = getattr(dm, 't_max', 210)
                        t = np.linspace(0, t_max, T_len)

                        ax.plot(t, target_np, 'b-', label='Ground Truth', linewidth=2)
                        ax.plot(t, pred_np, 'r--', label='Prediction', linewidth=2)

                        names=getattr(dm,'variable_names',VARIABLE_NAMES)
                        var_name = names[var_idx] if var_idx < len(names) else f"Var {var_idx}"
                        ax.set_title(f'{var_idx}: {var_name}', fontweight='bold', fontsize=10)
                        ax.set_xlabel('Time (min)')
                        if var_idx == 0: ax.legend(fontsize=8)
                        ax.grid(True, alpha=0.3)

                    for i in range(num_vars, len(axes)):
                        axes[i].set_visible(False)

                    label_info = getattr(dm, 'fixed_sample_label_metadata', {}).get(key, {})
                    biology = label_info.get('biological_label', 'Unknown: Not recorded')
                    group = label_info.get('pattern_group')
                    label_text = f"{dm.system_id} | BIO: {biology} | Pattern: {pat_label}"
                    if group is not None:
                        label_text += f" | Group: {group}"
                    title_str = f"[{label_text}] {name} (Seed: {self.seed} | Epoch {trainer.current_epoch + 1})\n{m_str}"
                    plt.suptitle(title_str, fontsize=22, fontweight='bold')
                    plt.tight_layout(rect=[0, 0, 1, 0.96])

                    # key 格式: "synth_train/Pattern_A_0", "synth_val/Pattern_B_1", "real_mutants/Pattern_C_5"
                    # group = key 的第一段, 样本名 = key 的第二段
                    parts = key.split('/', 1)
                    group_name = parts[0]  # synth_train, synth_val, synth_test, real_mutants
                    sample_name = parts[1] if len(parts) > 1 else key
                    if isinstance(trainer.logger, WandbLogger):
                        log_dict[f'{group_name}/{sample_name}'] = wandb.Image(fig)

                    plt.close(fig)

            if isinstance(trainer.logger, WandbLogger) and log_dict:
                trainer.logger.experiment.log(log_dict)
        finally:
            pl_module.train(was_training)






def apply_baseline_profile(parser, args, argv):
    """Resolve fixed comparison settings before building paths and saving metadata."""
    args.precision = 'bf16-mixed'
    if args.baseline_profile == 'paper_v1':
        from budding_yeast_v2.models.baselines import PAPER_PROTOCOL, paper_precision, paper_dimensions
        args.precision = '32-true' if args.device == 'cpu' else paper_precision(args.model)
        supplied = {arg.split('=')[0] for arg in argv}
        for key, default in dict(batch_size=128, max_epochs=200, lr=5e-4, min_lr=1e-5).items():
            if '--' + key not in supplied:
                setattr(args, key, default)
        args.lr_schedule = 'wsd'
        args.stable_epochs = 100
        args.no_wandb = True
        if not any(arg.split('=')[0] == '--val_batch_size' for arg in argv):
            args.val_batch_size = args.batch_size
        args.training_protocol = PAPER_PROTOCOL
        if args.max_epochs < 1 or not 0 <= args.warmup_epochs <= args.max_epochs:
            parser.error('paper_v1 requires 0 <= warmup_epochs <= max_epochs and max_epochs > 0')
        from budding_yeast_v2.models.baselines import PAPER_V1
        if args.model not in PAPER_V1 or args.al_strategy != 'none' or args.rollout_type != 'one_time':
            parser.error('paper_v1 requires a selected baseline, --al_strategy none and --rollout_type one_time')
        fixed = dict(zip(('width', 'n_blocks', 'modes'), paper_dimensions(args.model, args.width if '--width' in supplied else None)))
        fixed['loss_type'] = 'rel_l2_safe'
        for key, value in fixed.items():
            if any(arg.split('=')[0] == '--' + key for arg in argv) and getattr(args, key) != value:
                parser.error(f'paper_v1 fixes --{key}={value}')
            setattr(args, key, value)
        args.hparam_tag = '_'.join(filter(None, (args.hparam_tag, 'paper_v1')))


def configure_paper_data(datamodule, seed):
    """Isolate loader RNG from initialization and withhold test metrics during fit."""
    datamodule.loader_generator = torch.Generator().manual_seed(seed)
    # RandomSampler draws complete shuffled permutations then a random prefix.
    n = len(datamodule.train_dataset_synth)
    batch = datamodule.batch_size_synth
    datamodule.train_sampler = torch.utils.data.RandomSampler(
        datamodule.train_dataset_synth, num_samples=((n + batch - 1) // batch) * batch,
        generator=datamodule.loader_generator)
    datamodule._external_validation = [datamodule.val_dataset_synth]


def main():
    parser = argparse.ArgumentParser(description='Train Yeast Model')
    # 基础参数
    parser.add_argument('--model', type=str, default='fno', choices=tuple(MODEL_REGISTRY))
    parser.add_argument('--wavelet_level', type=int, default=3)
    parser.add_argument('--sensitivity_path', type=str, default=None)
    parser.add_argument('--sensitivity_weight', type=float, default=1.0)
    parser.add_argument('--wavelet', type=str, default='haar')
    parser.add_argument('--loss_type', type=str, default='rel_l2')
    parser.add_argument('--dataset_name', type=str, required=True)
    parser.add_argument('--system',choices=('auto','budding','fission'),default='auto')
    parser.add_argument('--adj_matrix_path', type=str, default=None)
    parser.add_argument('--graph_view', choices=['continuous', 'hybrid'], default='hybrid')
    parser.add_argument('--graph_load_policy', choices=['current', 'checkpoint'], default='current')
    parser.add_argument('--data_dir', type=str, default='/home/users/zsy/mydata/budding_yeast')
    parser.add_argument('--save_dir', type=str, default=os.path.join(os.environ.get('EXP_ROOT', '/home/users/zsy/mydata/budding_yeast/experiments'), 'flat_runs'))
    
    # 超参数
    parser.add_argument('--modes', type=int, default=24)
    parser.add_argument('--width', type=int, default=64)
    parser.add_argument('--n_blocks', type=int, default=4)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--max_epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--min_lr', type=float, default=1e-6,
                        help='Cosine learning-rate floor; Budding AL launcher uses 1e-5')
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--warmup_epochs', type=int, default=10, help='Cosine+Warmup 的线性预热 epoch 数')
    parser.add_argument('--seed', type=int, default=42)
    
    # Ode 参数
    parser.add_argument('--d_lambda', type=int, default=32)
    parser.add_argument('--ode_method', type=str, default='dopri5')
    parser.add_argument('--ode_rtol', type=float, default=1e-3)
    parser.add_argument('--ode_atol', type=float, default=1e-4)

    # PINN 残差损失参数 (loss_type='pinn_residual' 时生效)
    parser.add_argument('--lambda_phys', type=float, default=0.1,
                        help='PINN: ODE 残差损失权重')
    parser.add_argument('--lambda_jump', type=float, default=1.0,
                        help='PINN: Event 跳跃条件损失权重')
    parser.add_argument('--event_window', type=int, default=4,
                        help='PINN: Event 掩码窗口半径（时间步）')
    parser.add_argument('--event_tol', type=float, default=0.08,
                        help='PINN: 事件触发条件容差')
    parser.add_argument('--jump_ratio', type=float, default=0.3,
                        help='PINN: 跳变检测阈值（占变量值域比例）')
    parser.add_argument('--residual_subsample', type=int, default=1,
                        help='PINN: 残差计算时间步子采样率（1=全部，2=隔步，降低计算量）')
    parser.add_argument('--event_weight', type=float, default=0.1,
                        help='PINN: event 区间残差权重（软掩码，0=完全屏蔽，1=不屏蔽）')
    parser.add_argument('--lambda_penalty', type=float, default=1.0,
                        help='PINN v2: 负值惩罚权重（v1=10.0, v2=1.0）')

    # PINO 损失参数 (loss_type='pino' 时生效)
    # H1 Sobolev 损失: ||u-v||_{H1}² = α·||u-v||_{L2}² + β·||du/dt-dv/dt||_{L2}²
    # 时域 L2 (α) 已含在 MSE 主损失中，这里 β 控制频域梯度约束强度
    parser.add_argument('--lambda_h1', type=float, default=0.1,
                        help='PINO: H1 频域梯度损失权重（warmup 后线性增长到该值）')
    parser.add_argument('--h1_beta', type=float, default=1.0,
                        help='PINO: H1 频域项中 k² 的缩放系数（β in weight=α+β·k²）')

    # 自回归滚动选项
    parser.add_argument('--rollout_type', type=str, default='one_time',
                        choices=['one_time', 'autoregressive'],
                        help='预测方式: one_time=一次性预测(默认), autoregressive=自回归滚动')
    
    parser.add_argument('--norm_type', type=str, default='log1p', choices=['log1p', 'asinh_z', 'linear', 'asinh_scale'],
                        help='数据归一化类型: log1p (平滑对数归一化, 默认), asinh_z, asinh_scale, linear')
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--val_batch_size', type=int, default=256,
                        help='验证/测试的 batch size（不影响训练，设大加速评估，默认 256）')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--devices', type=int, default=1)
    parser.add_argument('--project', type=str, default=None, help='W&B project; default follows the biological system')
    parser.add_argument('--name', type=str, default=None)
    parser.add_argument('--no_wandb', action='store_true', default=False,
                        help='禁用 W&B 上传，仅本地日志')
    parser.add_argument('--plot_every_n_epochs', type=int, default=10,
                        help='定期在 W&B 记录代表性样本轨迹图的 Epoch 间隔 (默认 10)')
    
    # 🌟🌟🌟 新增 1：主动学习专属传参 🌟🌟🌟
    parser.add_argument('--al_strategy', type=str, default='none',
                          choices=CLI_STRATEGIES,
                          help="主动学习采样策略 (默认 none 代表锁定数据集; "
                               "旧轨迹池策略已归档; "
                               "al4pde_random/uncertainty/diversity=al4pde风格池化AL; "
                               "maal=Mutant-Aware AL (diversity+target priority); "
                               "al4pde_mass=按通路频率×机制频率优先选择生物学高频典型突变; "
                               "al4pde_novelty=纯随机候选池(无定向采样)+组合新颖性选择; "
                               "al4pde_residual=局部连续生化通道流速自适应相对物理残差选择; "
                               "al4pde_residual_diversity=相对残差门控+轨迹拓扑多样性混合选择; "
                               "al4pde_bifurcation=路线一:相空间吸引子与分岔临界流形主动学习; "
                               "al4pde_event_entropy=路线二:生物检验点离散事件转移熵; "
                               "al4pde_fisher_oed=路线三:泛函空间贝叶斯最优实验设计)")
    parser.add_argument('--atlas_csv', type=str, default=None,
                        help="已弃用 (保留仅用于兼容)")
    # al4pde 框架专用参数
    parser.add_argument('--al_pool_dataset', type=str, default=None,
                        help="未标注候选输入池路径；Fission 必须使用 fission.al_pool 生成的逐突变体预热池")
    parser.add_argument('--al_round_seed_policy', choices=('legacy', 'fixed'), default='legacy',
                        help='fixed: reseed each cold start by seed+10007*round, independent of acquisition RNG')
    parser.add_argument('--al_target_weight', type=float, default=0.4,
                        help="MAAL 的 target priority 权重 (默认 0.4; diversity 权重 = 1 - target_weight)")
    parser.add_argument('--al_mass_weight', type=float, default=0.5,
                        help="al4pde_mass 的 MASS 生物学分层优先级权重 (默认 0.5; diversity 权重 = 1 - mass_weight)")
    parser.add_argument('--al_novelty_weight', type=float, default=0.6,
                        help="al4pde_novelty 的组合新颖性权重 (默认 0.6; 突变单元(基因,突变类型)组合在训练集中的"
                             "覆盖稀缺度, 单元/对/三元/.../完整组合全子集评估, rescue motif 价值的主要代理, 主导选样)")
    parser.add_argument('--al_family_weight', type=float, default=0.2,
                        help="al4pde_novelty 的家族不确定性权重 (默认 0.2; diversity 权重 = 1 - novelty - family 自动归一化)")
    parser.add_argument('--al_trigger_epoch', type=int, default=10, help="兼容旧配置，当前外层重训不使用此参数")
    parser.add_argument('--al_num_add', type=int, default=500, help="追加量由 al_initial_train_size × (追加序号+1) 决定")
    parser.add_argument('--al_initial_train_size', type=int, default=None,
                        help="AL 初始训练目标及线性追加基数；已有初始训练集会直接复用")
    parser.add_argument('--al_initial_selection', type=str, default='kmeans',
                        choices=['kmeans', 'random'],
                        help="兼容旧配置，当前 callback 不使用；预生成初始集由 al_pool_manager 选取")
    parser.add_argument('--al_diversity_weight', type=float, default=0.5,
                        help="MAAL 多样性权重，与 al_target_weight 一起归一化")
    parser.add_argument('--al_pool_subset_size', type=int, default=10000,
                        help="兼容旧配置，当前在线策略不使用此参数")
    parser.add_argument('--num_al_rounds', type=int, default=4,
                        help="AL4PDE 外层重训轮数 (默认四轮训练、三次追加)")
    parser.add_argument('--al_round_epochs',type=int,default=None)
    parser.add_argument('--al_final_epochs',type=int,default=None)
    parser.add_argument('--al_round_warmup',type=int,default=None)
    parser.add_argument('--al_final_warmup',type=int,default=None)
    parser.add_argument('--al_uncertainty_metric', type=str, default='variance',
                        choices=['variance', 'entropy'],
                        help="兼容旧配置；当前 al4pde_uncertainty 使用 ensemble 方差")
    parser.add_argument('--al_ensemble_size', type=int, default=2,
                        help='Uncertainty 选样使用的独立训练成员数，默认 2；最后一轮仅训练主模型')
    parser.add_argument('--al_ensemble_uncertainty', choices=('adapt_loss', 'loss_mse', 'sample_variance'),
                        default='adapt_loss', help='AL4PDE adapt_unc_to_loss（跟随训练 loss，如 SafeRelativeL2Loss）；或固定 MSE / 无偏方差')
    parser.add_argument('--al_power_beta', type=float, default=1.0,
                        help='官方 Power 的不确定性幂指数，默认 1；必须有限且为正')
    parser.add_argument('--al_trajectory_sketch_dim', '--al_bait_sketch_dim',
                        dest='al_bait_sketch_dim', type=int, default=512,
                        help='BAIT/LCMD 预测轨迹共享投影维数，默认与官方一致为 512')

    # 机制与分岔增强超参数 (方案 A, 方案 C, 方案 A+C)
    parser.add_argument('--lambda_pattern', type=float, default=0.1,
                        help="Pattern 表型分类交叉熵损失权重 (默认 0.1)")
    parser.add_argument('--lambda_arrest', type=float, default=0.05,
                        help="Pattern C 阻滞态末端平坦稳态正则权重 (默认 0.05)")
    parser.add_argument('--pino_event_strategy', type=str, default='decoupled',
                        choices=['decoupled', 'huber', 'full'],
                        help="PINO ODE 残差处理 Event 跳变策略 (decoupled=33连续变量, huber=Huber截断, full=传统平方)")
    parser.add_argument('--huber_delta', type=float, default=1.0,
                        help="PINO 鲁棒 Huber 损失截断阈值 delta (默认 1.0)")

    # 实验管理与目录参数
    parser.add_argument('--exp_root', type=str, default=os.environ.get('EXP_ROOT', '/home/users/zsy/mydata/budding_yeast/experiments'),
                        help='统一分层实验根目录 (默认机械盘 budding_yeast/experiments，可用 EXP_ROOT 覆盖)')
    parser.add_argument('--exp_dir', type=str, default=None,
                        help='显式指定实验目录 (若指定则优先使用该目录作为输出路径)')
    parser.add_argument('--dataset_tag', type=str, default=None,
                        help='数据集简短标签 (如 massv3, v5, 用于构建分层路径)')
    parser.add_argument('--hparam_tag', type=str, default=None,
                        help='超参附加标签 (用于构建分层路径)')
    parser.add_argument('--use_hierarchical_dir', action='store_true', default=False,
                        help='启用分层语义化目录结构 (experiments/dataset/model/...)')

    parser.add_argument('--paper_train_rows', type=int, help='Check the frozen training split before fitting')
    parser.add_argument('--baseline_profile', choices=['legacy', 'paper_v1'], default='legacy',
                        help='paper_v1 fixes architecture, one-shot prediction and rel_l2_safe')
    args = parser.parse_args()
    apply_baseline_profile(parser, args, sys.argv[1:])
    if args.baseline_profile == 'paper_v1':
        configure_paper_precision()
    if not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.min_lr) or not 0 <= args.min_lr <= args.lr:
        parser.error('Require finite lr > 0 and 0 <= min_lr <= lr')
    if args.model == 'sc_fno' and (args.loss_type != 'sc_sensitivity' or not args.sensitivity_path):
        parser.error('sc_fno requires --loss_type sc_sensitivity --sensitivity_path <reference.npz>')
    if args.sensitivity_path and args.model != 'sc_fno':
        parser.error('--sensitivity_path is reserved for sc_fno')
    if args.model == 'sc_fno' and (args.al_strategy != 'none' or args.rollout_type != 'one_time'):
        parser.error('SC-FNO reference sensitivities currently require --al_strategy none --rollout_type one_time')
    if args.al_strategy != 'none' and strategy_spec(args.al_strategy).requires_ensemble and args.al_ensemble_size < 2:
        parser.error(f'--al_ensemble_size must be at least 2 for {args.al_strategy}')
    if args.al_strategy == 'al4pde_power' and (not math.isfinite(args.al_power_beta) or args.al_power_beta <= 0):
        parser.error('--al_power_beta must be finite and positive')
    if args.al_strategy in ('al4pde_bait', 'al4pde_lcmd') and args.al_bait_sketch_dim < 1:
        parser.error('--al_trajectory_sketch_dim / --al_bait_sketch_dim must be positive')
    args.normalization_fit_scope = TRAIN_FIT_SCOPE

    pl.seed_everything(args.seed, workers=True)

    # 导入实验管理工具库
    from budding_yeast_v2.utils.experiments.paths import (
        build_experiment_dir,
        generate_hparams_signature,
        save_metadata,
        setup_wandb_logger,
        clean_dataset_tag
    )

    # 确定实际实验输出目录
    run_name = args.name or f"{args.model}_{args.loss_type}_seed{args.seed}_trainfit1"
    if args.baseline_profile == "paper_v1":
        run_name += "_paper_v1"
    if args.exp_dir:
        actual_exp_dir = os.path.abspath(args.exp_dir)
    elif args.use_hierarchical_dir:
        ds_tag = clean_dataset_tag(args.dataset_tag or args.dataset_name)
        hparams_sig = generate_hparams_signature(
            width=args.width, modes=args.modes, batch_size=args.batch_size, lr=args.lr,
            epochs=args.max_epochs,
            model_name=args.model, extra_tag=args.hparam_tag, rollout_type=args.rollout_type,
            wavelet=args.wavelet, level=args.wavelet_level, n_blocks=args.n_blocks,
            use_adj=(args.model in SINGLE_VARIABLE_GRAPH_MODELS | RELATION_GRAPH_MODELS),
            graph_view=args.graph_view if args.model in SINGLE_VARIABLE_GRAPH_MODELS | RELATION_GRAPH_MODELS else None,
            graph_override=(args.adj_matrix_path is not None),
            relation_graph_version=1 if args.model in RELATION_GRAPH_MODELS else None,
            module_graph_version=1 if args.model in MODULE_DIRECTION_REPAIRED_MODELS else None,
            runtime_contract_version=1 if (args.model.startswith('hano') or args.rollout_type == 'autoregressive'
                                           or args.loss_type in ('pinn_residual','pino','hybrid_pino_colloc','hybrid_all')) else None,
            warmup=args.warmup_epochs,
            norm_type=args.norm_type,
            normalization_fit_scope=args.normalization_fit_scope,
        )
        actual_exp_dir = build_experiment_dir(
            exp_root=args.exp_root, dataset_tag=ds_tag, model_name=args.model,
            loss_type=args.loss_type, al_strategy=args.al_strategy,
            hparams_sig=hparams_sig, seed=args.seed
        )
    else:
        # 兼容旧版扁平目录
        actual_exp_dir = os.path.join(args.save_dir, run_name)

    ckpt_dir = os.path.join(actual_exp_dir, 'checkpoints') if (args.exp_dir or args.use_hierarchical_dir) else actual_exp_dir
    if args.al_strategy!='none':ckpt_dir=os.path.join(actual_exp_dir,'rounds')
    if args.al_strategy!='none' and os.path.isfile(os.path.join(actual_exp_dir,'config.json')):
        raise FileExistsError('AL output already contains a run; choose a new --exp_dir')
    if args.baseline_profile == 'paper_v1':
        # A batch launcher can already have opened train.log. Claim the run
        # atomically before setup, including when two direct CLIs race.
        os.makedirs(actual_exp_dir, exist_ok=True)
        if set(os.listdir(actual_exp_dir)) - {'train.log'}:
            raise FileExistsError(f'Existing paper output: {actual_exp_dir}')
        with open(os.path.join(actual_exp_dir, 'protocol.json'), 'x') as stream:
            json.dump(dict(protocol=args.training_protocol, precision=args.precision,
                           model=args.model, seed=args.seed), stream)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(actual_exp_dir, exist_ok=True)

    # 保存完整运行配置与元数据快照

    def build_fresh_model():
        """构造一个全新随机初始化的模型 (v2.3 al4pde 外层重训: 每轮冷启动)。"""
        return YeastLitModule(
            model_name=args.model,
            adj_matrix_path=args.adj_matrix_path,
            graph_view=args.graph_view,
            graph_load_policy=args.graph_load_policy,
            wavelet=args.wavelet,
            num_vars=datamodule.num_vars,
            param_dim=datamodule.num_params,
            system_id=datamodule.system_id,
            modes=args.modes,
            width=args.width,
            n_blocks=args.n_blocks,
            seq_len=datamodule.T_STEPS,
            wavelet_level=args.wavelet_level,
            sensitivity_weight=args.sensitivity_weight,
            loss_type=args.loss_type,
            lr=args.lr,
            min_lr=args.min_lr,
            lr_schedule=getattr(args, 'lr_schedule', 'cosine'),
            stable_epochs=getattr(args, 'stable_epochs', 0),
            weight_decay=args.weight_decay,
            max_epochs=args.max_epochs,
            warmup_epochs=args.warmup_epochs,
            d_lambda=args.d_lambda,
            ode_method=args.ode_method,
            ode_rtol=args.ode_rtol,
            ode_atol=args.ode_atol,
            baseline_profile=args.baseline_profile,
            lambda_phys=args.lambda_phys,
            lambda_jump=args.lambda_jump,
            lambda_penalty=args.lambda_penalty,
            event_window=args.event_window,
            event_tol=args.event_tol,
            jump_ratio=args.jump_ratio,
            residual_subsample=args.residual_subsample,
            event_weight=args.event_weight,
            lambda_h1=args.lambda_h1,
            h1_beta=args.h1_beta,
            lambda_pattern=args.lambda_pattern,
            lambda_arrest=args.lambda_arrest,
            pino_event_strategy=args.pino_event_strategy,
            huber_delta=args.huber_delta,
            rollout_type=args.rollout_type,
            norm_type=args.norm_type,
        )

    model_numpy_state=np.random.get_state()
    datamodule = YeastDataModule(
        dataset_path=os.path.join(args.data_dir, args.dataset_name),
        batch_size_synth=args.batch_size,
        val_batch_size=args.val_batch_size,
        num_workers=args.num_workers,
        use_adj_matrix=False,  # Model owns its graph; DataModule does not inject one.
        norm_type=args.norm_type,
        fit_scope=args.normalization_fit_scope,
        sensitivity_path=args.sensitivity_path,
        seed=args.seed,
    )

    with log_stage('initial dataset loading and normalization',dataset=datamodule.dataset_path):
        datamodule.setup('fit')
    if args.baseline_profile == 'paper_v1':
        from budding_yeast_v2.data.dataset_archive import fingerprint
        from budding_yeast_v2.data.sensitivity import preprocessing_fingerprint
        if args.paper_train_rows is not None and len(datamodule.train_dataset_synth) != args.paper_train_rows:
            raise ValueError(f"Expected {args.paper_train_rows} training rows after splitting, "
                             f"got {len(datamodule.train_dataset_synth)}")
        configure_paper_data(datamodule, args.seed)
        state = datamodule.preprocessing_state()
        # Compare the actual split (including order) and fitted statistics across
        # architectures, even when a dataset carries its own precomputed split.
        args.data_identity = fingerprint(dict(
            dataset=state['dataset'], fit_scope=state['fit_scope'],
            split={key: np.asarray(ids).tolist() for key, ids in state['split'].items()},
            statistics=preprocessing_fingerprint(datamodule)))
    if args.system!='auto' and args.system!=datamodule.system_id:
        raise ValueError('--system contradicts the dataset biological system')
    if args.al_strategy != 'none':
        validate_system(args.al_strategy, datamodule.system_id)
        fission=datamodule.system_id=='fission'
        if args.al_initial_train_size is None:args.al_initial_train_size=5000 if fission else 10000
        if len(datamodule.train_dataset_synth)!=args.al_initial_train_size:
            raise ValueError('Initial actual train count differs from --al_initial_train_size; '
                             'generate the initial trajectory file with systems.al_initial --train-samples')
        args.al_round_epochs = (30 if fission else 50) if args.al_round_epochs is None else args.al_round_epochs
        args.al_final_epochs = (60 if fission else 100) if args.al_final_epochs is None else args.al_final_epochs
        args.al_round_warmup = args.al_round_warmup if args.al_round_warmup is not None else (3 if fission else 4)
        args.al_final_warmup = args.al_final_warmup if args.al_final_warmup is not None else (6 if fission else 8)
        if args.num_al_rounds<1 or min(args.al_round_epochs,args.al_final_epochs)<1 or min(args.al_round_warmup,args.al_final_warmup)<0:
            raise ValueError('AL rounds/epochs must be positive and warmup nonnegative')
    data_numpy_state=np.random.get_state()
    np.random.set_state(model_numpy_state)
    try:
        model = build_fresh_model()
    finally:
        np.random.set_state(data_numpy_state)
    with open(os.path.join(actual_exp_dir, 'graph_provenance.json'), 'w') as f:
        json.dump(model.graph_report(), f, indent=2)

    from budding_yeast_v2.data.label_metadata import dataset_label_summary
    args.system_id = datamodule.system_id
    if args.project is None:
        args.project = 'fission_yeast_v2' if datamodule.system_id == 'fission' else 'budding_yeast_v2_mass'
    label_summary = dataset_label_summary(datamodule)
    save_metadata(actual_exp_dir, args, extra_info={
        'exp_dir': actual_exp_dir, 'ckpt_dir': ckpt_dir, 'dataset_labels': label_summary,
    })
    # W&B Logger 结构化接入
    logger = setup_wandb_logger(args, exp_dir=actual_exp_dir, project=args.project)
    logger.log_hyperparams({'system_id': datamodule.system_id, 'dataset_labels': label_summary})

    AL4PDE_STRATEGIES = STRATEGY_NAMES

    lr_monitor = LearningRateMonitor(logging_interval='epoch')
    visualizer = SimToRealVisualizerCallback(plot_every_n_epochs=args.plot_every_n_epochs, seed=args.seed)

    if args.al_strategy in AL4PDE_STRATEGIES:
        # ================= v2.3 al4pde 外层重训式 AL (方案 A) =================
        from budding_yeast_v2.utils.sampling import ActiveLearningEngine
        from budding_yeast_v2.utils.sampling.online.io import round_record, metric_text
        NUM_AL_ROUNDS = args.num_al_rounds
        device_str = 'cuda' if args.device in ('cuda','gpu','auto') and torch.cuda.is_available() else 'cpu'
        print(f"🚀 [al4pde v2.3 外层重训] 策略={args.al_strategy.upper()} | "
              f"{NUM_AL_ROUNDS} rounds; {args.al_round_epochs} epochs, final {args.al_final_epochs}; cold starts, per-round normalization refit")

        datamodule.setup('fit')  # 构建数据集 (setup 幂等, 后续 fit 不会重建)

        al_cb = ActiveLearningEngine(
            trigger_every_n_epochs=getattr(args, 'al_trigger_epoch', 10),
            strategy=args.al_strategy,
            num_add=getattr(args, 'al_num_add', 500),
            perturbation=getattr(args, 'al_perturbation', 0.1),
            mae_threshold=getattr(args, 'al_mae_threshold', 0.05),
            initial_train_size=getattr(args, 'al_initial_train_size', 5000),
            initial_selection=getattr(args, 'al_initial_selection', 'kmeans'),
            diversity_weight=getattr(args, 'al_diversity_weight', 0.5),
            pool_subset_size=getattr(args, 'al_pool_subset_size', 10000),
            uncertainty_metric=getattr(args, 'al_uncertainty_metric', 'variance'),
            random_seed=args.seed,
            atlas_csv_path=getattr(args, 'atlas_csv', None),
            al_pool_dataset=getattr(args, 'al_pool_dataset', None),
            target_weight=getattr(args, 'al_target_weight', 0.4),
            mass_weight=getattr(args, 'al_mass_weight', 0.5),
            novelty_weight=getattr(args, 'al_novelty_weight', 0.6),
            family_weight=getattr(args, 'al_family_weight', 0.2),
            ensemble_uncertainty_mode=args.al_ensemble_uncertainty,
            power_beta=args.al_power_beta, bait_sketch_dim=args.al_bait_sketch_dim,
        )
        al_cb.enable_outer_loop_mode()
        al_cb.fill_acquisition_budget = True
        # 一次性: 缩至初始子集 + 生成候选池 + (diversity/maal/boundary) ODE 预计算
        with log_stage('AL pool setup',strategy=args.al_strategy):
            al_cb.setup(datamodule, device=device_str, exp_dir=actual_exp_dir)

        trainer = None
        eval_base_dir = os.path.join(actual_exp_dir, 'summary')
        os.makedirs(eval_base_dir, exist_ok=True)
        al_curve_records = []
        histories = []
        data_dir=os.path.join(actual_exp_dir,'data');os.makedirs(data_dir,exist_ok=True)
        # All methods reference the same immutable initial block; no run-local copy.
        initial_copy=al_cb._snapshot_initial_path
        pool_path=os.path.abspath(args.al_pool_dataset) if args.al_pool_dataset else None
        with open(os.path.join(data_dir,'pool_manifest.json'),'w') as handle:
            json.dump(dict(path=pool_path,system_id=datamodule.system_id,seed=args.seed,
                remaining_after_initial=int(al_cb._pool_size),initial_train_count=len(datamodule.train_dataset_synth),
                initial_dataset=os.path.abspath(initial_copy),normalization='refit_cumulative_train_each_round',
                acquisition_multipliers=[1,2,3]),handle,indent=2)

        for r in range(NUM_AL_ROUNDS):
            if r:
                # Lightning holds cyclic references to the previous module and
                # its multi-GB datasets. Release them BEFORE assembling a new
                # round, rather than relying on allocation-count-triggered GC.
                trainer = None
                model = None
                datamodule = None
                import gc
                gc.collect()
                if torch.cuda.is_available():torch.cuda.empty_cache()
                log_event('PROGRESS','previous round memory released',round=r+1)
            round_started=time.monotonic()
            log_event('START','AL round',round=r+1,rounds=NUM_AL_ROUNDS,strategy=args.al_strategy)
            round_dir=os.path.join(actual_exp_dir,'rounds',f'round_{r:02d}')
            os.makedirs(round_dir,exist_ok=True)
            # Include fixed holdouts and explicit indices so every checkpoint
            # can be replayed against exactly its own training/normalization data.
            round_dataset=os.path.join(round_dir,'dataset.json')
            with log_stage('round dataset and normalization refit',round=r+1,dataset=round_dataset):
                if not os.path.isfile(round_dataset):al_cb._save_al_snapshot(round_dataset,datamodule)
                datamodule=YeastDataModule(dataset_path=round_dataset,batch_size_synth=args.batch_size,
                    val_batch_size=args.val_batch_size,num_workers=args.num_workers,use_adj_matrix=False,
                    norm_type=args.norm_type,fit_scope=TRAIN_FIT_SCOPE,seed=args.seed)
                datamodule.setup('fit')
                # Re-encode pool inputs using this round's newly fitted statistics.
                al_cb.refresh_model_inputs(datamodule)
            args.max_epochs=args.al_final_epochs if r==NUM_AL_ROUNDS-1 else args.al_round_epochs
            args.warmup_epochs=min(args.max_epochs-1,args.al_final_warmup if r==NUM_AL_ROUNDS-1 else args.al_round_warmup)
            n_train = len(datamodule.train_dataset_synth)
            current_labels = dataset_label_summary(datamodule)
            logger.log_hyperparams({f'al_round_{r}_dataset_labels': current_labels,
                f'al_round_{r}_epochs':args.max_epochs,f'al_round_{r}_warmup':args.warmup_epochs,
                f'al_round_{r}_min_lr':args.min_lr})
            with open(os.path.join(round_dir,'labels.json'), 'w') as f:
                json.dump(current_labels, f, indent=2)
            torch.save(datamodule.preprocessing_state(),os.path.join(round_dir,'preprocessing.pt'))
            print(f"\n===== [al4pde v2.3] AL 轮 {r + 1}/{NUM_AL_ROUNDS} | 当前训练集: {n_train} =====")
            round_seed = args.seed + 10007*r if args.al_round_seed_policy == 'fixed' else None
            if round_seed is not None:
                pl.seed_everything(round_seed, workers=True)
            with open(os.path.join(round_dir, 'training_seed.json'), 'w') as handle:
                json.dump(dict(policy=args.al_round_seed_policy, seed=round_seed), handle)
            model = build_fresh_model()  # 冷启动: 全新随机初始化 + 全新余弦周期
            curve_callback = TrainingCurveCallback(save_dir=round_dir, exp_name=f"{run_name}_round{r+1}", loss_type=args.loss_type, model_name=args.model,round_output=True)
            from budding_yeast_v2.utils.sampling.online.logging import make_round_logger, log_round_evaluation
            from budding_yeast_v2.utils.training.convergence import LossChangeMonitor
            round_logger=make_round_logger(logger.experiment,actual_exp_dir,r)
            trainer = make_trainer(
                max_epochs=args.max_epochs,
                logger=round_logger,
                callbacks=[lr_monitor, EpochSummaryCallback(), curve_callback, LossChangeMonitor(round_dir)],
                enable_checkpointing=False,
                accelerator=args.device,
                devices=args.devices,
                gradient_clip_val=1.0,
                precision="bf16-mixed",
                strategy='ddp_find_unused_parameters_true' if args.devices > 1 else 'auto',
                reload_dataloaders_every_n_epochs=0,
                num_sanity_val_steps=0,
            )
            with log_stage('main model training',round=r+1,train_samples=n_train,epochs=args.max_epochs):
                trainer.fit(model, datamodule=datamodule)

            # 1. 保存当轮 Checkpoint
            round_ckpt = os.path.join(round_dir,'model.ckpt')
            with log_stage('checkpoint saving',round=r+1,path=round_ckpt):
                trainer.save_checkpoint(round_ckpt)
            print(f"💾 [AL 轮 {r + 1}] 已保存当轮 Checkpoint: {round_ckpt}")

            # Round-local compact evaluation: physical JSON and native real plots.
            round_eval_dir = os.path.join(round_dir,'eval')
            print(f"📊 [AL 轮 {r + 1}] 正在评估 {datamodule.system_id} 测试集 (真实突变体 {len(datamodule.test_dataset_real)} 株)...")
            from budding_yeast_v2.eval import evaluate_model_on_datamodule
            is_last_round = (r == NUM_AL_ROUNDS - 1)
            with log_stage('test evaluation and real-mutant plots',round=r+1,output=round_eval_dir):
                metrics = evaluate_model_on_datamodule(
                    model=model,
                    dm=datamodule,
                    device=device_str,
                    save_dir=round_eval_dir,
                    seed=args.seed,
                    batch_size=args.batch_size,
                    max_plots=None,synth_test_plots=0,compact=True
                )
            record = round_record(metrics, r, n_train)
            log_round_evaluation(logger.experiment,record)
            print(f"✅ [AL 轮 {r + 1} 评测] 样本量: {n_train} | "
                  f"Real Mutants MAE={metric_text(record['real_mutants_mae'])}, "
                  f"Rel-L2={metric_text(record['real_mutants_rel_l2'])}, "
                  f"Corr={metric_text(record['real_mutants_corr'])} | "
                  f"Synth Test MAE={metric_text(record['synth_test_mae'])}")
            al_curve_records.append(record)
            record.update(epochs=args.max_epochs,warmup_epochs=args.warmup_epochs,
                checkpoint=round_ckpt,dataset=round_dataset,normalization='refit_cumulative_train')
            convergence_path=os.path.join(round_dir,'convergence.json')
            with open(convergence_path) as handle:
                convergence=json.load(handle)
            change=convergence.get('final') or {}
            record.update(min_lr=args.min_lr,convergence_report=convergence_path,
                convergence_status=convergence['status'],
                train_loss_trend_pct_per_epoch=change.get('train_trend_pct'),
                val_mse_trend_pct_per_epoch=change.get('val_trend_pct'))
            histories.append(curve_callback.curve_logger)
            from budding_yeast_v2.utils.sampling.online.reporting import save_summary
            with log_stage('round summary and loss plots',round=r+1):
                save_summary(actual_exp_dir,al_curve_records,histories,metrics)

            # 4. Select with independently trained members, matching official top_k.
            if not is_last_round:
                if args.al_strategy != 'none' and strategy_spec(args.al_strategy).requires_ensemble:
                    from budding_yeast_v2.utils.sampling import train_acquisition_ensemble

                    def build_member_trainer(member_index):
                        # Primary member owns evaluation/W&B curves; auxiliaries
                        # only fit the same data and save their selection weights.
                        return make_trainer(
                            max_epochs=args.max_epochs, logger=False,
                            callbacks=[LossChangeMonitor(os.path.join(round_dir,'ensemble',f'member_{member_index:02d}'))],
                            enable_checkpointing=False,
                            accelerator=args.device, devices=args.devices,
                            gradient_clip_val=1.0, precision='bf16-mixed',
                            strategy='ddp_find_unused_parameters_true' if args.devices > 1 else 'auto',
                            num_sanity_val_steps=0,
                        )

                    with log_stage('acquisition ensemble training',round=r+1,members=args.al_ensemble_size):
                        members, member_records = train_acquisition_ensemble(
                            model, build_fresh_model, build_member_trainer, datamodule,
                            n_members=args.al_ensemble_size, seed=args.seed,
                            round_index=r, checkpoint_dir=os.path.join(round_dir,'ensemble'),
                        )
                    member_records[0].update(checkpoint=round_ckpt,
                                             seed_policy=args.al_round_seed_policy,
                                             seed=round_seed if round_seed is not None else args.seed)
                    with open(os.path.join(round_dir,'ensemble.json'), 'w') as f:
                        json.dump({'score': args.al_ensemble_uncertainty,
                                   'prediction': 'first_member', 'members': member_records}, f, indent=2)
                    al_cb.set_ensemble_members(members)
                try:
                    with log_stage('AL acquisition',after_round=r+1,budget=al_cb._al4pde_scheduled_num_add()):
                        al_cb.select_and_append(model, datamodule, device=device_str, exp_dir=actual_exp_dir)
                finally:
                    al_cb.set_ensemble_members(None)
                    if args.al_strategy != 'none' and strategy_spec(args.al_strategy).requires_ensemble:
                        del members
            log_event('END','AL round',round=r+1,train_samples=n_train,
                      elapsed_s=f'{time.monotonic()-round_started:.3f}')


        # 最终末轮: 保存 final-last-epoch.ckpt，并将最后一轮评估结果同步到 eval/ 根目录
        print(f'Final model: {round_ckpt}; final physical metrics: {eval_base_dir}/global_metrics_denorm.json')
    else:
        # ================= 非 al4pde: 单次 fit (最优权重依据 val_loss_synth) =================
        checkpoint_callback = ModelCheckpoint(
            dirpath=ckpt_dir,
            filename='best-{epoch:02d}-{val_loss_synth:.4f}',
            monitor='val_loss_synth',
            mode='min',
            save_top_k=1,
        )
        curve_callback = TrainingCurveCallback(save_dir=actual_exp_dir, exp_name=run_name, loss_type=args.loss_type, model_name=args.model)
        callbacks = [checkpoint_callback, lr_monitor, EpochSummaryCallback(), curve_callback]
        if args.baseline_profile == 'legacy':
            callbacks.insert(2, visualizer)
        else:
            update_counter = PaperUpdateCounter()
            callbacks.append(update_counter)

        print("🌱 [Baseline Mode] 未启用主动学习，数据集在全生命周期锁定。")

        trainer = make_trainer(
            max_epochs=args.max_epochs,
            logger=logger,
            callbacks=callbacks,
            accelerator=args.device,
            devices=args.devices,
            gradient_clip_val=1.0,
            precision=args.precision,
            strategy='ddp_find_unused_parameters_true' if args.devices > 1 else 'auto',
            reload_dataloaders_every_n_epochs=0,
            num_sanity_val_steps=0
        )
        with log_stage('static model training',epochs=args.max_epochs):
            trainer.fit(model, datamodule=datamodule)
        if args.baseline_profile == 'paper_v1' and trainer.is_global_zero:
            summary = update_counter.summary(trainer)
            summary.update(protocol=args.training_protocol, precision=args.precision,
                           best_checkpoint=checkpoint_callback.best_model_path,
                           train_batches=trainer.num_training_batches,
                           expected_steps=trainer.num_training_batches * args.max_epochs)
            with open(os.path.join(actual_exp_dir, 'updates.json'), 'x') as stream:
                json.dump(summary, stream, indent=2)
    
    wandb.finish()

if __name__ == '__main__':
    install_timestamped_streams()
    diagnostics=install_stack_diagnostics()
    log_event('INFO','runtime',pid=os.getpid(),timezone='Asia/Shanghai',stack_dump_SIGUSR1=diagnostics)
    with log_stage('experiment'):
        main()
