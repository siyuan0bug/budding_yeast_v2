# 模型与架构指南（Track B: Operators）

当前优先开展采样算法创新，沿用 LHS51 与 FNO-192。[跨架构采样兼容性审计与待办](notes/SAMPLING_COMPATIBILITY.md)已记录，暂缓实施。

## 1. 当前职责

- 模型定义在 `models/baselines/`（26 个注册入口，本轮九类十个配置见 [M04 paper_v1](notes/PAPER_V1.md)）与 `models/ours/`（30+ 生物/图/多尺度/事件神经算子源码），由 `models/yeast_lit_module.py` 统一注册与调度。
- `train.py`、`eval.py`、`tune.py` 为 CLI 入口，复用 `utils/training` 与 `utils/evaluation` 服务；采样模块不维护第二套 FNO 或训练器。
- `scripts/` 仅为命令行入口层，不得被 `models/`、`data/`、`utils/` 反向导入。

M04 九类十配置预览使用 `bash run_pipeline.sh --paper-v1 --dataset /path/to/frozen.npz`，由 [正式批量入口](../../scripts/launch/paper_baselines.py) 锁定 BF16 混合精度（Laplace NO 用 FP32）、WSD 与 47000 步预算和按种子配对的数据指纹。仅预览不启动训练。旧队列不自动启用此配置。

## 2. 输入输出契约

- **Budding**：实际初值与时间网格 `(B, 39, 2, T)`，归一化参数 `(B, 141)`，输出 `(B, 39, T)`。
- **Fission**：使用自身 16 变量、58 参数、300 分钟网格与实际初值（详见 [Fission 扩展契约](../shared/FISSION_EXTENSION.md)），禁止套用 Budding 维度或标签规则。
- `forward_ic_time(x, p)` 统一主模型调用；`fno`、`hp_fnoc` 及新增基线（`laplace_no`、`fnox`、`hp_fnox`、`saot`、`coevol_no`、`kano`、`latent_no`）暴露 `return_features=True` 返回末层隐藏特征供采样选择器使用（其中 `fno`/`hp_fnoc` 兼容 `gradient_bank` 输出头）。
- 模型输入采用统一编码后的 `float32`；磁盘存储物理初值 `y_init` 的 `float64` 不代表模型以 `float64` 训练。

## 3. 路线二科研账本与榜单

- [神经算子交接入口](research/README.md) · [研究主记录（M01–M04）](research/journal.md) · [当前状态 JSON](research/current_state.json) · [证据清单](research/evidence_manifest.json)
- [神经算子榜单与历史参考](LEADERBOARD.md)

## 4. 历史神经算子与关系图技术档案（`docs/operators/notes/`）

- [历史神经网络 Baseline 候选清单（2026-12-22）](notes/SELECTED_NEURAL_BASELINES_2026-12-22.md)：原 8 篇论文对应的 10 个选定基线入口、`lno → latent_no` 重命名与 `hpFNOx` 拓展体取舍；
- [模型全景与架构详解](notes/GUIDE_SNAPSHOT_1_ARCHITECTURE_AND_MODELS.md)：标准基线与原创生物/图算子家族（BioRefiner / HANO / MassAction / 异构图算子）详述；
- [神经算子设计与坏例机制剖析（ICHFO）](notes/OPERATOR_DESIGN_AND_BADCASES_2026-10-30.md)：54 配置审计、20 个真实突变体坏例逐通道分析、`biom_refiner_marker_closure` 冻结消融与 ICHFO 架构蓝图；
- [酵母图来源统一契约](notes/YEAST_GRAPH_SOURCE_CONTRACT_2026-10-18.md) 与 [六关系/27 模块图方向修复](notes/GRAPH_RELATION_MODULE_FIX_2026-10-19.md)：`data/yeast_graph.py:build_yeast_graph()` 权威图接口与 `models/ours/graph_contracts.py` 契约；
- [算子无关基线接口（KAN/Transformer/Mamba）](notes/OPERATORFREE_BASELINES_2026-10-21.md) 与 [早期 18 标准基线选型审计](notes/BASELINE_SELECTION_AUDIT.md)（上游 SHA256 见 [BASELINE_SELECTION_AUDIT.json](notes/BASELINE_SELECTION_AUDIT.json)）。

## 5. 扩展与加载要求

- 标准 baseline 只允许必要输入输出适配，不得加入原论文没有的图先验或参数调制机制后沿用原名；SC-FNO 要求严格匹配的灵敏度监督 sidecar。
- checkpoint 加载统一通过 `utils/evaluation/checkpoints.py`，严格校验归一化统计量、维度与 `system_id`。
