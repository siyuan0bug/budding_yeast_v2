# 模型与架构指南（Track B: Operators）

## 1. 当前职责

- 模型定义在 `models/baselines/`（18 个严格无魔改标准基线）与 `models/ours/`（30+ 生物/图/多尺度/事件神经算子源码），由 `models/yeast_lit_module.py` 统一注册与调度。
- `train.py`、`eval.py`、`tune.py` 为 CLI 入口，复用 `utils/training` 与 `utils/evaluation` 服务；采样模块不维护第二套 FNO 或训练器。
- `scripts/` 仅为命令行入口层，不得被 `models/`、`data/`、`utils/` 反向导入。

## 2. 输入输出契约

- **Budding**：实际初值与时间网格 `(B, 39, 2, T)`，归一化参数 `(B, 141)`，输出 `(B, 39, T)`。
- **Fission**：使用自身 16 变量、58 参数、300 分钟网格与实际初值（详见 [Fission 扩展契约](../shared/FISSION_EXTENSION.md)），禁止套用 Budding 维度或标签规则。
- `forward_ic_time(x, p)` 统一主模型调用；`FNO.forward(x, p, return_features=True)` 暴露末层隐藏特征供采样选择器使用。
- 模型输入采用统一编码后的 `float32`；磁盘存储物理初值 `y_init` 的 `float64` 不代表模型以 `float64` 训练。

## 3. 路线二科研账本与榜单

- [神经算子交接入口](research/README.md) · [研究主记录（M01–M03）](research/journal.md) · [当前状态 JSON](research/current_state.json) · [证据清单](research/evidence_manifest.json)
- [神经算子榜单与历史参考](LEADERBOARD.md)

## 4. 历史神经算子与关系图技术档案（`docs/operators/notes/`）

- [模型全景与架构详解](notes/GUIDE_SNAPSHOT_1_ARCHITECTURE_AND_MODELS.md)：标准基线与原创生物/图算子家族（BioRefiner / HANO / MassAction / 异构图算子）详述；
- [神经算子设计与坏例机制剖析（ICHFO）](notes/OPERATOR_DESIGN_AND_BADCASES_2026-10-30.md)：54 配置审计、20 个真实突变体坏例逐通道分析、`biom_refiner_marker_closure` 冻结消融与 ICHFO 架构蓝图；
- [酵母图来源统一契约](notes/YEAST_GRAPH_SOURCE_CONTRACT_2026-10-18.md) 与 [六关系/27 模块图方向修复](notes/GRAPH_RELATION_MODULE_FIX_2026-10-19.md)：`data/yeast_graph.py:build_yeast_graph()` 权威图接口与 `models/ours/graph_contracts.py` 契约；
- [算子无关基线接口（KAN/Transformer/Mamba）](notes/OPERATORFREE_BASELINES_2026-10-21.md) 与 [18 标准基线选型审计](notes/BASELINE_SELECTION_AUDIT.md)（上游 SHA256 见 [BASELINE_SELECTION_AUDIT.json](notes/BASELINE_SELECTION_AUDIT.json)）。

## 5. 扩展与加载要求

- 标准 baseline 只允许必要输入输出适配，不得加入原论文没有的图先验或参数调制机制后沿用原名；SC-FNO 要求严格匹配的灵敏度监督 sidecar。
- checkpoint 加载统一通过 `utils/evaluation/checkpoints.py`，严格校验归一化统计量、维度与 `system_id`。
