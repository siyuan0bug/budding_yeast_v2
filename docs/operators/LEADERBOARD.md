# 神经算子基准榜单与历史参考（Operators Leaderboard）

> 本榜单专门记录**路线二（神经算子架构）**在固定数据协议下的跨模型评测结果；采样算法对比见 [采样主榜](../sampling/LEADERBOARD.md)。

---

## 1. 当前统一新协议主榜（`rel_l2_safe` + `offline_pools/` + 三种子 `42 / 123 / 1024`）

**状态：待启动（`Pending`，尚未执行多架构正式重训）。**

后续神经算子正式横向评测须严格遵守以下统一契约（详见 [损失与评测](../shared/LOSSES_AND_PHYSICS_CONSTRAINTS.md) 与 [数据与归一化](../shared/DATASETS_AND_NORMALIZATION.md)）：
- **数据与切分**：复用 `offline_pools/` 固定离线池（或 COMPASS 产出的固定 30k 训练集），同模型家族共享 `seed 42 / 123 / 1024` 划分与 `train-only` `log1p + Z-score` 归一化；严禁接触 `real_mutants` 或 `synth_test` 调参选模。
- **训练损失与选模**：默认 `rel_l2_safe`（如需对比 `triple_dynamic` / `hybrid_mse_rel` / `sc_sensitivity`，须**单列损失维度**，不得只给 ours 换更优损失）；按来源池合成验证集选择最优 checkpoint。
- **核心客观指标**：双测试集（126 株 `real_mutants` 与 5,000 条 `synth_test`）同步报告 **`bVRMSE`（含 Median / P90 / Worst-20）、`MSE`、`MAE`、`Corr`**，并附可训练参数量与单批推理延迟。
- **标准基线边界**：`models/baselines/` 18 个标准基线（见 [基线选型审计](notes/BASELINE_SELECTION_AUDIT.md)）禁止注入原论文不存在的生物图先验或参数调制；`sc_fno` 须单列额外 Jacobian oracle 成本。

### 已有锚点参考（当前新协议 `5k → 30k` `rel_l2_safe` 下标准 `fno`）

*(注：下行为采样线已完成的 30k 持续训练标准 `fno` 锚点，供后续在同 30k 数据上替换骨干架构时作直接参考；非 100k 全量静态训练成绩。)*

| 模型 | 训练协议 / 数据规模 | 参数配置 | Real bVRMSE ↓ | Real MSE ↓ | Real MAE ↓ | Real Corr ↑ | Synth bVRMSE ↓ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `fno`（标准基线） | `5k→30k` `mutation` `random` 3-seed | `w192, n4, m24` | 0.2614 ± 0.0042 | 1.435 | 0.0923 | 0.9639 | 0.2535 ± 0.0034 |
| `fno`（标准基线） | `5k→30k` `mutation` `COMPASS-Clean 8.5k` 3-seed | `w192, n4, m24` | 0.2444 ± 0.0051 | 1.130 | 0.0844 | 0.9694 | 0.2601 ± 0.0008 |

---

## 2. 历史单种子归档参考（2026-10-30 跨模型审计，不可与新协议混排）

> [!WARNING]
> 下表数值来自 2026-10-30 对历史旧代码在旧数据集 `mutant_aware_pure_random_100000_210m_500s`（单种子 `seed 42`）上的存档 CSV 重新汇总（详见 [坏例与算子设计剖析](notes/OPERATOR_DESIGN_AND_BADCASES_2026-10-30.md)）。
> - 这些实验使用了旧版损失（`hybrid_mse_rel` / `triple_dynamic` / `hybrid_bifurcate`）和 2026-10-21 重构前的旧基线实现；
> - `mean RelL2` 为旧版逐 mutant 物理相对 L2（分母下界 `0.1`），**不是**当前主指标 `bVRMSE`；
> - **严禁**将下表数值直接归属到当前重构后的标准基线，也**严禁**与第 1 节新协议混排。

| 历史模型 | 历史损失 | Real MAE ↓ | Real MSE ↓ | 逐 mutant mean RelL2 ↓ | 最差 20 条 RelL2 均值 ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| BioRefinerPlus | `triple_dynamic` | 0.05673 | 1.00213 | 0.07408 | 0.28608 |
| EventHybrid | `triple_dynamic` | 0.07076 | 1.97730 | 0.11937 | 0.56144 |
| CausalReach | `hybrid_bifurcate` | 0.07836 | 3.28737 | 0.14867 | 0.74562 |
| BioRefinerPlus | `hybrid_mse_rel` | 0.08691 | 5.18461 | 0.14265 | 0.68618 |
| Bregman-WNO（旧） | `hybrid_mse_rel` | 0.09116 | 3.09348 | 0.11674 | 0.42158 |
| U-Net1d（旧） | `hybrid_mse_rel` | 0.09635 | 5.15945 | 0.14857 | 0.64825 |
| Transolver1d（旧） | `hybrid_mse_rel` | 0.10701 | 8.00400 | 0.14901 | 0.60980 |
| MWT1d（旧） | `hybrid_mse_rel` | 0.10962 | 2.93948 | 0.16162 | 0.58465 |
| AttractorPlus | `hybrid_bifurcate` | 0.11202 | 7.81337 | 0.13414 | 0.57358 |
| KoNODE（旧） | `hybrid_mse_rel` | 0.11226 | 2.55590 | 0.15610 | 0.53438 |
| GNOT（旧） | `hybrid_mse_rel` | 0.11301 | 5.96140 | 0.15985 | 0.61620 |
| FNO1d（旧） | `hybrid_mse_rel` | 0.11799 | 7.19826 | 0.13356 | 0.51125 |
| DeepONet（旧） | `hybrid_mse_rel` | 0.18957 | 9.08480 | 0.21231 | 0.55968 |
| LaMO（旧） | `hybrid_mse_rel` | 0.20049 | 6.37591 | 0.29393 | 0.89452 |
| Neural ODE（旧） | `hybrid_mse_rel` | 0.28264 | 14.92526 | 0.39976 | 1.24365 |

### 冻结读出替换消融（`biom_refiner_marker_closure`，2026-10-30，未重训）

在 126 条冻结 `BioRefinerPlus + hybrid_mse_rel` 轨迹上，仅将 `ORI/BUD/SPN` 替换为物理线性驱动解析积分（并行 `O(log T)` affine scan，参数量 `9,321,111` 与原 Plus 完全相同）：

| 逐 mutant 物理指标 | 替换前（冻结 Plus） | 替换后（Marker Closure） | 相对变化 | 逐例改善数 |
| :--- | :---: | :---: | :---: | :---: |
| MAE ↓ | 0.087015 | 0.078941 | `-9.28%` | `95 / 126` |
| MSE ↓ | 5.183655 | 4.722494 | `-8.90%` | `86 / 126` |
| 历史 mean RelL2 ↓ | 0.142708 | 0.148833 | **`+4.29%`（退化）** | `80 / 126` |

> **关键结论**：物理闭合读出仅是可独立验证的辅助消融，无法修复错误的上游周期素驱动（如 `#15` 假启动、`#124` CLB2 滞后）；端到端重训效果待在 M04+ 正式实验中验证。

---

## 3. 关联入口

- **科研主账本**：[交接入口](research/README.md) · [神经算子研究记录（M01–M03）](research/journal.md) · [当前状态 JSON](research/current_state.json) · [证据清单](research/evidence_manifest.json)
- **模型接口与历史档案**：[模型与架构指南](GUIDE.md) · [18 标准基线审计](notes/BASELINE_SELECTION_AUDIT.md) · [完整坏例与 ICHFO 设计](notes/OPERATOR_DESIGN_AND_BADCASES_2026-10-30.md)
