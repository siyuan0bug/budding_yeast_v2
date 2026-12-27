# 基准榜单与实验结果入口

## 1. 结果与批次入口

当前 LHS51 批次见[运行指南](GUIDE.md)和[实验目录](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/protocol_5k_30k_100plus100_lhs51/fno/lhs/)。各项完成情况以对应的 `completion.json` 为准。

旧版[十项基线计划](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/common_rounds_5k_30k_100plus100_lhs10/plan.json)仅供追溯。历史 COMPASS 三个种子存在[验证与测试重叠](SAMPLING_DOMAIN_AUDIT.md)，下方数据仅供诊断。已有 30k 主模型在原目录补入的新指标如下，NRMSE 报三种子均值和样本标准差。

| 历史方法 | Real NRMSE | Mutation Test NRMSE | Real NMAE | Real 最差 10% NRMSE 均值 |
|---|---:|---:|---:|---:|
| Random-Mutation | 0.2685 ± 0.0334 | 0.3599 ± 0.0059 | 0.0619 | 0.6523 |
| COMPASS-Clean | 0.2469 ± 0.0101 | 0.3539 ± 0.0024 | 0.0567 | 0.6138 |

[逐种子重评](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/reeval_30k_mutation_7cdcc17_20261225/performance.csv) · [写回记录](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/metric_writeback_20261226/manifest.json) · [字段与备份](GUIDE.md)。另两组历史 Power 损失对照仅为 10k 单种子诊断，独立报告。

- **历史 Mutation 结果根**：`/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/protocol_5k_30k_100plus100/fno/mutation/`
- **批次日志与状态**：`/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/common_rounds_5k_30k_100plus100/`
- **跨会话研究主账本**：[研究交接入口](research/README.md)、[完整研究记录](research/journal.md)、[当前状态快照](research/current_state.json)、[基线权威出处](BASELINES.md)。

---

## 2. 历史 `5k → 30k` 榜单（`mutation` 域，3 种子 `42 / 123 / 1024` 均值 ± 标准差）

统一条件：单主 FNO（`width=192, n_blocks=4, modes=24`）、`rel_l2_safe` 损失、冻结初始 5k 归一化、10 轮 × 2,500 新增 + 100 epoch 精调（总 200 epoch / 47,000 步 WSD）、`candidate_window='disjoint_shard'`（每轮 8,500 候选）、`generation_mode='continuous'`、第 101–200 epoch 合成验证最优 checkpoint。主指标为双测试集（126 株 `real_mutants` 与 5,000 条 `synth_test`）上的客观轨迹指标 **`bVRMSE`、`MSE`、`MAE`、`Corr`**。

| 排名 | 方法（年份 / 轨道） | 每轮前向 | Real bVRMSE ↓ | Real MSE ↓ | Real MAE ↓ | Real Corr ↑ | Synth bVRMSE ↓ | Synth MSE ↓ | Synth MAE ↓ | Synth Corr ↑ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **COMPASS-Clean 8.5k（Ours，纯黑箱 T2）** | **7.86k** | **0.2444 ± 0.0051** | **1.130** | **0.0844** | 0.9694 | 0.2601 ± 0.0008 | 34.34 | 0.1466 | 0.9313 |
| 2 | `lev_ll`（arXiv 2026，T1 #1） | 8.5k | 0.2519 ± 0.0024 | 1.665 | 0.0916 | 0.9728 | 0.2781 ± 0.0047 | 30.97 | 0.1597 | 0.9288 |
| 3 | `clustering_sensitivity`（ICML 2024，T1） | 8.5k | 0.2551 ± 0.0007 | 1.228 | 0.0893 | 0.9673 | 0.2594 ± 0.0028 | 36.33 | 0.1473 | 0.9270 |
| 4 | `vessal_penultimate`（ICML 2023，T1） | 8.5k | 0.2554 ± 0.0073 | 1.819 | 0.0928 | 0.9655 | **0.2530 ± 0.0036** | 26.29 | 0.1401 | 0.9284 |
| 5 | `low_rank`（ICML 2026，T1） | 8.5k | 0.2560 ± 0.0069 | 1.523 | 0.0915 | 0.9674 | 0.2557 ± 0.0024 | 27.46 | 0.1390 | 0.9286 |
| 6 | `power`（TMLR 2023，T1） | 8.5k | 0.2591 ± 0.0023 | 2.030 | 0.0951 | 0.9681 | 0.2570 ± 0.0030 | 26.84 | 0.1397 | 0.9308 |
| 7 | `random`（T1 随机） | — | 0.2614 ± 0.0042 | 1.435 | 0.0923 | 0.9639 | 0.2535 ± 0.0034 | 37.29 | 0.1467 | 0.9271 |
| 8 | `lcmd_ll`（JMLR 2023，T1） | 8.5k | 0.2733 ± 0.0093 | **1.086** | 0.0873 | 0.9657 | 0.2733 ± 0.0030 | — | — | — |
| 9 | `physics_pre_power`（ICLR 2026 W，白盒 T1） | 8.5k | 0.2733 ± 0.0049 | — | — | — | — | 17.03 | — | — |
| 10 | `hggs_gf_mgs`（AAAI 2025，T2 次名） | — | 0.2872 ± 0.0035 | 3.789 | 0.1242 | 0.9547 | 0.3329 ± 0.0036 | 61.11 | 0.2193 | 0.9014 |
| 11 | `breed`（SC-W 2024，T2） | — | 0.3135 ± 0.0076 | 2.995 | 0.1291 | 0.9497 | 0.2983 ± 0.0015 | 34.01 | 0.1803 | 0.9254 |
| 12 | `oed_temporal`（CMAME 2026，T2） | 8.5k | 0.3212 ± 0.0067 | 1.811 | 0.1171 | 0.9513 | 0.2853 ± 0.0028 | **16.41** | **0.1376** | **0.9357** |
| 13 | `ogas_round`（NeurIPS 2026，T2） | — | 0.3303 ± 0.0079 | 2.267 | 0.1283 | 0.9467 | 0.3249 ± 0.0028 | 56.71 | 0.2009 | 0.9155 |

### 历史差值（`COMPASS-Clean 8.5k`，commit `549d6ca`）
- **vs Track 1 #1 `lev_ll`**：Real bVRMSE 强 **`+3.0%`**（三种子 `3/3` 全胜：`0.2455/0.2502/0.2377` vs `0.2485/0.2540/0.2530`，单株胜率 **`83/126 = 65.9%`**）、Real MSE 降 **`-32.1%`**、Real MAE 降 **`-7.9%`**、Synth bVRMSE 强 **`+6.5%`**、每轮候选前向更低（`7,855 < 8,500`）。
- **vs 全部 4 个 Track 2 基线**：Real bVRMSE 强 **`+14.9% ~ +26.0%`**，Real MSE 降 **`-37.6% ~ -70.2%`**，Synth bVRMSE 强 **`+8.8% ~ +21.9%`**。
- **vs `random`**：Real bVRMSE 强 **`+6.5%`**、Real MSE 降 **`-21.3%`**、Real MAE 降 **`-8.6%`**；Synth 上在 MSE（`-7.9%`）、MAE、Corr 均反超 `random`，bVRMSE 差距收窄至 `0.0066`。

---

## 3. 历史 COMPASS 单变量精简消融轨迹（同 30k 三种子协议）

| 阶段 / 归档目录 | 关键改动 | 每轮前向 | Real bVRMSE ↓ | Real MSE ↓ | Real MAE ↓ | Synth bVRMSE ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| COMPASS v6（`_archive_compass_v6_20261207`） | 白盒基座（含 `RelPRE` 解析方程 + `Stream C` 悬崖） | ~21.7k | 0.2417 ± 0.0067 | 1.278 | 0.0838 | 0.2649 ± 0.0027 |
| COMPASS v6-BB（`_archive_compass_v6bb_20261208`） | 仅删除 `RelPRE`（100% 纯黑箱） | ~15.4k | 0.2460 ± 0.0046 | 1.693 | 0.0906 | 0.2660 ± 0.0010 |
| COMPASS v6-BB-noC（`_archive_compass_v6bb_noc_20261208`） | 再删除 `Stream C` 悬崖启发式与 `jump_proxy` | ~13.2k | 0.2491 ± 0.0026 | 1.789 | 0.0936 | 0.2633 ± 0.0017 |
| **COMPASS-Clean 8.5k（现行主法 `549d6ca`）** | 合并 Role 2/3 为 50/50 统一 FL、删 Stage-1 截断、池瘦身至 `≤8.5k` | **7.86k** | **0.2444 ± 0.0051** | **1.130** | **0.0844** | **0.2601 ± 0.0008** |
| R35 交互归属置换对照（`protocol_..._r35_perm_both`，`402671b`） | 保留分布/预算/Ridge，同层置换 Step B + Step 5 交互分数（`3/3` 变差，`d=+0.00368` 通过事前门槛） | 7.91k | 0.2481 ± 0.0060 | 1.789 | 0.0908 | 0.2590 ± 0.0019 |

---

## 4. 公平比较与历史协议隔离

- 严禁将历史 `2k → 10k` 冷启动协议（R01–R31）或旧损失 `rel_l2_eps0.01` 的结果与当前 `5k → 30k` (`rel_l2_safe`) 主榜混排。
- 所有实验须同时报告三个种子均值与标准差、真实 ODE 访问次数、每轮候选前向开销与双测试集全部客观指标；历史 R01–R33 详尽过程见 [研究主记录](research/journal.md)。
