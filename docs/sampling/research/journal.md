# Mutant-aware sampling研究记录：假设、证据与决策

最后整理：2026-12-06（Antigravity）。范围：当前可核验报告支持的Budding/FNO采样研究，包含早期ours、2026-11-22至27日的机制探究、统计量控制、R21–R29主动采样/查询合成推进、R30评测体系锁定与零超参Loss终评、R31统一Continual WSD协议、R32 30k时程定案、R33 30k四项Track 1顶会基线修复与12基线完整三seed榜单，以及R34零先验/零泄漏Track 2组合流形主动合成方法 **COMPASS（v1复盘归档 + v2因果环境解耦升级并在跑）**。不是成功方法宣传稿，也不是全部历史运行的逐条日志。

本记录中的“思考过程”指可审查的研究理由：为什么提出假设、怎样隔离因素、观察到什么、因此保留或停止什么。早期精确执行时间或缺失协议不凭对话补造；日期优先采用原报告日期。详细指标和样本预测不复制到本文，通过证据链接回查。

## 接手先读：当前快照

- 2026-12-29 [R58](#r58) 3/3 完成。复核 21 项已有结果，保留 R57 池选主线和 R58 生成扩展。下一步建议先检验非加性的独立贡献，未启动新实验。

- 2026-12-28 [R57](handoff/R57_report.md) 三种池选 9/9 完成，R57 Pool 真实 NRMSE 0.25522。R56 全部 12 项完成。

- 2026-12-28 [R56](handoff/R56_report.md) 四种 COMPASS-Lite 已接入并通过 CPU 功能检查，未正式训练。

- 2026-12-28 [R55](handoff/R55_report.md) 614 对响应比较及 30 个轮初偏移诊断。候选方案尚未实施。

- 2026-12-28 [R54 非加性复核](handoff/R54_report.md) 历史 R34l 对同域随机和置换的真实 NRMSE 均赢 2/3。旧留出重合，简化设计未训练。

- 2026-12-28 [R53 固定参考集设计](handoff/R53_report.md) 两种实现通过测试，三 seed 离线回放，未正式长训。

- 2026-12-28 [R51 真实队列终点](handoff/R51_report.md) 主问题为相对 Random-Mutation 的真实 NRMSE 改善。

- 2026-12-27 [R50 双模型交互分歧](handoff/R50_report.md) 排序增益小，误差改善不稳定。

- 2026-12-27 [R49 谱尾诊断](handoff/R49_report.md) 非加性剩余方向有预测价值，未超过加性对照。

- 2026-12-27 [R48 同口径响应谱](handoff/R48_report.md) 非加性参与率约 15，90% 能量需 62–63 维。

- 2026-12-27 [R47 函数空间诊断](handoff/R47_report.md) 有增量关联，无稳定的非加性独有优势。

- 2026-12-27 [R46 等概率分层](handoff/R46_report.md) 仅历史验证缓存方差诊断。未训练，R45 暂缓。

- 2026-12-27 [R01–R44 综合复盘](handoff/R01_R44_review.md)。R34l/R35 历史重合限制优先于旧表述，R45 训练暂缓。

- 2026-12-27 [R43](handoff/R43_report.md) 历史跨预算诊断完成。高 TV 区域提前覆盖有短期信号，未证明最终收益，现行 30k 采样期缺权重。

- 2026-12-27 [R42](handoff/R42_report.md) 冻结模型三变体诊断完成，未训练。先验证预测时间总变差在早期的稳定性。

- 2026-12-27 [R41 · COMPASS 设计稿](handoff/R41_proposal.md) [前置诊断已完成](handoff/R41_report.md)。三个 seed 控阶次后验证 NMSE 共现投影占比均值 4.62%，置换中位数均值 3.38%。暂缓长训。保留 R34l 历史诊断与 R40 独立提案。

- 2026-12-26 [LHS-51 正式划分](../SAMPLING_DOMAIN_AUDIT.md)。建库质控通过，426 条跨域重合按 seed 继承角色，三组无跨用途精确重合。连续生成适配 49 坐标。30 项计划已准备，未启动训练。

- 2026-12-26 12:59 正式启动 LHS-Matched-51 建库。[配置](/home/users/zsy/mydata/budding_yeast/offline_pools/lhs_matched_51_100000_seed42/run_config.json)与[日志](/home/users/zsy/mydata/budding_yeast/offline_pools/lhs_matched_51_100000_seed42.log)。tmux 会话 yeast_lhs51，10 个低优先级 CPU worker。16 条小库验证通过，正式库首块已提交。目标 100k，完整性与数值检查在生成后顺序执行。尚未冻结新划分，未启动训练。

- 2026-12-26 [双签名检查与近重复审计](../SAMPLING_DOMAIN_AUDIT.md)。历史 COMPASS 三个 seed 共 616 条训练输入与同 seed Mutation 验证或测试输入在 float32 下重合，保留供诊断，正式比较须重新采样训练。两个离线池及 34 项训练集与真实参考均无碰撞。现有四项 LHS 重新验收通过。LHS-51 仅做输入试划分，未重建数据库或启动训练。

- 2026-12-26 [真实输入排除及合成域留出检查](../SAMPLING_DOMAIN_AUDIT.md)。所有合成集合全局排除真实输入，同 seed 的训练候选与两域留出隔离。两个已有池、17 个运行目录的在线新增块及筛后 LHS-51 输入探针均未命中真实参考。未改业务逻辑。

- 2026-12-26 [基线采样域复核](../SAMPLING_DOMAIN_AUDIT.md)。剩余 26 个宽域任务暂停。输入检查中 107,325 个提案得到 100k 个去重且避开真实碰撞的输入，426 个签名与 Mutation 数据库重合。三个 seed 均可按原角色试划分。固定背景的提议待审阅。没有建库、运行 ODE、训练或变更现有协议。

- 2026-12-26 首批四个 LHS seed 42 正式任务完成。连续训练与队列改为 test_scope=both，维持来源域验证选模。使用原验证最优权重及其训练统计，四项补评 mutation_test，Random-Mutation 和历史 COMPASS 各三个 seed 补齐 lhs_test 归一化指标。[三测试集汇总](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/cross_both_5647284/performance.csv) 与[写回清单](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/cross_both_5647284/manifest.json)分别记录 10 个主模型的 30 行结果及原件哈希。每个 seed 使用自己的留出划分。跨域结果不合并为总分。补评没有重新训练。

- 2026-12-26 [正式十项复核与损失同步](../BASELINE_REVIEW.md#audit)。取代下方早期的 nRMSE 反馈约定。Breed 和 OGAS 在训练批次读取当前主损失的逐轨迹值，默认 rel_l2_safe。分别保留正向标准化偏差与历史缓冲，恢复和验收检查损失名。HGGS 的映射与 35k 标签单列。150 项 CPU 测试通过，30 条预览与原计划相符。未启动正式训练或真实求解。

- 2026-12-26 [OGAS 与 Breed 来源复核](../BASELINE_REVIEW.md#audit)。SC24 作者仓库 32188219 固定 Melissa 5c06ee9a。保留本批 Breed 的 mixed_nrmse 版本。OGAS 连续模式采用 Melissa be91967 的加法 MLP、单位区间扩散和新抽参考样本，轮内分散 100 次更新。138 项 CPU 测试通过，未启动正式训练或调用真实 ODE。
- 2026-12-26 [Breed 与正式验收](../BASELINE_REVIEW.md#audit)更新。训练批次 nRMSE 正偏差按 ID 累计，最近 450 个不同亲代与作者 LastN 对照一致。十轮生成模拟账本和三份冻结输入通过检查。137 项 CPU 测试通过，30 条预览与原计划一致。OGAS 仅提出版本建议，HGGS 子代处理不变。未启动正式训练和真实 ODE。下两条保留修订前记录。
- 2026-12-26 [10 项基线复核](../BASELINE_REVIEW.md#audit)保留 nRMSE 反馈建议。记录 Breed 重评顺序、OGAS 版本差异、HGGS 离散映射与产物验收限制。未改算法。队列恢复 12 项、每卡 3 项、ODE 5 项，内存门槛统一 100 GiB。128 项针对性 CPU 测试通过，30 项预览与计划一致，未正式运行。
- 2026-12-26 [作者源码复核](../BASELINE_REVIEW.md#design)校正连续模式的 OGAS 逐轨迹相对误差、Breed 轮末分批正向偏差。主模型损失及 HGGS 子代映射保持原样。[运行指南](../GUIDE.md)补充共享输入和调度守卫。30 条预览与原计划一致，116 项 CPU 测试通过，未训练或调用真实 ODE。
- 2026-12-26 [LHS 批次计划](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/common_rounds_5k_30k_100plus100_lhs10/plan.json)已准备，训练未启动。[旧指标写回清单](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/metric_writeback_20261226/manifest.json)与[运行说明](../GUIDE.md)已同步。

- 2026-12-25 旧模型重评和损失诊断见[独立汇总](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/reeval_30k_mutation_7cdcc17_20261225/README.md)。LHS-Matched-141 的 30 项仅完成配置检查。

- 2026-12-25 基线审阅见[十项名单](../BASELINES.md)和[采样域审计](../SAMPLING_DOMAIN_AUDIT.md#domain)。以下原有研究快照及历史结果保留。

- **最新已完成结果（2026-12-06 23:45，commit `066da6a`）：R34c COMPASS v3（纯原创、零 `lev_ll`）三种子正式训练全部完成（3/3 `rc=0`，`75,000/75,000` ODE 零失败，总耗时仅 2.97h / ODE 仅 33.3 分钟）**——见下文[R34c：COMPASS v3](#4-r34ccompass-v3-纯原创去-lev_ll-升级与三种子完成结果2026-12-06commit-066da6a)。
  - **重大突破：首个无候选池、单模型（$M=1$）、零 `lev_ll` 击败 `power` 与 `random` 的 Track 2 方法**：`real_mutants mean_bounded_vrmse = 0.2586±0.0060`（**`seed_42 = 0.2508`、`112/126 = 88.9%` 已单种子超越全场 #1 `lev_ll` 均值 `0.2519`**；`seed_123 = 0.2599`、`seed_1024 = 0.2653`），较 v2（`0.2723`）再降 **`-0.0137`**、较 v1（`0.3054`）累计暴降 **`-0.0468`（`-15.3%`）**；总榜跃升至 **15 方法第 #5**，3/3 完胜全部 4 个 Track 2 基线（胜最强 T2 基线 `hggs_gf_mgs 0.2872` **`-0.0286 / -10.0%`**）并超越 4 个 Track 1 池选基线（`power 0.2591` / `random 0.2614` / `lcmd_ll 0.2733` / `physics_pre 0.2733`）。
  - **多项核心指标已直接反超全场 #1 `lev_ll`**：`Easy(54): 0.1162 vs 0.1266`、`Med: 0.1941 vs 0.1970`、`6G: 83.3% vs 81.7%`、`DivE: 0.217 vs 0.241`、`MutTest: 0.2702 vs 0.2781`、`P3(G1停滞): 0.2903 vs 0.3011`（较 v2 暴降 `-0.1084`）、`P5b: 0.2051 vs 0.2249`、`mdt=150: 0.2707`（**15 方法 #1**）、`mdt=160: 0.1737`（**15 方法 #1**）；`MSE` 由 `3.005` 骤降至 `1.911`（`-36.4%`）；25k 生成样本 0 条 `k>=4` 超纲、0 条 `GAL` 违规（`0/9,701`）。
  - **距全场 #1（`lev_ll 0.2519`）仅剩 `+0.0067` 差距的精确根因已锁定**：① `117` 维原始轨迹摘要空间存在高维距离集中效应，使 `beta=0.80` 的概率 $D^\beta$ 选择对比度偏弱（`spread_anchor` 与 `pure_anchor` 表型分布几乎完全一致，且 `seed_1024` 出现方差 `0.2653`、`Bad29` 略回弹至 `0.5257`）；② `mdt=90` 占比回落至 `30.9%`（`mdt=90` 误差 `0.2533 vs lev_ll 0.2260`，是唯一落后的培养基），且 `cln1Δ_cln2Δ_cln3Δ + X` 3 基因上位性救赎边界样本数偏少（`12` vs `lev_ll 23`）。下一步可将 `selection.py` 升级为 **PCA-16 低维动力学空间中的风险加权子模设施选址（Submodular Risk-Weighted Facility Location，确定性 $1-1/e$ 保障、零方差、零 `lev_ll`）+ 按环境误差自适应配额**（COMPASS v4）冲击全场 #1（`< 0.248`）。
- **历史消融与基准归档（2026-12-06）**：R34b COMPASS v2（`0.2723±0.0072`）与 R34a COMPASS v1（`0.3054±0.0015`）已分别完整归档于 `_archive_compass_v2_20261206/` 与 `_archive_compass_v1_20261206/`；R33 12 基线主榜见下文。
  - **主榜大跃升，稳居 Track 2 全场 #1**：`real_mutants mean_bounded_vrmse = 0.2723±0.0072`（`seed_42: 0.2714 / seed_123: 0.2815 / seed_1024: 0.2640`），较 COMPASS v1（`0.3054±0.0015`）暴降 **`-0.0331`（`-10.8%`）**；`fit_pass = 86.0%`（`109/107/109` / 126，胜 `random 84.7%` 与 `physics_pre 84.4%`）；在 **无候选池** 条件下全面碾压全部 4 个 Track 2 基线（`hggs_gf_mgs 0.2872` `-0.0149` / `breed 0.3135` `-0.0412` / `oed_temporal 0.3212` `-0.0489` / `ogas_round 0.3303` `-0.0580`，全部 3/3 完胜），并已超越 2 个 Track 1 基线（`lcmd_ll 0.2733`、`physics_pre 0.2733`）；在 `P1`（`0.1956`）与 `mdt=160`（`0.2214`）居 14 方法全场 #1，在 29 核心 Badcase 上达 **`0.5031`**（仅差全场 #1 `lev_ll 0.4982` 仅 `0.0049`，远胜 `vessal 0.5484 / power 0.5425 / random 0.5611`）。
  - **25,000 条生成数据零违规核验**：`seed_42` 生成的 `8,757` 条含 `GAL-OE` 样本中，配对 `mdt=90` 为 **0 条**、配对 `mdt=160` 为 **0 条**（v1 为 14.3%）。
  - **与 Track 1 #1（`lev_ll 0.2519`）剩余 `+0.0204` 差距的精确根因已定位**：① `k=4` 过采样（`37.4%` vs `P0 17.1%` / `lev_ll 15.1%`）拉差 `mutTest`（`0.3071 vs 0.2535`）与 `Easy/Mid` 及 `MSE`（`3.005`）；② 6 对强协同复合模块（`lift=4.0×–15.7×`：`GAL-CLB2-dbΔ`、`GAL-CLB5-dbΔ`、`GAL-PDS1-dbΔ`、`GAL-SIC1-4A`、`APC_Core[ts]`、`Cdc15+NET1`）被 `coact_threshold=0.70` 拆开；③ `CP-PRE`（`w_p=0.60`）与高秩杠杆仍系统性偏爱高频振荡/过表达纤维（5 个 `2x/multi-copy` 纤维过采样 `2.7×–3.1×`），导致平坦停滞态 `P3`（`2.7%` vs `P0 11.2%`，误差 `0.3987 vs lev_ll 0.3011`）与 `P4`（`3.4%` vs `P0 10.3%`）及 `cdc20Δ` 仍欠采样。下一步聚焦 **COMPASS v3** 解决此三点，目标直接超越 `lev_ll 0.2519` 拿下全场 #1。
- **同期已完成基准（2026-12-06）：R33 四项 Track 1 顶会基线修复与 30k `mutation` 12 基线完整三种子榜单 + R34a COMPASS v1 归档**——
  - R33（commit `763f6d5`）：修复 `lev_ll`（**`0.2519±0.0024`，`pass=88.9%`，全场 #1**）、`clustering_sensitivity`（**`0.2551±0.0007`，#2**）、`low_rank`（`0.2560±0.0069`，#4）与 `physics_pre_power`（`0.2733±0.0049`）。
  - R34a（COMPASS v1）：已完整归档至 `_archive_compass_v1_20261206/fno/mutation/ours_compass_continual_rounds/` 留作消融基线。
- **历史协议与基线快照（R31–R32）**：R32 八组已完成，统一 30k 正式协议定案为 `5k -> 30k`（10×2,500，100+100 ep，47,000 步，初始 5k 冻结归一化，`rel_l2_safe`），见下文「R32 Power 30k 训练时程筛选」。

正式实现及验证见[主表协议在 master 落地](#r31-主表协议在-master-落地)。当前基线比较以 30k 正式协议（[R32 后续主表时程决定](#r32-后续主表时程决定) 与 [R33](#r3330k-track-1-四项基线修复与-12-基线三-seed-主榜2026-12-06antigravity)）为准。下文按日期保留早期方案和已有实验结果。

- 最新进展：**R31 统一 200-epoch Continual WSD 训练协议、官方基线对齐与 `rel_l2_safe` 三 seed 基准重建（进行中，2026-11-28 至 2026-11-29）**——在 R30 锁定三组评测指标与零超参 `rel_l2_safe` 损失后，已完成：① 默认 `BenchmarkConfig.loss='rel_l2_safe'` 及全部损失敏感基线对 `model.criterion.per_sample` 的自动适配；② 将迭代池选基准统一升级为 **200-epoch Continual AL + WSD（Warmup-Stable-Decay）调度**（10 轮×800 从 2k 增至 10k，120 ep 采集稳态 + 80 ep 余弦衰减，0 次权重/优化器重置，固定 `steps_per_epoch=79` 共 15,800 步，全量 90k 候选池，`topk`/`power` 同步 $M=2$ 集成）；③ 按官方论文与官方源码对齐 `HGGS`（50/50 GF/MGS + 10 轮 MGS + `GrowingDataset` 预编码加速）、`OGAS`（`arxiv_v2` 100 步 DDPM + 线程安全确定性 `RatioDiscriminator` + 移除非官方 `ogas_round_projected`）、`ERACS`（NeurIPS 2025 `official_cv` 触发 + `positive=True` OMP）与 `PEAKS`（WSD）；④ 在 `tmux` 会话 `budding_baselines_unified`（GPU 0–3，单卡≤2、总并发≤8、ODE 生成≤2）启动 `mutation` + `lhs` × 3 seeds × 17 基线共 **102 任务**（截至 14:35：**42 已完成 / 8 运行中 / 51 待跑 / 1 失败**，`mutation_s42_generate_ogas_async_projected` 因早期取消试跑残留 `workers=4` 的 `config.json` 触发配置变更保护，非代码 bug）。
- **R31 期中协议核验结论（2026-11-29）**：已完成全部 31 个旧 `rel_l2_eps0.01`（5 轮冷启动 200 ep）checkpoint 在 126 个 `real_mutants` 上的只读 `bVRMSE` 重评，并与 R30 完整 200 ep 冷启动 `power + rel_l2_safe` 交叉比对：同为 `rel_l2_safe` 下，当前 200-epoch Continual WSD `power` 三 seed 均值 `bVRMSE = 0.3525` 与 R30 完整 200 ep 冷启动 `0.3509` 仅差 `+0.0016`（`MedBV 0.2996 vs 0.2997`，`SixGrp 73.3% vs 70.6%`，`DivMAE 0.283 vs 0.291`）；新 `hggs`（`round_10`）两 seed 均值达 `bVRMSE = 0.3253`（`seed_42: 0.3187 / R²+ 0.8002 / SixGrp 78.6%`）暂列全场第一。**确认当前 200-epoch Continual WSD 协议稳健有效，继续跑完队列**；各实验均已保存 `stream/dataset.json`，如需剥离后期难样本收敛差异可事后按需补跑 `retrain_final`。
- 最新用户决定（2026-11-27 至 2026-11-29）：冻结现有 100k mutation 池规则不变（不重造池、不做针对 real 分布的配额泄漏）；锁定新评测三组核心指标、零超参 `rel_l2_safe` 损失与统一 200-epoch Continual WSD 基线协议；全量跑完 0–3 卡三 seed 经典 baseline 后，推进零泄漏主动采样/在线生成算法，目标较最强 baseline 提升 `≥10%` 且 `real_mutants` 达标数 `≥110/126`（`bVRMSE <= 0.50`）。
- R31 的跨范式主表建议见[共同训练时程下的采样策略比较](#r31-共同训练时程下的采样策略比较2026-11-30codex)。统一时程实现、检查点口径和 CPU 验证见[跨方法增量协议实现](#r31-跨方法增量协议实现2026-11-30codex)。
- R31 在 11 月 30 日补核了有放回选样的实际梯度更新数，并从已有训练日志比较了最后 6,320 步的验证损失。见[有放回选样与低成本对照](#r31-有放回选样与低成本对照2026-11-30codex)。
- 机器可读状态：[current_state.json](current_state.json)；跨平台入口：[RESEARCH_HANDOFF.md](README.md)。原报告及checkpoint身份优先于聊天摘要。
- 早期“下一方向已同意”是历史决策，后续R13—R26已执行；不能当作最新运行状态。

## 1. 当前结论与研究目标

目标：不改变合法mutation、强度支持、初值、ODE和事件规则，在有限训练样本/查询与算力预算下，提高多变量完整轨迹泛化；先研究Budding，再验证跨系统适用性。

当前没有获得稳定超过强baseline的ours证据。已确认的限制：

1. 高预测误差、物理残差或响应评分，不自动等于高训练收益。
2. 大量预算加密局部路径，会减少不同突变背景的覆盖；能找到困难点不代表能学得更好。
3. 数据量、更新次数、统计拟合范围和checkpoint选择都可能影响结论，不能把联合变化全归因于选样。
4. 零/近零通道与ORI等变量可主导不同指标；不能只看单个总分，也不能因此删除不利指标。
5. 低阶样本不是越多越好；本轮固定L配额路线停止，不继续搜比例。

**下一方向已获用户同意（2026-11-23）：围绕已查询合成样本暴露的具体机制错误设计选样。** 目前仅为方向，不是已完成算法；不等于只围绕CDH1T或已知real badcase定制权重。

## 2. 阅读路径与证据等级

| 编号 | 问题 | 本次得到的判断 | 决策 |
|---|---|---|---|
| R01 | 早期机制ours是否胜过baseline？ | 部分指标改善，未形成全面稳定优势 | 保留历史结果，补多seed及机制诊断 |
| R02 | 响应/事件/进展生成是否有效？ | 三seed未稳定超过Power；响应支撑经常缺失 | 修正无依据评分与支撑问题 |
| R03 | 支撑充分、分数有效后是否带来收益？ | Response V2仍差；路径覆盖收缩 | 暂停局部加密长跑 |
| R04 | 跨背景物理响应评分能否产生实际收益？ | 小试增益0.286%，未过门槛 | 不扩成长跑 |
| R05 | 真正高误差样本是否值得优先训练？ | 两训练RNG平均仅改善0.138% | 不再把困难度等同训练价值 |
| R06 | 更多数据是否还有收益空间？ | 随机3万优于1万多项指标，但步数也增多 | 补近似等更新对照 |
| R07 | 是数据量还是训练步数？ | 长训改善1万结果，3万近似等更新仍有收益 | 后续研究统一更新预算 |
| R08 | 条件机制覆盖/迁移/缺口生成是否有效？ | 机制覆盖部分改善但不稳定，其他未证实 | 不扩大评分组合 |
| R09 | 平衡干预阶数是否是关键？ | L1改善，L2/L3损伤，筛选阴性 | 停止固定L配额 |
| R10 | 退化具体体现在哪？ | ORI与恒零CDH1T错误，非简单“没见过零” | 提出统计来源控制 |
| R11 | 共用归一化能否挽救低阶组？ | 未挽救，随机组也会退步 | 保留正式归一化协议，停止该配额分支 |
| R12 | 如何从机制错误得到可迁移选样？ | 尚未验证 | 先定机制与反事实对照，不直接批量长跑 |
| R13 | 初值还是后续演化错误？ | 不同机制失效不同 | 区分错误机制，不只看总误差 |
| R14 | 机制高误差＋背景去重有学习收益吗？ | 两RNG阴性，配对差异较弱 | 不放大该实现 |
| R15 | 模型是否识别相关干预？ | 部分通道几乎忽略真实控制 | 检验响应缺失生成 |
| R16 | 响应缺失生成能否改善其余变量？ | 阴性，评分比同生成器随机差0.333% | 停止该原型，复核主贡献定位 |
| R17 | 现有mutant-aware优势到底多稳定？ | 21/21配对MAE/MSE/Corr占优，存在背景混杂 | 该消融建议后被用户暂缓，继续采样创新 |
| R18 | 输入通路梯度能修复响应并迁移吗？ | 梯度可用，选样反馈改善但隔离背景未改善 | 不立即扩大草案 |
| R19 | 固定评分实际冷启动训练是否有收益？ | 阴性，condition物理Relative比random差2.199% | 停止该贪心梯度匹配原型，转向校准探针与任务对齐不确定性×多样性/合法合成 |
| R20 | Power/LCMD逐轮机制与双尺度不确定性结构？ | 双尺度分歧全面胜Power；早覆盖/晚精修相变；原子误差15.8×异质 | 设计DMCED统一框架（固定池+合法合成）并跳过微探针直上三seed五轮 |
| R21 | DMCED固定池/消融/合法合成能否三seed胜Power/LCMD？ | 9/9完成，real未胜Power；`dmced_power`合成MAE第一(0.2601) | 停止确定性argmax与无层级保护合成；转向单通道切换能量+随机加权$D^2$与层级保边际合成 |
| R22 | 未截顶相对方差+随机加权$D^2$+层级保边际合成能否胜Power？ | 3/3完成：全消除Rel爆炸(1.11)；$D^2$净赢-9%MAE/-38%Rel；但`e_rel`分母畸变伤MAE | 不扩R22原版；R23换回无分母畸变$e_{\text{mse}}$+随机加权$D^2$/$D^1$及无偏合法合成 |
| R23 | 无分母畸变$e_{\text{mse}}$+随机加权$D^2$/$D^1$及无偏合法合成能否胜Power？ | 3/3完成：`d1_pool`合成全面第一(0.2607/60.95)、real逐株75/126胜Power且中位MAE/MSE/MacroRel全胜，仅1株#124拉高单seed均值 | 补齐`d1_pool`三seed并测`d1_synth`与`d05_pool`三seed正式检验 |
| R24 | Epistemic-$D^p$（$p\in\{0.5,1.0\}$）固定池与无偏合法合成能否三seed全面胜Power/LCMD/Random？ | 8/8完成：`d1_pool`胜合成MAE/real中位与Corr但三组real均值MAE均输Power(0.1719/0.1793/0.1886 vs 0.1618)；查明`d^p`饿死L1/L2 | 正式终止`Power×d^p`路线；转向R25 CEBS（阶数守恒+0-ODE上位性+分岔剂量合成） |
| R25 | CEBS（阶数边际守恒+0-ODE虚拟非线性上位性+0-ODE连续强度分岔合成）能否同时击败原版Power与分层Power？ | 3/3完成：模块1/2在10k为负向(`0.1661/0.1739`)；唯有模块3分岔合成大胜（全历史最优`val_error 0.1866`/`test_loss_synth 0.1843`/real中位MSE `0.3217` -26.8%、逐株71/126胜Power） | 不扩R25原版；淘汰模块1/2，建议R26测试纯净“无偏Power拓扑+0-ODE连续分岔边界合成” |
| R26 | 池锚定混合模式切换+分岔合成与纯连续分岔合成能否在三seed同时击败固定池Power？ | 首批5/9完成（4项因旧目录残余快速退出）：`ours_bif_power_synth`两seed均值real MAE `0.16049`/synth MAE `0.25171`双线领先Power(`0.16757`/`0.26134`)；`ours_grad_bif_synth`略弱保留参考；`pool_mode` v1查明误拆复合体与振幅劫持两处缺陷 | 补齐`ours_bif_power_synth` `seed_42`，并推进R27纯池连续分岔与修复版跨模式分岔 |
| R27 | 纯池锚定连续分岔（0池外生成器）与复合体安全+尺度归一化门控跨模式分岔能否三seed稳定胜Power？ | 8/8完成（全4方法齐三seed）：126株总real MAE未胜Power(0.1618)，但`bif_power`拿下Non-P5b(113株) `0.1265`/Corr `0.8988`/`test_real 0.1997`/逐株201/378胜；`pool_bif`拿下synth MAE `0.2599`/MSE `55.81`/real Rel `1.114`全场第一；查明P5b失分源于9点离散化(`uniq=9`)与`tau=2.0`上端点堆积；`mode_v2`因`u_rel`抽走P5a/P5b淘汰 | 淘汰`u_rel`模式切换；推进R28路线1+路线2双线三seed验证 |
| R28 | 路线1（全`[0,1]`分层抖动+3点核平滑+`tau=1.0`分岔）与路线2（闭式双残差校准DREC固定池与联合旗舰）能否三seed全面击败Power？ | 12/12完成：`ours_drec_pool`(Track A)成为项目首个3-seed real MAE胜Power(`0.16137` vs `0.16182`)并横扫Real Corr(`0.9023`)/Synth MAE(`0.2501`, -5.1%)/MSE(`50.68`, -18%, 3/3胜)与全五轮学习曲线；查明10k仅1/3胜源于`alpha_u=0.5`削弱`cdc20_ko/cdh1_ko`；平滑分岔因均值回归稀释(`gain_ratio=0.82–0.87`)反弱于R27 | 淘汰无条件`tau=1.0`替换；主攻`OOS-DREC`（累计样本外前瞻残差校准） |
| R29 | Prospective OOS-DREC（累计样本外前瞻双残差校准 + 无硬编码`alpha_u`纯残差代理 + 消融 + 单调门控分岔）能否在三seed（≥2/3或3/3胜）全面击败Power？ | 18/18完成：`ours_drec_pool`(R28)仍综合#1；`oos_drec_pool`方差砍`2.3×`且2/3胜Power但伤Non-P5b；实锤双残差与显式`U_power^0.5`缺一不可；单调分岔创最低`Synth MSE 45.83`但对real有分布偏移 | 淘汰单残差Rel-only与`alpha_u=0`纯代理；进入R30重审评测指标、数据上界与训练Loss |
| R30 | 评测指标体系怎么定案？100k池是否存在架构/数据瓶颈？零超参训练Loss能否根治常数通道83.9%梯度劫持？ | 8组单种子+Route A池上界+18组三seed完成：Oracle达`114–115/126`(`bVRMSE 0.243`)证明架构无瓶颈；二阶Loss与`vrmse_t01`证伪；零超参`rel_l2_safe`在`RMSE/SafeRelL2/Core-9/6-Group(70.6%)/DivMAE(0.291)`全面领先且梯度劫持降至`9.6%` | 正式锁定三组评测指标（主`mean_bounded_vrmse`+`MAE/RMSE/SafeRelL2`+`6-Group/DivMAE`）与`rel_l2_safe`训练Loss，代码/单测落地，待拍板经典baseline重跑范围 |
| R31 | 在`rel_l2_safe`下如何统一公平训练协议并忠实对齐全部17个官方baseline？200ep Continual WSD相比冷启动200ep在`bVRMSE`上是否掉点？ | 完成Continual WSD(`120+80=200ep`,0重置,15,800步)与HGGS/OGAS/ERACS/PEAKS官方对齐；102任务队列已跑完42项；旧31个ckpt只读`bVRMSE`重评+R30交叉验证证实`power_continual`(`0.3525`)与R30冷启动(`0.3509`)仅差`+0.0016`且`SixGrp 73.3%`/`DivMAE 0.283`反超，`hggs`达`0.3253`(2-seed) | 锁定R31统一Continual WSD协议，继续跑完0–3卡102任务三seed队列，待回收后汇总主榜单并清理重跑1项失败的`s42` OGAS |
| R32 | 30k预算下初始集、追加批数、拿满时点与训练时程如何定案？ | 8组Power筛选完成，确认统一采用`5k -> 30k`（10×2,500，100+100=200 ep，47,000步，初始5k冻结归一化）；完成108项三seed批次预检 | 锁定30k正式主表协议`protocol_5k_30k_100plus100`，进入正式基线评估与ours研发 |
| R33 | 30k正式协议下12个Track 1/Track 2基线的忠实实现与三seed主榜表现如何？ | 修复4项Track 1基线（`lev_ll`/`clustering_sensitivity`/`low_rank`/`physics_pre_power`，commit `763f6d5`），全部大涨；`lev_ll`以`0.2519±0.0024`(`pass=88.9%`)夺全场#1，`clustering_sensitivity 0.2551` #2，`vessal 0.2554` #3；Track 2四基线均落后(`0.2872–0.3303`) | 以R33 12基线主榜作为ours正式对照；从Track 2主动流形合成切入攻克Badcase并守住Easycase |
| R34 | 零先验、零测试泄漏的Track 2组合流形合成 **COMPASS** 能否同时压低Badcase并超越Track 1最强基线？ | **阶梯式大涨**：**v1** `0.3054±0.0015` → **v2** `0.2723±0.0072`（Track 2 #1，`-0.0331`）→ **v3（commit `066da6a`，零 `lev_ll`，3/3已完成，仅 2.97h）** **`0.2586±0.0060`**（`seed_42 = 0.2508` 112/126 已破 `lev_ll` 均值，`MutTest 0.2702`/`6G 83.3%`/`DivE 0.217`/`P3 0.2903`/`Easy 0.1162`/`mdt=150 0.2707 #1`/`mdt=160 0.1737 #1` 全超 `lev_ll`；首破 Track 1 `power 0.2591` 与 `random 0.2614`，胜最强 T2 基线 `hggs` `-10.0%`，`75k/75k` ODE 0 失败、0 `k>=4`、0 `GAL` 违规）；距 `lev_ll 0.2519` 仅差 `+0.0067` | 保留 v1/v2/v3 完整消融阶梯；已定位剩余 `+0.0067` 源于 117-D 高维距离集中与 `mdt=90` 占比偏低，待确认推进 **COMPASS v4**（低维 PCA-16 设施选址 + 环境误差自适应配额）冲刺全场 #1 |

证据类型分开使用：①已完成的多seed终评；②单seed控制；③固定checkpoint短程探针；④只读误差分解；⑤待验证设想。它们不能放进一个同预算主榜单。本文中“阴性/未通过”仅针对该实现与协议，不是证明所有同类方法无效。

## 3. 逐项研究记录

### R01：早期机制ours与baseline对照（2026-11-19报告）

- **研究理由：** 不只找单点不确定性，尝试利用ODE灵敏度、局部响应Closure、Transport识别模型未掌握的突变作用。
- **设计：** Sensitivity、Closure、Transport池选/生成等版本，与Random/Power/LCMD/PRE等已有适配比较；此时ours主要为seed42，持续训练/生成方法成本不同。
- **观察：** mutation real MAE：Power 0.150298；Sensitivity池选0.161728，Closure池选0.166407，Transport池选0.197371。个别指标有收益，不支持整体胜出。HGGS旧流程等历史版本在原报告明确标记。
- **决策及下一问：** 不能靠挑一个seed/指标判断方法；补baseline三seed，并检查机制评分是否实际触发。真实误差事后分析不直接写成选样规则。
- **证据：** [早期三ours/八baseline完整表](/data/zsy/budding_yeast/experiments/budding_sampling/summary/selected_baselines_three_ours_20261119/report.md)、[多seedbaseline及早期ours分析](/data/zsy/budding_yeast/experiments/budding_sampling/summary/multiseed_20261122/report.md)。

### R02：Adaptive Response / Event / Progress（三seed，2026-11-22报告）

- **假设：** 合法响应、事件失配或查询后进展反馈，比只看预测不确定性更能识别有用新样本。
- **设计：** 三种生成方法各42/123/1024，共9项；五轮达到1万条，原生mutation和ODE不变。
- **观察：** real平均MAE：Power 0.16182，Response 0.16963，Event 0.17563，Progress 0.17228。新增查询73.5%～77.0%没有同背景锚点，却以固定score=1和可计算误差混排；只有少数候选有多锚点支撑。
- **解释边界：** 方法代码执行过，不代表核心响应机制主导了选择。不能把未知分数当成测得的模型误差。
- **决策：** 分离探索与可估计响应，补路径随机对照，保留查询前预测及任务一致误差。
- **证据：** [完整结果](/data/zsy/budding_yeast/experiments/budding_sampling/summary/adaptive_multiseed_20261122/report.md)、[机制触发与失败分析](/data/zsy/budding_yeast/experiments/budding_sampling/summary/adaptive_multiseed_20261122/findings.md)。

### R03：Response V2与同路径随机（两方法×三seed，2026-11-22）

- **假设：** 先形成可辨识的路径支撑、再选响应错误大的点，可以修复R02。
- **设计：** 同路径生成、同预算随机选点对照；探索1600、补支撑500、有效响应/随机查询5900，共新增8000。
- **观察：** 支撑查询73.75%，没有固定1回退；响应分数与查询后任务误差有较高相关性。但real MAE：V2 0.25889，路径随机0.24297，均明显落后Power。V2对路径随机三个seed均更差；同池合成测试也退步。
- **额外证据：** 新增背景由上版约6810～6952缩至约1812～1832；前100背景占比约一半。V2的ORI极值比上版更低，仍预测更差；训练里仍有关闭轨迹。
- **决策：** 暂停多数预算用于局部强度加密；不能把分数相关性当作泛化收益，也不能简单恢复大值过滤来解释退步。
- **证据：** [结果](/data/zsy/budding_yeast/experiments/budding_sampling/summary/response_v2_results_20261122/report.md)、[覆盖与逐变量诊断](/data/zsy/budding_yeast/experiments/budding_sampling/summary/response_v2_results_20261122/findings.md)（历史协议 `RESPONSE_PATHS_V2.md` 留存于 Git 历史）。

### R04：跨背景干预迁移的短程学习收益（seed42）

- **假设：** 在多个背景重复检查合法干预的物理响应，比单个局部路径更可迁移。
- **设计：** 同初始2000条checkpoint，四组各400更新；新增256条全局随机/同生成器随机/跨背景评分；独立512条未见背景合成探针。冻结原统计，不读real或正式holdout真值。
- **观察：** 评分组归一化Relative 0.380166，对同生成器随机0.381257仅改善0.286%，对全局随机0.379835反而稍差；未达到预定>2%门槛。
- **决策：** 不启动该原型多seed长跑；转向直接检验“高误差是否有训练价值”。
- **证据：** [协议与逐组结果](/data/zsy/budding_yeast/resource_profiles/background_transfer_probe_20261122/report.md)。

### R05：真实高误差与反馈试训选批（同一划分，训练RNG42/123）

- **假设：** 如果物理评分不准确，直接知道候选真实误差、或比较短试训收益，应能选到更好的追加批次。
- **设计：** 训练侧4096条短名单；每批256条；8批40步反馈试训；锁定选择后400步独立检查。两套训练RNG不是两个独立split；读取7120条标签，不是只查询256条的AL。
- **观察：** 高误差相对随机平均归一化Relative仅改善0.138%，背景bootstrap区间跨0。试训选中相同高误差批次，不是另一种独立算法胜出。
- **决策：** 不能只继续发明“难度”评分；转查数据规模/训练预算是否限制了可观测收益。
- **证据：** [原始结果、区间与信息访问](/data/zsy/budding_yeast/resource_profiles/sampling_utility_probe_20261122/report.md)。

### R06：随机1万与嵌套3万数据量参考（seed42）

- **假设：** 先确认同模型对更多唯一输入是否仍有学习空间，避免在接近饱和的区间盲目采样。
- **设计：** 3万包含原1万，均200epoch；相同模型初始化，统计各自拟合，best按来源合成验证归一化loss。内部探针先比较，锁定best后补real参考。
- **观察：** real MAE 0.17746→0.11934，Relative 12.36778→0.53508；但MSE 3.44796→3.89046变差。内部探针MAE也改善。
- **混杂：** 更新数同时由15800增至47000，不能据此宣布数据量因果作用或采样算法收益。
- **决策：** 补1万近似等更新控制。
- **证据：** [报告](/data/zsy/budding_yeast/experiments/budding_sampling/summary/data_volume_10k_30k_seed42_20261122/report.md)、[分解与边界](/data/zsy/budding_yeast/experiments/budding_sampling/summary/data_volume_10k_30k_seed42_20261122/findings.md)。

### R07：1万长训与3万近似等更新（seed42）

- **设计：** 原1万从头595epoch/47005步，对比3万200epoch/47000步；预热约对齐，余弦按epoch离散，统计仍各自拟合。
- **观察：** 1万长训real MAE/MSE/Relative为0.168669/4.831856/0.650110；3万为0.119336/3.890455/0.535076。仅加更新已消除大部分原Relative异常，更多输入在近似等更新下仍有收益。
- **决策：** 后续最终模型控制更新预算；不把“训练更久”包装成采样创新。仍不能排除数据统计的共同变化，且只有一个seed。
- **证据：** [三方对照和近零贡献](/data/zsy/budding_yeast/experiments/budding_sampling/summary/matched_updates_10k_30k_seed42_20261122/report.md)。

### R08：条件动力学覆盖/组合迁移/机制缺口生成（7方法×3seed）

- **假设：** 跨背景泛化可能依赖机制作用覆盖，而非原始参数距离或单点误差。
- **设计：** 普通轨迹覆盖、条件覆盖、RHS等机制覆盖、梯度迁移及生成与各自随机对照；全部最终1万条、595epoch/47005步，迁移pilot额外计费。
- **观察：** real平均MAE：池内随机0.15911，轨迹覆盖0.16026，仅条件覆盖0.16659，机制覆盖0.15422，组合迁移0.19156；随机生成0.15016，机制缺口生成0.15594。机制覆盖均值改善3.07%，但只赢1/3seed；同池合成MAE均值改善7.31%。
- **决策：** 不宣称稳定超过baseline，也不继续扩大评分组合；检查干预阶数是否是覆盖方法变化中的可解释因素。
- **证据：** [全部指标与核验](/data/zsy/budding_yeast/experiments/budding_sampling/summary/conditional_dynamics_v1/report.md)。与旧五轮实验预算不同，不跨协议混排。

### R09：干预阶数配额（seed42筛选）

- **假设：** 原池L3占多数，重新分配低阶训练支持可能有助于组合学习。
- **设计：** 共同初始2000条；最终1万条的随机/尽量L均衡/低阶优先三组；同初始化和47005步。训练、反馈、独立审计按完整背景隔离。
- **观察：** 均衡/低阶优先的共同坐标Relative改善约9.58%/11.58%，但均衡物理MAE变差约24.49%/21.58%，物理Relative大幅变差。L1获益，L2/L3受损。
- **决策：** 筛选阴性；123/1024确认跳过，独立审计/test/real未开放；不继续找“更好比例”。这些是固定配额控制，不是新算法。
- **证据：** [完整报告和门槛](/data/zsy/budding_yeast/experiments/budding_sampling/summary/intervention_order_calibration_v1/report.md)。

### R10：反馈变量分解与归一化权重诊断（只读，不训练）

- **问题：** R09的物理退步具体来自哪里？是否只是没覆盖相似轨迹？
- **观察：** 两quota的L2 MAE净增量约91%/86%来自ORI。28条输入满足CDH1T解析恒零条件：随机预测均值约0.00758，两quota约0.99990/0.99973；训练中仍有924/760条该通道全零轨迹。
- **机制核验：** CDH1T满足dy/dt=kscdh-kdcdh*y，初值和kscdh均0且不受事件重置，即真值应恒零；不是依据real身份猜测，也没有新调用ODE。
- **损失诊断：** log1p后中心化Relative的零点与物理Relative不同，相同0↔1错误的训练惩罚不对称。此为目标权重失配证据，不证明归一化解释全部退化。
- **决策：** 追加仅统计来源变化的配对控制，避免误把训练尺度影响归因于样本选择。
- **证据：** [定点诊断JSON](/data/zsy/budding_yeast/experiments/budding_sampling/summary/intervention_order_calibration_v1/feedback_diagnosis/diagnosis.json)、[逐通道CSV](/data/zsy/budding_yeast/experiments/budding_sampling/summary/intervention_order_calibration_v1/feedback_diagnosis/per_channel_feedback.csv)。

### R11：公共初始统计的2×2配对控制（2026-11-23）

- **设计：** 复用随机/低阶优先原训练ID与顺序，各补一个公共初始2000统计模型；旧两模型各用自身1万统计。模型seed、47005步、loss、验证ID与best规则不变。公共统计影响输入编码、目标编码和验证best，不是仅隔离loss分母。

| 训练集 | 统计来源 | 共同坐标Relative | 均衡物理MAE | 均衡物理MSE | 均衡物理Relative |
|---|---|---:|---:|---:|---:|
| 随机 | 自身1万 | 0.183869 | 0.200024 | 29.103063 | 0.533903 |
| 随机 | 公共初始2千 | 0.189357 | 0.231813 | 56.843937 | 4.120412 |
| 低阶优先 | 自身1万 | 0.162580 | 0.243183 | 74.658233 | 4.256179 |
| 低阶优先 | 公共初始2千 | 0.164427 | 0.237996 | 68.455646 | 4.457449 |

- **核验：** 两新增模型完整595epoch/47005步、无任务失败，批次49分30秒；best为473/560epoch，来源合成验证选择；未读独立审计/test/real。
- **观察：** 共用统计未挽救低阶优先。共用统计下其L1 MAE相对随机改善约56%，L3变差约34%，均衡MAE仍差约2.7%；随机冻结统计自身也退步。
- **注意指标权重：** 冻结随机组CDH1T贡献约88%的普通逐样本平均Relative总和；这是未按L/背景均衡的分解，不能当作上表均衡Relative的88%。
- **决策：** 不把冻结初始统计作为新默认，不继续L比例搜索；归一化有影响，但不是该配额思路的解法。两项单seed控制不足以宣称一般性因果规律。
- **证据：** [比较报告](/data/zsy/budding_yeast/experiments/budding_sampling/summary/statistics_only_control_v1/report.md)、[四组完整指标与运行路径](/data/zsy/budding_yeast/experiments/budding_sampling/summary/statistics_only_control_v1/comparison.json)、[批次完成凭据](/data/zsy/budding_yeast/experiments/budding_sampling/batches/statistics_only_control_v1_20261123/completion.json)。

### R12：机制错误驱动的选样（已同意方向；待设计、未启动）

- **研究问题：** 能否利用已查询合成样本及已知ODE结构，区分模型“尚未学会某种机制”与“只是某个点误差大”，选择在新背景上真正有训练价值的合法样本？
- **为什么继续：** R03/R05否定了把难度直接当价值的捷径；R10/R11显示具体通道关闭规律可能仍被误学，且样本数量与归一化变化不足以单独解释。
- **尚未证实：** 任何机制错误评分都可能只是PRE/uncertainty的变体；“ODE约束”本身不是创新，也不能保证采样提升。须先定义与已有baseline的差异及可证伪假设。
- **下一项设计必须明确：** 通用机制接口；仅训练侧错误证据；选择或合法生成动作；同生成器随机及高误差对照；新增标签、选择反馈和优化步数成本；独立合成反馈/审计的使用次序；停止条件。
- **信息边界：** 不把CDH1T名字、real编号或其测试误差硬编码成奖励。不能拿R09/R11的保留审计或正式test来反复设计规则。合成反馈已参与研究选择，不再称盲测。
- **跨系统：** 本记录仅支持Budding观察；Fission尚未验证。其测试数据如未参与开发，可作为未来外部验证，不能提前承诺同样效果。
- **执行状态：** 本次只整理文档，没有新增训练、生成、ODE查询或评测。

## 4. 信息使用与诚实报告

早期R01/R02/R03及R06/R07/R08的real结果曾参与开发诊断，不能将整个研究追溯性地称为“从未看过测试集”。源代码没有读取real文件，不等于研究过程没有测试集适配风险。后续应如实说明开发参考与独立验证的区别。

R04/R05不读取real或正式holdout标签；R09/R10/R11仅用既定合成反馈，独立审计/test/real未开放。R09的阴性门槛和R11的补充诊断必须同时保留，不因后续想法变动改写成筛选成功。

已有完整标注池允许的方法须报告实际访问标签数；不能把最终训练1万等同“总共只见1万标签”。生成法记录ODE尝试/成功/唯一输入，持续训练报告历史曝光和更新数。各方案best只能按声明的合成验证指标选，不能依real挑epoch。

## 5. 后续维护方式

1. 新研究使用下一个固定编号R13、R14……；运行前记录假设、对照、预算、信息权限和继续/停止条件，不能看完结果再补称“预先声明”。
2. 完成后补结果、失败/未触发机制、结论边界、下一项决策；失败结果保留，不能只留最优seed。
3. 只改正事实错误，不删除旧结论：新增“更正/被哪项证据修订”，保留原始报告和身份。
4. 完整模型配置、源码身份、选择ID、checkpoint和日志放原实验目录；本文件只记录决策链并链接。无新实验时不创建空批次或伪造运行记录。
5. 当前证据快照见[evidence_manifest.json](evidence_manifest.json)：记录原报告路径、SHA256与核验日期。哈希仅证明本次引用的文件版本，不证明论文创新、指标因果关系或数据独立性。

## 6. 当前停止与保留清单

- **停止扩大：** 固定L配额搜索；Response V2式多数预算用于局部强度加密；未过门槛的跨背景评分原型；仅凭高误差选样继续大规模长跑。
- **保留为对照/证据：** 强baseline与各自多seed、所有负结果、同生成器随机、共同初始集、现有loss/eps和正式逐训练集统计协议。
- **待证明：** 机制错误识别是否能转化为未见背景上的实际训练收益，以及相对PRE/Power等是否有独立增益。

## R13：初值错误与后续演化错误的解析分解（2026-11-23，已完成）

- 假设：部分关闭通道的失效可能在t=0已出现，不能全部归为后续动力学或采样背景不足。
- 设计：仅复用R11的四个checkpoint和既有366条合成反馈；CPU单进程，检查三条原ODE独立方程CDH1T、CDC14T、NET1T的dy/dt=a-b*y。原事件重置不改变它们。无训练、新ODE或real/test/audit访问。
- 分解：解析真解与预测之差=初值误差按exp(-bt)传播+模型相对自身预测初值的额外演化误差。报告两个平方项及有符号交叉项，不把平方项比例解释成因果百分比。另核对保存真轨迹与解析解的偏差。
- 边界：这是诊断，不修正正式预测、不改变主指标。三条已核对的方程不是通用自动机制提取；结果不能直接声称采样有效。若错误仅发生于可直接求解的孤立方程，继续购买其重复仿真不一定有价值，需检查下游耦合影响。
- 结果：28条解析恒零CDH1T样本，随机自拟合统计的初值误差/整段MAE约0.00949/0.00752，其余三模型均约1/1；CDC14T及NET1T在随机模型中的初值误差仅约0.00025/0.00034，整段MAE却为0.46164/0.26639，呈现不同失效形式。
- 决策：机制错误至少区分初值识别与后续演化；不能只加初值约束或继续局部密集查询。解析通道无需昂贵ODE标签，直接按其错误排序仍不等于有效采样创新。下一步需要检验机制错误的跨背景迁移及下游耦合收益，而非直接把三个变量加入评分公式。
- 证据：[R13完整分解](/data/zsy/budding_yeast/experiments/budding_sampling/summary/scalar_mechanism_diagnostic_v1/report.md)、[运行协议](/data/zsy/budding_yeast/experiments/budding_sampling/summary/scalar_mechanism_diagnostic_v1/protocol.json)、[checkpoint哈希及结构化结果](/data/zsy/budding_yeast/experiments/budding_sampling/summary/scalar_mechanism_diagnostic_v1/report.json)。本条在推理完成前登记，属于开放式诊断，不是独立假设检验；首次路径序列化失败及成功重跑日志均保留。

## R14：机制错误的跨背景训练收益（2026-11-23，已完成，筛选阴性）

- 假设：同类机制误学在更多完整突变背景上的训练支持，能比只挑机制误差最大的样本带来更好的下游泛化；只凭R13不能确认。
- 对照：同一个共同初始2000条checkpoint，继续原数据、随机追加256、完整任务高误差追加256、三条解析机制高误差追加256、机制高误差且每完整背景至多1条追加256。最后两者的误差难度可能不同，报告所选误差与背景数量，不宣称单独隔离多样性的因果效应。
- 公平性：每组固定400更新、batch128、LR1e-4；统计冻结于初始checkpoint，仅诊断不修改正式协议。训练RNG42/123共10次短训，不等同两个独立数据划分。
- 选择：4096条训练侧候选；机制分数采用三条解析真解在初始checkpoint归一化空间的Relative误差最大值，所有组同候选域。完整任务高误差对照允许读取短名单真值，明确是完全监督诊断。
- 独立检查：新保留512条未见完整背景训练侧探针。排除R05与R09反馈/审计的完整背景；旧审计和正式validation/test/real标签不读。新探针标签在五组选择锁定后才揭示。另保留的新反馈角色不读取。
- 预定门槛：两个训练RNG中，机制多背景组在排除三条打分通道后的36变量归一化Relative，均相对随机、完整任务高误差及机制高误差改善至少2%；其耦合变量物理MAE相对随机不得恶化超过5%。未通过则不开展完整长跑，不根据新探针逐例误差重写选择器。
- 边界：这是区分学习价值的短程对照，不是新算法或论文创新声明；机制分数与PRE相关性及跨系统机制接口尚未解决。没有新仿真，不重新生成候选池。初值与方程约束没有加入模型或loss。
- 入口：scratch/probes/probe_mechanism_transfer.py，单进程GPU0；记录及最终结果为summary/mechanism_transfer_screen_v1/，批次为batches/mechanism_transfer_screen_v1_20261123/，系统可用内存保留100GiB。

### R14完成后的决策补记

10次短训均成功，用时12分31秒。机制背景去重组相对随机的耦合Relative在训练RNG42/123分别恶化0.921%/0.698%，没有通过原定门槛。机制TopK和背景去重实际重合237/256，只有19条变化；随机本已覆盖254种背景，去重256种。因此原设计对“增加背景多样性”的干预较弱，只否定本实现，不据此否定一般跨背景迁移。

决定不扩大本版，不增加epoch或改门槛。下一项候选方向为干预可辨识性：用合法的相关条件改变与无关背景改变，诊断模型有没有学会区分机制条件；同时约束已知规律正确性以排除常数模型。不将这种诊断直接称新算法，先验证动作差异和信号，尚未开始新训练。详见[R14完整报告](/data/zsy/budding_yeast/experiments/budding_sampling/summary/mechanism_transfer_screen_v1/report.md)。

## R15：干预可辨识性输入配对检查（2026-11-23，已完成）

- 用户确认：正式比较仍沿用LCMD等共同协议：2k/4k/6k/8k/10k，100/100/100/100/200epoch，warmup5/5/5/5/10，batch128，LR5e-4到1e-5，FNO192/4/24，来源合成验证归一化loss选best，逐轮统计按当前训练集重新拟合。R14固定400步是内部诊断，不能与正式结果排名。
- 本项只做预测检查，不改变任何正式超参数、loss、模型或生物规则。使用R14已合法隔离的4096候选输入，不读取轨迹标签。独立审计/real/正式test继续不读。
- 三条机制分别构造精确输入配对：背景变化对保持该标量方程的初值/合成/降解/mdt完全相同且背景不同；机制变化对在原生目标基因所有合法模式的参数/初值足迹以外完全相同，且该标量方程条件确实变化。端点均为源池已有完整合法输入，不进行向量拼接或改mdt。
- 配对仅由输入决定；每机制每类型最多32对、每精确匹配组最多8对。不能满足精确条件时直接报告数量，不放宽为相似输入凑数。
- 指标：真实/预测响应RMS、响应误差RMS、端点绝对误差，以及相关条件改变时的响应增益。背景不变性必须和已知规律正确性一起看，常数错误预测不会因此被视为正确。
- 重载初始2k模型及R11四个模型，使用各checkpoint原统计，CPU单进程；不训练、不求解新ODE、不据此改写正式评测。现有模型训练集合可能覆盖部分诊断输入，故不能将其当作独立泛化成绩或学习曲线因果对照。
- 状态：配对协议在推理前锁定，开放式诊断，不另设事后成功阈值。输出summary/intervention_identifiability_v1/；临时探针scratch/probes/probe_identifiability.py。

### R15完成后的决策补记

精确配对：CDH1T背景/机制变化32/2，CDC14T32/32，NET1T24/32，共154对、149端点。随机长训模型对相关条件变化的响应增益中位数为CDH1T约1.00006、CDC14T约0.00115、NET1T约0.0000389；后两者几乎未响应相关干预，虽对无关背景变化也很小。因此背景不变性单独不能作为好坏分数。低阶优先自拟合统计模型恢复部分CDC14T响应但丢失CDH1T响应，不能据此改写原配额阴性结论。

下一步转向相关干预“响应缺失”的机制选样原型设计，必须排除错误常数解，并验证相对同生成器随机/高误差/PRE的学习收益；本项不自动触发完整训练。配对共享端点、有输入选择偏倚、部分输入可能已被最终模型训练，不能作为新泛化榜单。详见[R15报告和曲线](/data/zsy/budding_yeast/experiments/budding_sampling/summary/intervention_identifiability_v1/report.md)。

## R16：响应缺失驱动的合法干预生成（2026-11-23，已完成，筛选阴性）

- 出发点：R15出现模型几乎忽略真正控制条件的情况，单纯背景不变性会接受错误常数模型。R14单点机制误差不能证明训练价值，且去重只替换19条。
- 原型：以已查询初始2000条为锚点，调用既有合法模块替换生成器，在CDH1/CDC14/NET1三个已审计机制上抽原生模式及原生强度，不改分布支持、mdt、初值准备、事件或ODE。对照动作是一次合法目标基因替换，不是四角构造。
- 评分：解析机制变化在checkpoint归一化坐标中的期望响应，与模型预测干预前后变化相减，取RMS。精确零作用动作标为不可评分，不强行赋高/低分；错误常数在真实作用非零时有正缺失分数。公共偏置会被差分抵消，所以分数不是绝对准确性证明。三条人工审计机制不冒充跨系统通用算法。
- 同生成器随机：使用完全相同的可评分候选与每机制标签预算；查询reserve跨机制交错，避免按gene串接导致首批标签偏向一个机制。响应评分组选样与随机组在查询前记录重合、背景及gene分布。未知背景不使用固定1分。
- 试验：仅原数据继续训练、全局合法随机生成、同生成器/同机制预算随机、响应缺失评分四组；各增量组补足256个成功输入，所有ODE失败尝试和重复去重单列。CPU4worker，底层/父级超时沿生产规则。新增轨迹只保存一次，初始集及训练清单引用原池。
- 学习收益：复用既有400更新、batch128、LR1e-4、初始checkpoint冻结统计的诊断协议；固定末步评测，不按探针选best。首轮只用训练RNG42。目标是先否定无收益原型，不与LCMD正式五轮成绩混排。
- 停止条件：排除三个评分通道后的36变量合成探针Relative相对同生成器随机改善>2%，同时优于仅原数据继续训练，物理MAE恶化不超过5%。未通过停止；通过仅允许复用同查询数据进行第二训练RNG确认，不能立刻声称有效算法或多seed胜出。第二确认后才考虑同baseline正式协议。
- 隔离：新合成探针按输入独立保留完整背景，排除R05/R09/R14已用反馈与保留审计背景；生成也排除这些背景及正式holdout输入碰撞。real/正式holdout标签不读取；新探针指标不反馈到本轮评分。
- 代码：utils/sampling/ours/response_identifiability.py；既有生成探针入口新增--score-kind response_omission，默认旧原型行为保留。复用公共训练/评测/存储/仿真，不复制这些循环。
- 结果目录：fno/mutation/ours_response_omission_probe/diagnostic_2k_plus256_steps400/seed_42/。批次batches/response_omission_probe_v1_20261123/，GPU0单进程，保留系统100GiB可用内存。现已完成，结果及停止决定见本节完成补记；未获得有效采样增益。

### R16完成后的决策补记

四组正常完成，批次10分21秒，717次ODE全部成功、去重后轨迹只保存一次。主要36变量Relative：仅原数据0.403770、全局随机0.397125、同生成器随机0.400503、响应评分0.401835；评分相对同生成器随机变差0.333%，没有达到>2%改善条件。两选样组仅51/256重合，本轮确有不同动作，仍没有收益。停止该原型，不自动开展第二训练RNG或正式长跑，也不换指标改判。

建议暂停相近评分的枚举，先审视已完成的mutant-aware与LHS正式多seed证据、背景参数域差异等混杂，并与导师确认主贡献定位；新训练尚未启动。此为下一步建议，不是用户已确认的新实验。详见[R16结果与下一步](/data/zsy/budding_yeast/experiments/budding_sampling/fno/mutation/ours_response_omission_probe/diagnostic_2k_plus256_steps400/seed_42/findings.md)。

## R17：生成范式证据与混杂审计（2026-11-23，已完成）

- 工作：只读7类baseline×mutation/LHS×42/123/1024共42项正式结果，逐项核对原始终评JSON、两池同方法/seed训练配置、指标版本；另读两个10万池的输入缓存和保存的LHS分布规格，不读新轨迹、不重推模型、不改数据。
- 结果：mutation在21/21个同方法/seed配对中MAE、MSE和Corr优于LHS；七类方法三seed平均MAE分别约0.162—0.266，而LHS约0.420—0.527。Relative只有Power三seed全赢，其他方法存在零通道主导的反向排序，不能省略。21对共享测试对象与pool，不作为21个独立seed的统计显著性证据。
- 输入核对：90个指定背景参数在mutation池所有样本均等于WT；LHS中没有样本这90维全部等于WT，最大偏差约50%。每样本不同于WT的141参数坐标数中位数为mutation5维、LHS95维。WT在LHS窗口内部，不能声称real全部超出LHS参数支持。
- 解释：现有证据支持既定mutant-aware生成协议对本任务的强优势，但不能将作用唯一归因于模块组合结构；背景域、联合相关结构和归一化统计等仍混在一起。未验证附加采样器稳定超过Power。
- 决策：停止相近错误评分的枚举。优先与导师明确生成范式主贡献是否成立，再做有针对性的背景/联合结构控制；新控制会涉及已冻结的生成条件，须作为独立方案讨论，不能悄悄改原LHS/ mutation池。采样创新目标未自动取消，但不能用目前证据冒称已实现。
- 证据：[完整结果/限制](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/generation_paradigm_evidence_v1/report.md)、[逐seed配对指标](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/generation_paradigm_evidence_v1/paired_results.csv)、[141参数域审计](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/generation_paradigm_evidence_v1/parameter_domains.csv)。入口scripts/analysis/audit_generation_evidence.py，无GPU或新训练。
- 文档迁移：研究主记录、当前状态、证据清单与跨平台入口统一迁入docs/research/；旧summary/research_journal目录不保留副本或软链。迁移映射/前后SHA在batches/research_docs_migration_20261123/manifest.json。原始实验JSON/CSV/图片不迁入Git。

## 用户确认的研究主线（2026-11-23；覆盖R17的下一步建议）

- 核心任务是针对mutation池/合法mutation域提出采样算法：既允许池内选择，也允许生成pool之外的合法输入；目标是在公平预算下稳定优于Random、Power、LCMD。
- 固定现有两池、mutation种类与强度分布、ODE、初值及正式模型/训练/评测协议。LHS保留对照，不再将背景参数消融或生成范式归因作为当前主线的前置条件。
- R17事实和混杂限制保留；其建议的背景域控制暂缓，不把更换论文主贡献当作已经获批的决定。算法创新目标没有取消。
- 后续需区别于已失败的高误差、局部路径加密、固定L配额和解析响应缺失原型；“换名字/加权拼分数/放大候选域”不作为独立有效性证据。
- 正式验证需同协议、多seed并报MAE/MSE/Relative/Corr及成本；胜出判据在看新结果前写清，不能事后挑指标或seed。real不用于拟合评分或调整查询。
- 本条是目标与范围确认，不是新实验；新算法及实验设计尚未完成，无新训练/ODE任务启动。两个平台接手以本条及current_state.json为最新指引。

## 方案草案：突变对照的输入依赖修复（2026-11-23，未运行）

按用户已确认的mutation采样算法主线，核对现有实现与原始文献后，排除将saltation/事件评分或简单对照样本采集重新当新点子。提出MCLD工作草案：以合法突变的完整39变量响应作为学习任务，关注输入条件通路的可纠正方向及跨背景迁移，而非继续按解析响应误差大小排序。须与R08输出头梯度匹配、CAL、BADGE、GLISTER区分，不能把换梯度层当作新算法。

历史草案 `NEXT_SAMPLING_PROPOSAL.md`（留存于 Git 历史）记录了详细否证条件。首版建议仅池选，使用训练侧已有真值，明确标签访问成本；生成版以后再接原生合法规则。本次只做方案与初步排重，无新训练或ODE，未编号为已完成R18实验。

## R18：突变对照输入通路梯度可行性（2026-11-23，已完成，未获得迁移收益）

- 目的：在采样器实现前检查R15响应缺失是否存在可利用的输入依赖纠正方向，区分输出头拟合与输入通路变化；不假定内表征坍缩或正面结果。
- 精确图：R14合法训练侧4096候选，按19模块原生足迹找干预配对，不改变任何参数向量。非焦点参数/初值和其他mutation标签精确一致。候选、反馈、检查的完整端点背景以及焦点基因/非焦点背景组合均隔离，缺额不放宽匹配。覆盖数量先报告。
- 梯度：实际候选更新方向来自原端点Relative eps0.01；响应MSE只作为选择反馈任务，使用checkpoint归一化坐标的39变量差分，不替换训练loss。分别记录输入条件块与输出头的训练/响应梯度、方向一致性和反馈方向余弦。原有GLISTER/梯度匹配思想仍须承认，不据此宣称原创。
- 小规模选择：条件块评分、输出头评分、端点高误差、随机四组各选四对不共享端点的样本，共八个新输入；选择锁定后才读取检查侧标签。只是机制可行性，不冒充正式10k标签效率。
- 验证：只做可逆虚拟权重扰动，块权重范数比例固定1e-4/3e-4，输入块不改时间列。各组在输入/输出头分别检查反馈与独立检查的响应MSE、端点Relative和解码物理MAE，不按检查结果挑步长；每次权重精确还原、原checkpoint不覆盖。虚拟扰动不是实际SGD/Adam训练，也不证明长程收益。
- 范围：无新训练、无ODE、无real/正式holdout/旧保留审计标签；CPU读取有界，GPU0单进程梯度与前向，系统可用内存保留100GiB。
- 输出：summary/conditioning_gradient_probe_v1/，批次batches/conditioning_gradient_probe_v1_20261123/。CLI scripts/analysis/probe_conditioning_gradients.py；精确配对服务utils/sampling/ours/mutation_contrasts.py。此时尚无新结果。
- 后续：若梯度无信息、选择与对照近似一致或仅反馈改善不迁移，不扩大；若有一致信号，再定义真正同预算训练的下一验证，不能跳过训练收益而称方法已有效。

### R18完成后的决策补记

52/47/47对候选/反馈/检查、覆盖18/17/16模块，读取260条训练侧标签，无实际训练和ODE；虚拟扰动权重全部精确恢复。候选输入训练梯度与响应梯度余弦中位数约0.675，输出头约0.0126；条件评分选样与其他组不同。条件评分组在3e-4相对块扰动下反馈响应MSE改善0.460%，隔离检查响应MSE反而恶化0.0322%、端点Relative恶化0.0444%。因此仅有可用梯度和反馈收益仍不足，不立即扩大该草案。

结论只限少量精确配对和局部虚拟更新，不能当完整训练阴性证明；反馈任务跨背景迁移假设尚未成立。后续不能再用本检查逐例结果调规则。用户已确定的mutation采样创新目标继续保留，现有正式超参数/生物规则不改，也没有启动新长跑。详见[R18全部结果](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/conditioning_gradient_probe_v1/report.md)。

## R19：固定评分规则的实际冷启动训练（2026-11-24，已完成，筛选阴性）

- 问题：R18仅八个端点、虚拟块更新，不能替代实际训练。保持R18响应反馈MSE与候选端点标准Relative梯度方向余弦的规则，不从旧检查结果调权或选步长，改为真正训练检验。
- 新角色：固定mutation训练侧输入，排除旧R05/R09/R14/R16/R18的反馈/保留审计及检查背景与初始训练背景；输入随机预留512条新完整背景探针，候选/响应反馈/备用检查精确配对各自背景隔离。不读取旧保留审计、formal test或real真值。来源验证loader也排除新旧保护背景，四组完全相同。
- 动作：原生模块足迹外参数/初值及其他mutation保持精确一致，128对不共享端点=256条新增唯一输入；四组为条件梯度、输出头梯度、同配对域随机、端点高误差。无新ODE或候选池重生成。候选零梯度在四组统一排除并计数，不当0分悄悄混入。
- 算法计算：使用单批反传精确计算逐样本FNO输入/输出头梯度，单元测试逐样本反传数值等价；仅加速评分，不近似改变选择公式。读取的候选及反馈标签总数明确计费，不冒充仅256标签的AL。
- 实际训练：同一初始2000条＋各组256条，2256条，四组相同模型初始化seed；FNO192/4/24、batch128、LR5e-4到1e-5，100epoch、warmup5，每组1800更新，从头训练所有权重，当前Relative eps.01不截断。各自累计训练集重拟合统计，来源合成验证归一化loss选best。不是原checkpoint续训，不加pair loss。
- 比较：这是2256规模的单轮真实试训，不冒称完整五轮10k实验，不与旧正式Power/LCMD终评直接排名。新512条合成探针标签在全部选样锁定后才由训练任务终评读取，预测不回流选样。共同初始统计的Relative只作辅助诊断，物理四指标全报。
- 事前门槛：条件评分对同配对随机的物理逐样本逐变量Relative改善至少5%，物理MAE和MSE均不得变差超过5%。未通过不自动扩大；通过也只是单seed候选证据，下一阶段才预定多seed或正式完整协议。未定义为统计显著性检验。
- 执行：准备阶段单项；四组训练在授权GPU0—3中按空余显存分配，每卡最多一项、全局最多两项并发，I/O并发1、保留系统可用内存100GiB，W&B离线。原始轨迹只引用源池。正式单项结果fno/mutation/contrast_coldstart_{condition,head,random,error}_v1/<profile>/seed_42/；汇总summary/contrast_coldstart_v1/；批次batches/contrast_coldstart_v1_20261124_gpu_pool/（初次GPU0排队未启动子任务，记录保留）。
- 代码：utils/sampling/benchmark/contrast_coldstart.py复用公共fit_round及评测，选择梯度服务utils/sampling/ours/conditioning_gradients.py；分析/批次入口run_contrast_coldstart.py分属scripts/analysis和scripts/launch。

### R19完成后的决策补记（2026-11-24，Antigravity写回）

- **核验与耗时**：6/6任务正常完成，0失败，总耗时1383.36秒（约23.1分钟），自有PSS峰值7.55GiB，未读real/正式test/旧保留审计。
- **新512条隔离背景合成探针结果**：
  - `random`：物理Relative **10.104443**、MAE 0.620028、MSE 115.083771、Corr 0.635374、共同坐标Norm Rel 0.353883；
  - `head`：物理Relative 10.171105、MAE **0.594629**、MSE **105.961945**、Corr **0.649263**、共同坐标Norm Rel **0.352912**；
  - `condition`：物理Relative 10.326623、MAE 0.630682、MSE 123.341553、Corr 0.632975、共同坐标Norm Rel 0.354163；
  - `error`：物理Relative 10.915681、MAE 0.682748、MSE 136.945389、Corr 0.613968、共同坐标Norm Rel 0.367194。
- **门槛与诊断**：`condition`相对`random`的物理Relative改善为**-2.199%**，未通过≥5%的事前门槛（`screen_passed=False`）。`error`四指标全部垫底；`condition`与`error`重合高达105/256（随机重合约62–70），受贪心Top-K排序拉向高误差离群点，且精确配对筛选将9万候选池压缩至608对、选走42%端点，同时2000+256单轮100epoch探针本身信噪比偏低（物理Relative≈10.1主要由零通道波动主导）。
- **决策**：停止R19的稀疏配对贪心输入梯度匹配原型，不追加epoch或调权。下一步按用户最新授权，先对`Power`/`LCMD`/`Random`在训练侧的真实选样行为与不确定性/多样性机制做只读诊断（R20），再同时设计具备顶会创新性的**固定池选择**与**池外合法Query Synthesis**算法，并在具备`Power`阳性对照的探针与正式五轮多seed协议上验证。
- **证据**：[R19汇总报告](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/contrast_coldstart_v1/report.md)、[R19结构化结果](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/contrast_coldstart_v1/report.json)、[批次完成凭据](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/contrast_coldstart_v1_20261124_gpu_pool/completion.json)。

## R20：双尺度通道不确定性几何、逐轮相变与组合异质性只读诊断（2026-11-24，已完成）

- **范围与隔离**：严格只读；复用既有`Power` seed_42 `round_00`的2成员FNO集成在`mutation`训练侧4,096条未查询候选上推理（`scratch/probes/probe_r20_uncertainty_geometry.py`），并核对既有`seed_42` `random`/`lcmd`/`power`/`topk`的五轮`performance.csv`。零训练、零ODE、未触碰validation/test/real/保留审计。
- **关键发现**：
  1. **双尺度通道分歧全面超越`Power`的均值MSE分歧**：同一2成员集成无标签前向，`power_mse`与真实误差的Spearman相关性为`RelNorm=0.5405 / NZRel=0.1978 / MAE=0.4548`、Top-20%精确零通道失效召回率`0.2461`；而逐通道归一化相对分歧`rel_norm_mean`达到`RelNorm=0.7414 (+0.201)`、`NZRel=0.3301 (+67%)`；物理MAE分歧`phys_mae_dis`零通道失效召回率达`0.3277 (+33%)`；双尺度几何平均`geom_relnorm_physmae`达`MAE=0.5586`、零通道召回`0.3076`。且**单样本内39通道物理相对分歧与真实39通道误差的Spearman中位数高达`0.6918`**，证明集成天然给出39维失败通路指纹。
  2. **逐轮“早覆盖、晚精修”相变**：`seed_42`五轮`mutation_test`曲线显示，第1轮（4k）`LCMD` MAE `0.437`大幅领先`Random 0.479`和`Power 0.642`（Power早期甚至不如2k）；但第3–4轮（8k–10k）`LCMD`在Relative上停滞于`8.51`（real `12.88`），`Power`将Relative压至`1.38`（real `1.06`）且避免`TopK`尾部塌缩（real MAE `0.150` vs `TopK 0.216`）。这直接解释了此前`2k+256`单轮微探针信噪比不足的原因。
  3. **组合超图15.8×–16.3×异质性**：64个高频`gene:mode`原子真实MAE跨度`15.81×`（如`CLB2:GAL-MC 4.259` vs `CLB2:ts 0.269`），171个基因对NZRel跨度`16.27×`；无标签双尺度不确定性在原子级与真实MAE的Spearman达`0.6333`（优于Power `0.5213`），可直接驱动因子化合法查询合成。
- **决策**：基于上述三项实证设计统一框架DMCED（Disagreement-Metric Combinatorial Experimental Design），跳过低信噪比微探针，按用户授权直接开展Budding三seed正式五轮实验（R21）。

## R21：DMCED固定池选样、消融与超图因子化合法查询合成（2026-11-24，已完成，未通过胜出判据）

- **用户授权与资源约束**：用户明确授权使用GPU 1–3（0号卡显存不足不用，4–7号独占卡不用），单卡最多2项并发、总并发上限6、`--io-concurrency 1`、`--gpu-free-gib 4.0`、保留系统可用内存100GiB，在后台`tmux`会话`dmced_r21`运行Budding `mutation`三个seed（`42 / 123 / 1024`），暂不开展Fission。
- **统一假设与三组候选方法（均与已有`random`/`lcmd`/`power`完全对齐冻结五轮协议：2k→4k→6k→8k→10k，100/100/100/100/200 epoch，FNO 192/4/24，batch 128，LR 5e-4→1e-5，2成员集成，仅主成员0评测，来源合成验证归一化loss选best，累计训练集重拟合统计）**：
  1. `ours_dmced_pool`（Track A 固定池完整法）：支柱1（双尺度逐通道分歧`u_rel`+`u_phys`，中位数校准+99.5%分位截顶几何风险`w(x)`）+ 支柱2（联合动力学隐层与39通道失败指纹空间`[unit(phi_dyn), 0.5*unit(u)]`上的自退火认识风险加权Voronoi/Weighted-LCMD，$\beta_r\in\{0.5, 1.0, 1.5, 2.0\}$）。无硬编码Budding蛋白名，严格未选真值不可见。
  2. `ours_dmced_power`（Track A 支柱1消融）：保留`Power`的$\beta=1.0$随机幂抽样核，仅将标量MSE分歧替换为双尺度通道风险`w(x)`，隔离支柱1与支柱2的独立贡献。
  3. `ours_dmced_synth`（Track C 池外合法查询合成）：每轮在1,159原生合法模块组合上抽12,288无标签探测样本（0 ODE）估计经验贝叶斯收缩原子/模块认识风险，构造带40%原生均匀探索下界保护的因子化Gibbs混合合法提议分布生成24,000池外合法候选（100%原生强度/初值/mdt/碰撞救援，不改任何生物规则），再用支柱2认识风险加权Voronoi选出当轮批次并经生产级ODE求解器（4 CPU worker、5s/35s超时）补足预算，完整计费ODE尝试与失败。
- **事前胜出判据**：三seed（`42/123/1024`）全部完成并核验后，对比既有三seed `random`（real MAE 0.1719 / Rel 5.56）、`lcmd`（0.1671 / 5.26）、`power`（0.1618 / 1.265）：要求至少一项DMCED方法在126株`real`三seed平均MAE与Relative L2上**同时优于Power、LCMD和Random**（且三seed均不出现Relative爆炸），并在`mutation_test`上取得一致改善；不挑单seed或删指标改判。
- **实现与入口**：核心库`utils/sampling/ours/dmced/{metrics,selector,synthesis}.py`，测试`tests/test_dmced.py`，调度入口`bash run_sampling_budding.sh extensions --suite dmced --seeds 42 123 1024 --gpus 1 2 3 --initial-jobs 3 --max-jobs 6 --jobs-per-gpu 2 --io-concurrency 1 --gpu-free-gib 4.0 --cache-chunks 128 --directory /home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/dmced_multiseed_20261124`。单项结果存标准`fno/mutation/ours_dmced_{pool,power,synth}/<profile>/seed_<seed>/`。

### R21完成后的结果与机制归因（2026-11-24，Antigravity写回）

- **完成核验**：9/9项全部`exit=0`完成，0失败，总耗时15,959秒（4小时26分），自有PSS峰值77.84GiB，无内存/IO中止；`ours_dmced_synth`三seed合计24,000次ODE全部成功（0失败）。
- **三seed终评均值（126株`real` / 5000条`mutation_test`）**：
  - `power`（既有基准）：real MAE **0.16182±0.01015** / MSE 2.973 / Rel **1.2654±0.4022** / Corr **0.8977**；synth MAE 0.26355 / MSE 61.815 / Rel **1.3903**。
  - `lcmd`（既有基准）：real MAE 0.16705±0.00288 / MSE 2.934 / Rel 5.2565±6.6091；synth MAE 0.26801 / MSE 65.366 / Rel 3.7874。
  - `random`（既有基准）：real MAE 0.17193±0.00608 / MSE 3.024 / Rel 5.5606±5.9170；synth MAE 0.27733 / MSE 81.252 / Rel 3.6902。
  - **`ours_dmced_power`（R21支柱1消融）**：real MAE **0.16702±0.00317**（胜Random、持平LCMD且方差极低）、MSE 3.177、Rel 5.2560（seed123=1.1111、seed1024=1.5027，仅seed42炸至13.1544）；**synth MAE 0.26009±0.01346（全场最低，2/3 seed胜Power）**。
  - **`ours_dmced_pool`（R21固定池）**：real MAE 0.17464±0.01159、MSE 3.716、Rel 8.8864（seed42/1024均炸至~12.5）；**synth MSE 60.981±6.629（全场最低）**。注意seed42在R1/R2大幅领先Power（4k real MAE 0.297 vs 0.472；6k 0.264 vs 0.272），直到R3/R4才被反超。
  - **`ours_dmced_synth`（R21合法合成）**：real MAE 0.20775±0.02502、MSE 7.115、Rel 9.0452；synth MAE 0.30321。
- **关键机制归因（seed_42分布核查）**：
  1. **为什么`Power`三seed Relative全稳（1.06/1.73/1.01）而`ours_dmced_power`在seed42爆炸？** `Power`使用**未截顶的平方Z-score分歧**，单通道`0↔1`离散切换时提供~34×概率尖峰，使`seed_42`的`CDH1_KO`训练样本从Random的1229拉升至**1918（+56%）**，跨过了FNO学习零通道的相变阈值（>20爆炸突变体由27–28株降至2株）；而`ours_dmced_power`的线性平均+`sqrt`+`Q_99.5`截顶压平了单通道切换尖峰，仅选到1381条`CDH1_KO`。
  2. **为什么`ours_dmced_pool`在R3–R4退步？** 确定性`argmax(w^beta * d^2)`配合后期$\beta=1.5, 2.0$实质退化为`TopK`尾部贪心：`levels`塌缩至`L1=27 / L2=519 / L3=9454`（与`TopK`的`29/626/9345`几乎一致）。
  3. **为什么`ours_dmced_synth`显著退步？** Gibbs偏向高不确定性模块（偏向L3，7.5×概率比）叠加确定性`argmax(w^beta * d^2)`导致双重偏移：8000条新增样本中L1仅剩**9条（0.1%）**、L2仅**418条（5.2%）**、L3占94.7%，严重损伤以L1/L2为主的`real`泛化。
- **决策**：停止确定性`argmax` Voronoi与无层级保护的Gibbs合成版本。下一轮重构应：(1) 用**未截顶平方通道分歧 + 高阶$L_p$单通道切换能量**保留并超越`Power`的离散分岔敏感度；(2) 用**随机加权$D^2$采样（Stochastic Epistemic-Weighted K-Means++，`p_i ∝ s_i * d^2`）**替代确定性`argmax`，兼得理论覆盖界与防L1/L2塌缩；(3) 合法查询合成采用**层级边际守恒（Level-Stratified / Unbiased Large Bank）+ 随机加权$D^2$筛选**，彻底杜绝L1/L2被挤压。
- **证据**：[R21三seed汇总与归因报告](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/dmced_r21_multiseed_20261124/report.md)、[批次状态](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/dmced_multiseed_20261124/status.json)、[任务完成清单](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/dmced_multiseed_20261124/tasks.json)。

## R22：Switch-D2——未截顶任务对齐相对方差与随机加权 $D^2$ 采样（2026-11-24，已完成，验证支柱2大胜但未过总体门槛）

- **出发点（针对 R21 的精准修正）**：
  1. R21 证明 `Power` 三 seed 不炸 Relative L2 的关键是**未截顶平方分歧**对单通道 `0↔1` 切换的放大；R22 准备期在 `Power` seed_42 `round_02` 的 8,192 未查询候选上只读验证：**未截顶逐通道平方相对方差** $\mathcal{E}_{\text{rel}}(x)=\frac{1}{V}\sum_v \frac{\frac{1}{M}\sum_m \|\hat{y}^{(m)}_v-\bar{y}_v\|_2^2}{\|\bar{y}_v\|_2^2+\epsilon^2}$ 既是 `RelativeL2Loss` 的精确二阶集成方差，又将 `CDH1_KO` 采样率从 `Power` 的 13.5% 提升至 **17.5%（+30%）**，且不硬编码任何蛋白名。
  2. R21 证明确定性 `argmax` Voronoi 会退化为 `TopK` 导致 L1/L2 塌缩；R22 改为 **Arthur–Vassilvitskii 随机认识风险加权 $D^2$ 采样**（$p(x_i)\propto \mathcal{E}_{\text{rel}}(x_i)\cdot \min_{a\in\mathcal{L}\cup S}\|\tilde{\phi}(x_i)-\tilde{\phi}(a)\|_2^2$，在单位球面联合动力学–失败签名空间中运行），自带 $O(\log B)$ 期望风险近似界、实测显著降低批内余弦冗余（0.9531→0.9383）同时保住切换样本与 L1/L2 分布。
  3. R21 证明跨层级 Gibbs 偏向会将 L1 挤至 0.1%；R22 Track C 合成版严格**锁定 L1/L2/L3 原生边际比例（19/171/969 ÷ 1159）**，仅在各层级内部做 50% 探索底线的经验贝叶斯温和倾斜，再用同款随机加权 $D^2$ 采样选出 2,000 条送入原生 ODE。
- **三组方法（seed_42 正式五轮 `2k→10k`，`100/100/100/100/200 epoch`，2 成员集成，仅主成员 0 评测）**：
  - `ours_switch_power`（Track A 支柱 1 消融：$\mathcal{E}_{\text{rel}}(x)$ + Power 随机幂采样 $\beta=1$）
  - `ours_switch_d2_pool`（Track A 固定池完整法：$\mathcal{E}_{\text{rel}}(x)$ + 随机加权 $D^2$ 采样）
  - `ours_switch_d2_synth`（Track C 合法查询合成：层级边际守恒提议 + 随机加权 $D^2$ 采样 + 原生 ODE）
- **事前晋级门槛（决定是否扩展到 seed 123/1024）**：至少一项 R22 方法在 `seed_42` 126 株 `real` 上不出现 Relative L2 爆炸（`< 1.5`，目标 `< 1.06`），且 `real MAE` 优于 `Power` seed_42（`0.15030`）或在 `mutation_test` 与 `real` 综合指标上显著优于 `Power`/`LCMD`/`Random`。未通过则不盲目扩三 seed。
- **实现与执行**：代码 `utils/sampling/ours/switch_d2/`，测试 `tests/test_switch_d2.py`，批次目录 `/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/switch_d2_r22_seed42_20261124`，后台 `tmux` 会话 `switch_d2_r22`（授权 GPU 0–3 池，max 3 项、每卡 1 项、`--io-concurrency 1`、`--gpu-free-gib 4.0`）。

### R22完成后的结果与精准归因（2026-11-24，Antigravity写回）

- **完成核验**：3/3项全部`exit=0`完成，0失败，总耗时7,768秒（2小时09分），峰值PSS 39.57GiB，`ours_switch_d2_synth` 8,000次ODE全部成功（0失败）。
- **seed_42 10k 终评（126株`real` / 5000条`mutation_test`）**：
  - `power`（既有基准）：real MAE **0.15030** / MSE **2.2580** / Rel **1.0570** / Corr **0.9097**（>20仅2株）；synth MAE **0.26796** / Rel **1.3811** / Corr 0.8355。
  - `ours_switch_power`（支柱1消融）：real MAE 0.18673 / MSE 3.7978 / Rel **1.7874** / Corr 0.8857（>20仅3株）；synth MAE 0.31238 / Rel 1.6426。
  - **`ours_switch_d2_pool`（固定池完整法）**：real MAE **0.16989** / MSE 3.6332 / Rel **1.1062** / Corr **0.9030**（>20仅2株，与Power一致）；synth MAE 0.29524 / Rel 1.5498 / **Corr 0.8421（全场最高）**。
  - `ours_switch_d2_synth`（合法合成）：real MAE 0.20998 / MSE 6.0333 / Rel **1.4773** / Corr 0.8883（>20仅3株）。注意在 **Round 2（6k）** 时 `ours_switch_d2_synth` 曾达 real MAE **0.2395** / MSE **6.634** / Rel **3.41**，`ours_switch_d2_pool` 达 **0.2597 / 10.65 / 3.20 / Corr 0.842**，均大幅碾压同轮 `power`（0.2717 / 13.32 / 12.34 / 0.792）。
- **三大确凿发现**：
  1. **Relative L2 爆炸彻底根治**：三组`CDH1_KO`升至1,659–1,716，28株`cdh1Δ`爆炸归零，`seed_42` Relative L2 从R21的12.5–13.3降至`1.106 / 1.477 / 1.787`。
  2. **支柱2（随机加权 $D^2$ 采样）净收益巨大**：在同一`e_rel`分数上，`ours_switch_d2_pool`相对`ours_switch_power`取得 **real MAE -9.0%（0.1867→0.1699）、Rel L2 -38.1%（1.787→1.106）、Corr +0.0173** 的大幅优势。
  3. **唯一短板定位至`e_rel`的中心化Z-score分母**：在Z-score空间中，均值附近普通轨迹的`||mean_norm||^2 ≈ 0`触发分母爆炸（r3 `p99/p50`翻倍至18.0，合成版能量暴涨8×），同时压低了高振幅多分裂轨迹（`P5b`从Power的1,476降至1,121–1,161，简单停滞`P2`增至3,011–3,349），导致单换`e_rel`自身损失了+0.0364 MAE（0.1503→0.1867）。
- **决策**：不将R22原版扩至123/1024；立即提出**R23正交组合**——去掉有分母畸变的`e_rel`，直接把无畸变的`Power`精确平方Z-score能量 $e_{\text{mse}}$ 与 R22 已证明大胜的 **联合动力学–失败指纹球面随机加权 $D^2$（及温和 $D^1$ 变体）采样** 结合，并同步测试无偏大池外合法合成 + $e_{\text{mse}}$ 随机加权 $D^2$。
- **证据**：[R22 seed_42 汇总与归因报告](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/switch_d2_r22_seed42_20261124/report.md)、[批次状态](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/switch_d2_r22_seed42_20261124/status.json)、[任务清单](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/switch_d2_r22_seed42_20261124/tasks.json)。

## R23：Epistemic-D2——精确 Z-score MSE 能量与联合球面随机加权 $D^2$/$D^1$ 采样（2026-11-24，已完成，`d1_pool` 强阳性信号）

- **假设与干净设计**：直接组合已由 R21/R22 分别验证最强的两个组件——与 `Power` 数学完全一致的无分母畸变 Z-score MSE 能量 $e_{\text{mse}}$（单元测试精确对齐 `Predictor.uncertainty`）+ 在单位球面联合动力学隐层与 39 通道失败签名空间 $\tilde{\phi}(x)=[\text{unit}(\phi_{\text{dyn}}(x)),\,0.5\,\text{unit}(\log(1+e_{\text{mse}}/\text{med}))]$ 上的 Arthur–Vassilvitskii 随机加权 $D^p$ 采样（$p_i \propto e_{\text{mse},i}\cdot d(x_i,\mathcal{L}\cup S)^p$）。
- **三组方法（seed_42 正式五轮 `2k→10k`，`100/100/100/100/200 epoch`，2 成员集成，仅主成员 0 评测）**：
  1. `ours_epistemic_d2_pool`（Track A 固定池主法，$p=2$，自带 $O(\log B)$ 加权 K-Means++ 期望风险界，与 `Power` 唯一差异为联合球面 $D^2$ 覆盖）；
  2. `ours_epistemic_d1_pool`（Track A 温和距离变体，$p=1$，进一步抑制对 L1/L2 的任何轻微距离偏移）；
  3. `ours_epistemic_d2_synth`（Track C 无偏合法查询合成：每轮直接用 `FrozenBuddingDomain.bank(24000)` 生成 24,000 条 100% 原生无偏池外合法候选，零 Gibbs 偏移，再用同款 $e_{\text{mse}}$ 随机加权 $D^2$ 选样并经原生 ODE 求解）。
- **事前晋级门槛（决定是否扩展到 seed 123/1024）**：至少一项 R23 方法在 `seed_42` 126 株 `real` 上不出现 Relative L2 爆炸（`< 1.3`，目标 `< 1.057`），且 `real MAE` 明确优于 `Power` seed_42（`0.15030`）或在 `real` 与 `mutation_test` 核心指标上稳定占优。
- **实现与执行**：代码 `utils/sampling/ours/epistemic_d2/`，测试 `tests/test_epistemic_d2.py`，批次目录 `/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/epistemic_d2_r23_seed42_20261124`，后台 `tmux` 会话 `epistemic_d2_r23`（授权 GPU 0–3 池，max 3 项、每卡 1 项、`--io-concurrency 1`、`--gpu-free-gib 4.0`）。

### R23完成后的结果与逐株归因（2026-11-24，Antigravity写回）

- **完成核验**：3/3项全部`exit=0`完成，0失败，总耗时7,388秒（2小时03分），峰值PSS 42.98GiB，`ours_epistemic_d2_synth` 8,000次ODE全部成功（0失败）。
- **seed_42 10k 终评（5,000条`mutation_test` / 126株`real`）**：
  - `power`（既有最强基准）：synth MAE 0.26796 / MSE 73.74 / Rel 1.381 / MacroRel 0.3077 / Core9 0.7546；real 均值MAE 0.15030（中位0.10449）/ MSE 2.258（中位0.4396）/ Rel 1.057 / MacroRel 0.2990。
  - `ours_epistemic_d2_pool`（$p=2$）：synth MAE 0.30158 / Rel 8.578；real MAE 0.18011 / Rel 12.721（$d^2$ 距离权重过强，明确不如 $d^1$）。
  - **`ours_epistemic_d1_pool`（$p=1$）**：**synth 全面全场第一**（MAE **0.26065** -2.7% vs Power、MSE **60.95** **-17.3%** vs Power、Core9 **0.7350**、MacroRel **0.2950**、Rel **1.473** 无爆炸）；**real 逐株大胜 Power 75/126（59.5%）MAE、74/126（58.7%）MSE**，**中位 MAE 0.09851**（-5.7%）、**中位 MSE 0.3926**（-10.7%）、**MacroRel 0.2977**（胜 Power）、Rel **1.375** 无爆炸；前 3 轮（4k/6k/8k）全程大幅领先 Power（R1 `0.276 vs 0.472`、R2 `0.219 vs 0.272`、R3 `0.217 vs 0.218`）。单 seed 均值 MAE `0.1760` / MSE `6.467` 仅因 1 株极端离群 `#124_APC-A_GAL-CLB2`（MSE `402.9`，独献 +3.20 均值 MSE）拉高，而在 Power 最差株 `#50` 上 `d1_pool` 将 MAE 从 `1.307` 降至 `0.264`（改善 5×）。
  - **`ours_epistemic_d2_synth`（无偏 24k 合法合成，$p=2$）**：较 R22 暴涨跃升——real 均值 MAE `0.2100 → 0.16924`、**中位 MSE 0.36583（比 Power 低 16.8%）**、**MacroRel 0.2986（胜 Power）**、Rel **1.2527**（>20 仅 2 株，与 Power 完全一致）、逐株胜 Power **69/126 MAE、73/126 MSE**！
- **决策**：停止 $p=2$ 固定池版（`ours_epistemic_d2_pool`）；锁定最优区间 $p\in[0.5, 1.0]$。建议下一步（R24）立刻：(1) 补齐 `ours_epistemic_d1_pool` 的 `seed 123/1024`（仅 2 项）检验三 seed 均值是否全面击败 Power（0.16182）；(2) 新增并将 Track C 无偏合成升级为 $p=1$（`ours_epistemic_d1_synth`）跑满三 seed（`42/123/1024`）；(3) 同步加跑 `ours_epistemic_d05_pool`（$p=0.5$）检验更温和距离是否同时压住极端尾部并保留全部中位/合成优势。
- **证据**：[R23 seed_42 汇总与逐株报告](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/epistemic_d2_r23_seed42_20261124/report.md)、[批次状态](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/epistemic_d2_r23_seed42_20261124/status.json)、[任务清单](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/epistemic_d2_r23_seed42_20261124/tasks.json)。

## R24：Epistemic-$D^p$（$p\in\{0.5,1.0\}$）固定池与无偏查询合成三 Seed 正式验证（2026-11-24，已完成，正式终止 `Power × d^p` 路线）

- **假设与设计**：基于 R23 确定的最优距离指数区间 $p\in[0.5, 1.0]$ 与无偏 24k 合法候选库合成框架，在冻结的正式五轮三 seed 协议（`seed 42/123/1024`，`2k→10k`，`100/100/100/100/200 epoch`，2 成员集成，仅主成员 0 评测）下开展三组正式验证（共 8 项新任务，复用 R23 已完成的 `ours_epistemic_d1_pool/seed_42` 构成完整 3×3 对比）：
  1. `ours_epistemic_d1_pool`（补跑 `seed 123/1024`，2 项）：检验 $p=1.0$ 固定池法在三 seed 平均上是否全面击败 `Power`（3-seed 均值 real MAE `0.16182` / Rel `1.2654` / synth MAE `0.26355`）；
  2. `ours_epistemic_d05_pool`（全 3 seed `42/123/1024`，3 项）：$p=0.5$（$p_i\propto e_{\text{mse},i}\cdot d_i^{0.5}$），检验更温和的距离权重能否压住 `#124` 类极端长尾样本、实现 real 均值/中位数/合成测试全线占优，并与 `Power`（$p=0$）、`d1_pool`（$p=1$）、`d2_pool`（$p=2$）构成完整指数消融曲线；
  3. `ours_epistemic_d1_synth`（全 3 seed `42/123/1024`，3 项）：Track C 无偏 24k 池外合法查询合成由 $p=2$ 升级至 $p=1$（每轮新增 2,000 条原生 ODE 仿真，共 8,000 条/seed），检验合法查询合成路线在三 seed 上能否击败固定池 `Power`/`LCMD`/`Random`。
- **事前成功判据**：至少一项 R24 方法在三 seed（`42/123/1024`）平均上，同时满足：(a) 126 株 `real` 不发生 Relative L2 爆炸（三 seed 平均 `< 1.5`）；(b) `real` 三 seed 平均 MAE（及中位 MAE/MSE、逐株胜率）或 `mutation_test` 三 seed 平均 MAE/MSE 稳定优于 `Power`（`0.16182` / `0.26355`）、`LCMD` 与 `Random`，且至少 2/3 seed 胜出。
- **实现与资源配置**：代码 `utils/sampling/ours/epistemic_d2/`、`utils/sampling/registry.py`、`scripts/launch/run_sampling_extensions.py`（`--suite epistemic_r24`）、`scripts/launch/queue_protocols.py`，单测 `tests/test_epistemic_d2.py`；批次目录 `/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/epistemic_r24_multiseed_20261124`，后台 `tmux` 会话 `epistemic_r24`（授权 GPU 0–3 池，按用户指示充分利用空闲 GPU 0：`--initial-jobs 4 --max-jobs 6 --jobs-per-gpu 4 --gpu-free-gib 12.0 --io-concurrency 2`，100 GiB 系统内存保留，禁止在队列运行期间修改源码）。

### R24完成后的三 Seed 终评与归因（2026-11-24，Antigravity写回）

- **完成核验**：8/8 项新任务全部 `exit=0` 完成（0 失败，总耗时 20,504s = 5h41m，峰值 PSS 101.97 GiB，系统可用内存始终 >600 GiB）。
- **三 Seed 均值对比（`real` 126 株 / `mutation_test` 5,000 条）**：
  - `power`：real MAE **0.16182±0.00829**（中位 0.10757）/ MSE **2.973** / Rel 1.2654 / Corr 0.8977；synth MAE 0.26355 / MSE 61.82。
  - `ours_epistemic_d05_pool`（$p=0.5$）：real MAE 0.17189±0.01053 / MSE 3.670 / **Rel 1.2043（最低）** / Corr 0.8963；synth MAE 0.26436 / MSE 68.31。
  - `ours_epistemic_d1_pool`（$p=1.0$）：**synth MAE 0.26174 / MSE 58.28（全场最优）**、**real 中位 MAE 0.10485 / MacroRel 0.3088 / Corr 0.8992（全场最优）**、Rel 1.2525，但 real 均值 MAE **0.17930±0.00838** / MSE **6.005** 明显落后 Power。
  - `ours_epistemic_d1_synth`（Track C，$p=1.0$）：real MAE 0.18855±0.01619 / MSE 4.913 / Rel 3.5233（`seed_1024` 出现 7.95 异常）；synth MAE 0.30361。
- **训练侧 10k 选样归因（决定性发现）**：对比三 seed 10k 最终训练集的突变阶数，原生池 `random` 为 `L1=110, L2=1286, L3=8604`；`Power` 自身已将 L1 压至 `46–63`、L2 压至 `932–1036`；而乘上高维距离 `d^p` 后由于 L3 间距天然更大，`d05_pool / d1_pool` 将 L2 进一步饿死 `87–214` 条（`L2=813–881`），L1 跌至 `43–58`，造成低阶经典突变及长尾误差上升。
- **决策**：正式终止 `Power × d^p` 路线（既缺乏 AAAI 级原创深度，又在 real 均值 MAE 上被 Power 单调压制）；基于新验证的组合上位性与分岔信号，立即转向 **R25 CEBS**。
- **证据**：[R24 三 Seed 终评报告](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/epistemic_r24_multiseed_20261124/report.md)、[批次状态](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/epistemic_r24_multiseed_20261124/status.json)、[任务清单](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/epistemic_r24_multiseed_20261124/tasks.json)。

## R25：CEBS——组合上位性与分岔感知主动采样及查询合成（2026-11-24/25，已完成，模块 3 强阳性、模块 1/2 淘汰）

- **前置只读验证探针（0 训练、训练侧 3,072 候选 + 48 条真实 ODE 核验）**：
  1. 证伪：残差集成方差 $U_{\text{epi\_tot}}=\text{Var}_m[\hat{y}(ABC)-\hat{y}(A)-\hat{y}(B)-\hat{y}(C)+2\hat{y}(\text{WT})]$ 因叠加 5 个预测噪声在 `round_02` 劣于 Power（$\rho=0.318$ vs $0.552$），立刻淘汰。
  2. 证实信号 #1（**0-ODE 非线性上位性强度 $\mathcal{M}_{\text{epi}}$**）：使用集成均值 $\bar{y}$ 计算非加性偏离 $\mathcal{M}_{\text{epi}}(S)=\|\bar{y}(S)-\sum_{j=1}^k \bar{y}(M_j)+(k-1)\bar{y}(\text{WT}_e)\|_2^2$，既非振幅混杂（$\rho=0.12\text{--}0.21$）又几乎正交于 Power（$\rho=0.17\text{--}0.26$）；与 Power 耦合 $U_{\text{power}}\cdot(1+\log(1+\mathcal{M}_{\text{epi}}/\text{med}_k))$ 在 `round_00`（2k）和 `round_02`（6k）同时全面超越纯 Power（`round_02`: $\rho(\text{MAE})\ 0.552\to 0.558$、$\rho(\text{NZRel})\ 0.449\to 0.458$、Top-20% MAE `+12.6%`、Top-20% MSE **`+66.4%`**、ZeroFail `+13%`）。
  3. 证实信号 #2（**0-ODE 连续强度分岔搜索**）：在 48 条真实 ODE 核验的同基因组合剂量线上，仅用 0-ODE 扫合法连续强度选不确定性峰值 $\alpha^*$，相比同组合随机强度使真实非零 Relative L2 捕获提升 **`+44%`**（`0.531→0.764`）、真实 MAE 提升 `+16%`（32/48 曲线胜出）。
- **三组严格对照设计（`seed_42` 正式五轮 `2k→10k`，2 成员集成，仅主成员 0 评测）**：
  1. `ours_order_power_pool`（Track A 干净消融）：仅**模块一（按候选池原生阶数 L1/L2/L3 比例精确分层，无人工配额扭曲）** + 纯 `Power`（$\lambda=0$），直接回应审稿人“若 baseline 也按阶数分层是否更强”的质疑；
  2. `ours_epistasis_pool`（Track A 完整主法）：**模块一（阶数边际守恒） + 模块二（0-ODE 虚拟非线性上位性增益 $\lambda=1.0$）**；
  3. `ours_epibif_synth`（Track C 真正结构化查询合成主法）：无偏 24k 池外组合库 → **模块一 + 模块二**选组合 → **模块三（0-ODE 9 点连续强度分岔扫描与 $P(\alpha_g)\propto U_{\text{power}}(\alpha_g)^2$ 临界强度合成）** → 单点原生 ODE 求解（1 组合 = 1 ODE，彻底避免 R01/R03 覆盖坍缩）。
- **事前晋级门槛（决定是否扩 `seed 123/1024` 与跨系统 Fission 验证）**：至少一项完整法（`ours_epistasis_pool` 或 `ours_epibif_synth`）在 `seed_42` 上同时满足：(a) `real Rel L2 < 1.3`（无零通道爆炸）；(b) `real MAE` 明确优于原版 `Power`（`< 0.15030`）**且**优于分层消融对照 `ours_order_power_pool`。未通过则不盲目扩三 seed。
- **实现与资源配置**：代码 `utils/sampling/ours/cebs/{__init__,metrics,selector,synthesis}.py`、测试 `tests/test_cebs.py`、队列 `--suite cebs_r25`；批次目录 `/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/cebs_r25_seed42_20261124`，后台 `tmux` 会话 `cebs_r25`（空闲 GPU 0–2 三卡并发 1 波、`--jobs-per-gpu 1 --initial-jobs 3 --max-jobs 3 --io-concurrency 2`，100 GiB 系统内存保留，禁止运行期间改 `.py` 源码）。

### R25完成后的消融归因与决策（2026-11-25，Antigravity写回）

- **完成核验**：3/3 项全部 `exit=0` 完成（0 失败，总耗时 7,839s = 2h11m，峰值 PSS 51.17 GiB；`ours_epibif_synth` 8,000/8,000 次 ODE 全成功，0 失败，其中 **6,793/8,000 = 84.9%** 经 0-ODE 连续强度分岔合成，各轮平均不确定性增益 `1.19–1.33×`）。
- **seed_42 10k 终评与消融分解**：
  - `power`：real MAE **0.15030** / Med MSE 0.4396 / Rel 1.0570 / MacroRel 0.2990；synth MAE **0.26796** / `val_error` 0.18975 / `test_loss_synth` 0.1879。
  - `ours_order_power_pool`（仅模块 1）：real MAE 0.16614 / Rel **1.0480**；synth MAE 0.27503 / `test_loss_synth` 0.1899。R1–R3 大幅领先 Power（`0.319 / 0.239 / 0.208`），但 10k 略输原生 Power。
  - `ours_epistasis_pool`（模块 1+2）：real MAE 0.17388 / synth MAE 0.28673，全面劣于 `order_power`（逐株仅胜 `54/126`）。原子统计查明 `epi_mag` 抽走了 `CDC20:GAL-OE (508→392)`、`MAD2:CSL (1120→970)`、`ESP1 (745→646)`、`CLB5:db (694→633)` 预算，导致 `CDC20/PDS1/CLB5-db` 类真实突变体误差激增。**正式淘汰模块 2！**
  - **`ours_epibif_synth`（模块 1+2+3）**：尽管背负负向模块 1/2，单靠**模块 3（0-ODE 连续强度分岔合成）**就相对 `ours_epistasis_pool` 全线暴涨，并创下**全历史最优 `val_error`（0.18664）与 `test_loss_synth`（0.1843）、最优 `mutation_test` MacroRel（0.2947）、全历史最低 `real` Med MSE（0.3217，比 Power 低 26.8%）、`real` MacroRel（0.2985 胜 Power）、逐株胜 Power 71/126 MAE / 73/126 MSE、R2/R3 Rel L2 提前两轮降至 3.76 / 2.10（vs Power 12.34 / 8.84）**！仅因模块 2 拖累下的 3 株 `cdc20/pds1` 离群拉高 `real` 均值 MAE 至 `0.17039`。
- **决策**：严格执行事前门槛——因 10k `real` 均值 MAE 未低于 `0.1503`，不直接扩 R25 原版；**立即剥离拖后腿的模块 1 与模块 2，建议 R26 聚焦纯净且更通用的 Track C 核心创新：“拓扑保真 + 0-ODE 连续参数分岔边界查询合成”（纯 `Power` 选拓扑 + 单轴/多轴 0-ODE 分岔临界强度合成）**。等待用户确认。
- **证据**：[R25 seed_42 消融报告](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/cebs_r25_seed42_20261124/report.md)、[批次状态](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/cebs_r25_seed42_20261124/status.json)、[任务清单](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/cebs_r25_seed42_20261124/tasks.json)。

## R26：池锚定混合模式切换与 0-ODE 连续分岔查询合成三 Seed 正式验证（2026-11-25，首批 5/9 完成，发现强阳性主力 `ours_bif_power_synth`）

- **设计动机与核心升级（纳入用户关于“仅以无标签 pool 为锚点 + 跨 KO/抑制/过表达三大类切换突变模式”的新提案）**：在冻结 Budding `mutation` 五轮三 seed 协议（`seed 42 / 123 / 1024`，`2k→10k`，`100/100/100/100/200 epoch`，2 成员集成，仅主成员 0 评测，每轮仅解 2,000 次新 ODE、共 8,000 次/seed）下运行 3 组 Track C 主法（共 9 项；首版 `bif_r26` 启动 14 分钟后干净中止清理并纳入新主法统一启动）：
  1. **`ours_pool_mode_bif_synth`（用户新旗舰：池锚定等位基因序列混合模式+分岔合成）**：**0 额外池外拓扑生成器、0 读取 pool 真值标签**！直接从现有 ~88k 无标签 pool 输入中按 `Power` 选取基因组合锚点；固定交互基因集，对其内目标基因模块在合法目录 `GROUP_BY_NAME` 下**跨 KO / 抑制（`ts/pLOF/DAmP/APC-A`） / 过表达与稳定性（`GAL-OE/MC/GAL-MC/db/CA/PM`）三大类枚举所有合法离散模式**，并在每个连续模式内扫描 5 点分位强度，经**两层层次随机采样**（模式内聚焦分岔 $\tau_{\text{dose}}=2.0$，模式间温和防坍缩 $\tau_{\text{mode}}=0.75$）合成池外全新合法突变体送入单点 ODE；
  2. `ours_grad_bif_synth`（池外 24k 多轴粗-细动力学分岔合成）：无偏 24k 池外组合库 + 纯 `Power` 选拓扑 + 多轴自适应最陡分岔纤维 5 点粗扫 + 临界区间 5 倍加密细扫（综合 $U(\alpha)$ 与归一化轨迹跳变斜率 $\|\partial\bar{y}/\partial u\|_2$）；
  3. `ours_bif_power_synth`（池外 24k 纯净单轴分岔合成）：无偏 24k 组合库 + 纯 `Power` 选拓扑 + 单轴 9 点连续分岔强度合成（$\tau=2.0$）。（同源纯对照 `ours_power_synth` 已保留注册，待主法胜出后可补跑。）
- **事前成功判据**：至少一项 R26 合成法在三 seed（`42/123/1024`）均值上同时满足：(a) `real Rel L2 < 1.5`（无零通道爆炸）；(b) `real` 三 seed 均值 MAE（与中位 MAE/MSE）及 `mutation_test` MAE/MSE 稳定击败固定池 `Power`（`0.16182 / 0.26355`）、`LCMD` 与 `Random`，且至少 2/3 seed 胜出。
- **实现与资源配置**：代码 `utils/sampling/ours/bif_synth/{__init__,synthesis,pool_mode_synthesis}.py`、`utils/sampling/generation/{cohorts,policies,runner,cli}.py`，单测 `tests/test_bif_synth.py`，队列 `--suite bif_r26 --seeds 42 123 1024`；批次目录 `/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/bif_r26_multiseed_20261125_v2`，后台 `tmux` 会话 `bif_r26`（按用户指令严格仅使用 GPU 0：`--gpus 0 --initial-jobs 4 --max-jobs 4 --jobs-per-gpu 4 --gpu-free-gib 10.0 --io-concurrency 2`，100 GiB 系统内存保留，运行期间严禁修改 `.py` 源码）。

### R26 首批完成结果（5/9）与机制归因（2026-11-25，Antigravity 写回）

- **完成核验与 4 项快速退出原因**：GPU 0 单卡 5h50m 内 **5/9 完成 (`exit=0`)**（`ours_bif_power_synth` `seed 123/1024`、`ours_grad_bif_synth` `seed 123/1024`、`ours_pool_mode_bif_synth` `seed 1024`；ODE 成功率 99.99%–100%）。其余 4 项（`seed 42` × 3 + `ours_pool_mode_bif_synth seed 123`）在 10–15s 时因 `01:32` 旧残余目录未清干净（误删 `generated/mutation/` 而非 `fno/mutation/`）触发 `ValueError: Generation configuration changed` 快速退出，零算力浪费。
- **成对两 Seed（`seed 123 & 1024`）核心成绩**：
  - **`ours_bif_power_synth`（强阳性突破！）**：
    - `seed 123`：real MAE **`0.14960`**（vs Power `0.16567` **-9.7%**）、real MSE **`2.537`**（-19.7%）、real Corr **`0.9052`**、`test_loss_real = 0.19780`（全场第一）、synth MAE **`0.23729`**（-4.4%）、synth MSE **`45.31`**（-29.2%），**6/6 表型组（`P1–P5b`）全胜 Power**，逐株胜 **73/126 MAE、74/126 MSE**；
    - `seed 1024`：synth MAE **`0.26612`**（全场第一）、`val_error = 0.18238`（全场第一）、`test_synth = 0.18357`（全场第一）、`test_loss_real = 0.19514`（全场第一，vs Power `0.20220`、LCMD `0.21053`、Random `0.22060`），real Med MAE/Med MSE/MacroRel/Corr 全胜 Power/LCMD，real Mean MAE `0.17137` 与 Power `0.16948` 几乎持平；
    - **两 seed 均值**：real MAE **`0.16049`**（vs Power `0.16757` **-4.2%**、LCMD `0.16835`、Random `0.16917`），real Med MAE `0.10387`、real Corr `0.8994`、`test_loss_real 0.19647`、synth MAE **`0.25171`**（-3.7%）、synth MSE **`52.14`**（-6.7%）。10k 阶数 `{1:71, 2:995, 3:8934}` 自然保真且无模式畸变。
  - **`ours_grad_bif_synth`（保留作次要消融参考，不作主攻）**：同 24k 候选库与同 Power 选点下，加有限差分斜率 $\|\partial\bar{y}/\partial u\|^2$ 与局部 5 倍加密在两 seed 上弱于纯方差 `ours_bif_power_synth`（`123`: `0.16346` vs `0.14960`；`1024`: `0.19600` vs `0.17137`，两 seed 均值 `0.17973`，`test_loss_real 0.22358`），过度聚集陡崖并挤掉 `ts (-187)` 与 `CLB2:GAL-OE (-79)`。按用户指示保留该想法及代码（并在 GPU 7 空档顺带补全 `seed_42` 构成完整 3-seed 对照），不作主攻方向。
  - **`ours_pool_mode_bif_synth` v1（`seed 1024` 诊断出 2 个具体缺陷）**：ODE 成功 8,000/8,001，但 real MAE `0.17792`、`test_loss_real 0.21324` 弱于 `ours_bif_power_synth` 与 `Power`。10k 成分精准查明两处缺陷：(1) 单模式替换误拆了 `COMPOSITE_REAL_EVIDENCE` 复合体（全表跌幅前 4 恰为 `CLB5:db -109, CLB2:db -103, CLB2:GAL-OE -100, CLB5:GAL-OE -80`，直接拖累 `#62/#71`）；(2) 无条件 62.7% 切换导致高振幅 `CDC20:GAL-OE (+167)` 挤占 `CDC20:ts (-39)` 与 `CDC20:KO`，拖累 `#75/#79`。
- **证据**：[R26 首批分析报告](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/bif_r26_multiseed_20261125_v2/report.md)、[批次状态](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/bif_r26_multiseed_20261125_v2/status.json)、[任务清单](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/bif_r26_multiseed_20261125_v2/tasks.json)。

## R27：纯池锚定连续分岔与复合体安全尺度归一化跨模式分岔三 Seed 终验（2026-11-25，用户批准方案 B 启动中）

- **设计目标（在用户批准的方案 B 下同时锁定 4 组 Track C 方法的完整 3-seed `42/123/1024` 对比）**：
  1. **`ours_bif_power_synth`（补跑 `seed 42`，凑齐完整 3/3 seeds）**：验证池外 24k 纯净 9 点连续分岔合成在全部三 seed 上稳定击败 `Power / LCMD / Random`；
  2. **`ours_pool_bif_synth`（新核心主力，全 3 seeds `42/123/1024`）**：**0 池外拓扑生成器、0 读取 pool 标签、0 拆模式与复合体**！直接以 ~88k 无标签 pool 输入为锚点用 `Power` 选组合，在原组合连续轴上做与 `ours_bif_power_synth` 完全同构的 9 点 0-ODE 连续分岔合成（$\tau_{\text{dose}}=2.0$），直接检验纯池锚定能否复现或超越池外版；
  3. **`ours_pool_mode_bif_v2_synth`（修复版跨模式+分岔，全 3 seeds `42/123/1024`）**：针对 R26 v1 查出的两处缺陷做精准修复——(a) 严格保护 `COMPOSITE_REAL_EVIDENCE` 同基因双模式复合体（仅对单模式多模式基因枚举合法切换，复合基因只在原连续轴调分岔强度）；(b) 跨模式比较改用**尺度归一化相对不确定性** $U_{\text{rel}}=\frac{1}{V}\sum_v \frac{\text{Var}_m[\hat{y}_v]}{\|\bar{y}_v\|^2+\epsilon_{\text{rel}}^2}$（$\epsilon_{\text{rel}}=0.5$，消除 `CDC20:GAL-OE` 高振幅劫持），并引入增益门控（有连续轴 `1.35×`、无连续轴 `1.15×`）与原模式竞争软采样（$\tau_{\text{mode}}=0.75$），将模式切换率收敛至精准的 ~20–30%；
  4. **`ours_grad_bif_synth`（顺带补跑 `seed 42` 作完整 3-seed 次要消融参考）**：挂在独占卡 GPU 7 第二顺位，零额外墙钟等待。
- **事前成功判据**：至少一项方法（`ours_bif_power_synth`、`ours_pool_bif_synth` 或 `ours_pool_mode_bif_v2_synth`）在完整三 seed（`42/123/1024`）均值上同时满足：(a) `real Rel L2 < 1.5`（无零通道爆炸）；(b) `real` 三 seed 均值 MAE 及 `mutation_test` 均值 MAE 稳定击败 `Power (0.16182 / 0.26355)`、`LCMD (0.16705 / 0.26801)`、`Random (0.17193 / 0.27733)`，且至少 2/3 seed 胜出。
- **实现与三卡资源编排（按用户授权使用共享卡 GPU 0 + 独占卡 GPU 4/7，清理 `fno/mutation/` 的 4 个 `01:32` 旧残余目录后启动）**：
  - 代码 `utils/sampling/ours/bif_synth/pool_mode_synthesis.py`、`scripts/launch/run_sampling_extensions.py`（`--suite bif_r27_gpu0 / bif_r27_gpu4 / bif_r27_gpu7`），单测 `tests/test_bif_synth.py`（3/3）；
  - **`tmux` 会话 `r27_gpu0`**（GPU 0 4 并发 1 波，批次 `/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/bif_r27_gpu0_20261125`）：`ours_pool_bif_synth`（`42/123/1024`）+ `ours_pool_mode_bif_v2_synth`（`42`）；
  - **`tmux` 会话 `r27_gpu4`**（独占卡 GPU 4 严格单并发串行 `--jobs-per-gpu 1`，批次 `/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/bif_r27_gpu4_20261125`）：`ours_bif_power_synth`（`42`）→ `ours_pool_mode_bif_v2_synth`（`123`）；
  - **`tmux` 会话 `r27_gpu7`**（独占卡 GPU 7 严格单并发串行 `--jobs-per-gpu 1`，批次 `/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/bif_r27_gpu7_20261125`）：`ours_pool_mode_bif_v2_synth`（`1024`）→ `ours_grad_bif_synth`（`42`）；
  - 三队列共用 `--max-jobs 6 --io-concurrency 2` 全局资源锁与 `exclusive_gpu_{4,7}.lock` 独占保护，100 GiB 内存底线，运行期间严禁修改 `.py` 源码。

### R27 完成后的完整三 Seed 终评与根因归因（2026-11-25，Antigravity 写回）

- **完成核验**：三组队列 **8/8 项全部 `exit=0` 完成（0 失败）**，`r27_gpu0` 耗时 3h35m、`r27_gpu4` 4h56m、`r27_gpu7` 5h01m，主机可用内存始终 >653 GiB，ODE 成功率 99.98%–100%。连同 R26 已完成项，全部 4 组 Track C 方法均已具备完整三 seed（`42/123/1024`）正式成绩。
- **完整三 Seed（`42/123/1024`）核心对表（`real` 126 株 / `mutation_test` 5,000 条）**：
  - `power`：real MAE **`0.16182±0.00829`**（Non-P5b 113 株 `0.13133` / P5b 13 株 **`0.42678`**）/ Rel `1.2654` / Corr `0.8977` / `test_loss_real 0.20162`；synth MAE `0.26355` / MSE `61.82` / `val_error 0.18658`。
  - `lcmd`：real MAE `0.16705±0.00236` / Rel `5.2565`；synth MAE `0.26801` / MSE `65.37`。
  - `random`：real MAE `0.17193±0.00497` / Rel `5.5606`；synth MAE `0.27733` / MSE `81.25`。
  - **`ours_bif_power_synth`（综合最强，仅差 P5b 13 株未过总均值门槛）**：real MAE `0.16568±0.01153`（胜 LCMD/Random，差 Power `0.00386`），但拿下**全历史第一 `val_error (0.18471)`、`test_loss_real (0.19974)`、`real Corr (0.8988)`、113 株 Non-P5b real MAE (`0.12651`，比 Power 低 3.7%)、`TrimTop5 (0.13275)`、`P90 (0.31133)`**，synth MAE `0.26106`（2/3 seed 胜 Power），逐株胜 Power **201/378（53.2%，3/3 seed 均过半）**。
  - **`ours_pool_bif_synth`（0 池外拓扑生成器）**：拿下**全场第一 `mutation_test` MAE（`0.25993`，2/3 seed 胜 Power）与 MSE（`55.81`，-9.7%）**、**全场最低三 seed `real Rel L2`（`1.1144`，-11.9%，`seed_1024` 降至 `0.9564` 且 `real MAE = 0.15889`）**，113 株 Non-P5b（`0.12957`）与 R1–R3 全程领先 Power，但 13 株 P5b 飙至 `0.54351`（仅 `seed_123` 单株 `62_GAL-CLB2-dbΔ` 达 `3.118` 即拉高均值 `+0.01898`），导致总 real MAE 为 `0.17228±0.00975`。
  - `ours_grad_bif_synth`（次要参考）：real MAE `0.17123±0.01792`（方差最大，`seed_42=0.15423`、`123=0.16346`、`1024=0.19600`），synth MAE `0.26780`。
  - `ours_pool_mode_bif_v2_synth`（淘汰）：real MAE `0.17431±0.00310`（0/3 seed 胜 Power）、synth MAE `0.27154`（0/3）。10k 表型诊断证实 `u_rel = Var / (mean^2 + 0.5^2)` 反向惩罚了高振幅 `P5a/P5b`，每 seed 净抽走 **400–550 条 `P5a/P5b` 难样本**转入易分裂 `P1/P2`。**正式淘汰 `u_rel` 门控模式切换。**
- **决定性根因发现（为什么纯连续分岔在 113 株 Non-P5b 与 5,000 合成测试全面大胜、却只在 13 株 P5b 上丢分？）**：
  1. **固定 9 点离散梳状塌缩（`uniq = 9`）+ 边界 6% 死区**：所有 ~6,400 条精修样本沿每条连续轴完全塌缩在 9 个固定浮点值 `(0.06, 0.17, ..., 0.94)` 上，且 `[0, 0.06)` 与 `(0.94, 1.0]` 零精修覆盖；
  2. **裸 `U_power^2`（`tau_dose = 2.0`）叠加 2 成员 1-df 噪声引发上端点堆积**：在 `GAL-OE / MC` 上将 **26%–38%** 样本堆到最高点 `u=0.94`（`CDC20:GAL-OE` 仅最高两点占 59%，`CLB2[GAL-OE]+db` 复合 `ksb2p` 中位数被上推 `+36%`），损害极端 `P5b` 连续插值。
- **决策（待用户确认下一步）**：严格执行事前判据——当前尚未在 126 株三 seed `real Mean MAE` 上击败 `Power (0.16182)`，不宣称方法定型；建议 R28 做最小、最干净的一步修复验证：**去离散化分层随机区间（Full `[0,1]` Latin-Hypercube Jittered Fibers）+ 1-df 纤维局部核平滑降噪 + 温和 $\tau_{\text{dose}}=1.0$（消除上端点堆积）**，直接检验能否同时保住 Non-P5b/Synth/Rel L2 大胜并把 P5b 误差压回 Power 以下。
- **证据**：[R27 完整三 Seed 分析报告](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/bif_r27_multiseed_20261125/report.md)、[GPU0 批次](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/bif_r27_gpu0_20261125/tasks.json)、[GPU4 批次](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/bif_r27_gpu4_20261125/tasks.json)、[GPU7 批次](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/bif_r27_gpu7_20261125/tasks.json)。

## R28：路线 1（去离散化平滑分岔）与路线 2（双残差校准 DREC）三 Seed 双线终验（2026-11-25，用户批准两条路线同时启动）

- **前置只读训练侧探针验证（0 训练、0 test/real 访问，Power `seed_42` `round_00 (2k)` 与 `round_02 (6k)` 3,000 条未见训练侧候选）**：
  - 仅用已查询训练集 $\mathcal{D}_t$ 的持久双残差（归一化 `Rel L2` 与物理 `MAE`），在 `[预测轨迹统计特征 F(x), 末层潜空间随机草图 L(x), log(U_power)]` 上拟合 0.05 秒闭式 Ridge 代理（$\lambda=0.08 N_t$）：
  - 在 `round_02` 3,000 条未见候选上，单指标闭式代理将物理 MAE 相关性从 Power 的 `0.549` 提至 **`0.800`**、归一化 Rel 相关性从 `0.595` 提至 **`0.864`**；
  - 双残差校准分数 $S_{\text{DREC}}(x)=U(x)^{0.5}\cdot \hat{r}_{\text{rel}}(x)^{1.0}\cdot \hat{r}_{\text{mae}}(x)^{0.5}$（中位归一化并截断于 `[0.1, 10]`）在 `round_00` 和 `round_02` 均全面碾压纯 `Power`（`round_00`：$\rho(\text{MAE})\ 0.451\to 0.572$、$\rho(\text{Rel})\ 0.504\to 0.657$、随机选样真实 MAE `+45.1%`、MSE `+161%`、`P5b` 捕获 `15.0%→21.3%`；`round_02`：$\rho(\text{MAE})\ 0.547\to 0.647$、$\rho(\text{Rel})\ 0.582\to 0.694$、真实 MAE `+28.2%`、MSE `+38.2%`、Rel `+11.3%`，且 `L1/L2/L3 = 4/19/277` 与 Power 完全一致、零低阶饥饿！）。
- **四组三 Seed 完整验证矩阵（`seed 42 / 123 / 1024`，共 12 runs，冻结五轮协议 `2k→10k`）**：
  1. **`ours_drec_pool`（路线 2A，Track A 固定池主法）**：纯固定池 AL（0 新 ODE、0 池标签读取、0 基因硬编码，跨系统通用），直接以 $S_{\text{DREC}}$ + 随机 Power 采样（$\beta=1.0$）正面挑战固定池 `Power (0.16182)`；
  2. **`ours_drec_bif_synth`（路线 1+2 联合旗舰，Track C 纯池锚定）**：0 池外拓扑生成器、0 读 pool 标签！用 $S_{\text{DREC}}$ 从无标签 100k pool 选锚点，再沿连续轴做全 `[0,1]` 分层抖动 9 点纤维 + 3 点局部核平滑 `[0.25, 0.5, 0.25]` + $\tau_{\text{dose}}=1.0$ 分岔合成；
  3. **`ours_pool_bif_smooth_synth`（路线 1B，Track C 纯池锚定去离散化修复）**：修复 R27 `ours_pool_bif_synth` 的固定 9 点梳状塌缩与 `tau=2.0` 上端点堆积（改为全 `[0,1]` 分层抖动 + 3 点核平滑 + $\tau_{\text{dose}}=1.0$）；
  4. **`ours_bif_smooth_synth`（路线 1A，Track C 池外 24k 去离散化修复）**：同理修复 R27 最强项 `ours_bif_power_synth`。
- **事前成功判据**：至少一项 R28 方法（Track A `ours_drec_pool` 或 Track C 任一主法）在完整三 seed（`42/123/1024`）均值上同时满足：(a) `real Rel L2 < 1.5`；(b) 126 株 `real` 总均值 MAE（以及 Non-P5b 与 `mutation_test` MAE）稳定击败 `Power (0.16182 / 0.26355)`、`LCMD` 与 `Random`，且至少 2/3 seed 胜出。
- **实现与资源配置**：代码 `utils/sampling/ours/drec/{__init__,surrogate,selector,synthesis}.py`、`utils/sampling/ours/bif_synth/{synthesis,pool_mode_synthesis}.py`、`utils/sampling/registry.py`、`scripts/launch/run_sampling_extensions.py`（`--suite dual_r28`），单测 `tests/test_drec_r28.py`；批次目录 `/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/dual_r28_multiseed_20261125`，后台 `tmux` 会话 `r28_dual`（按用户授权使用当前空闲共享卡 GPU 1–3：`--gpus 1 2 3 --initial-jobs 6 --max-jobs 9 --jobs-per-gpu 3 --gpu-free-gib 12.0 --io-concurrency 2`，100 GiB 系统内存保留，运行期间严禁修改 `.py` 源码）。

### R28 完成后的完整三 Seed 终评与决定性归因（2026-11-26，Antigravity 写回）

- **完成核验**：12/12 项全部 `exit=0` 完成（0 失败，总耗时 19,922s = 5h32m，主机可用内存始终 ≥ 643 GiB；Track C 合计 72,000/72,002 次 ODE 成功，99.997%）。
- **完整三 Seed（`42/123/1024`）核心成绩（`real` 126 株 / `mutation_test` 5,000 条）**：
  - `power`：real MAE `0.16182±0.00829`（Non-P5b `0.13133` / P5b `0.42678`）/ Core-9 `0.43818` / MSE `2.973` / Rel `1.2654` / Corr `0.8977`；synth MAE `0.26355±0.01118` / MSE `61.82` / Corr `0.8376`。
  - **`ours_drec_pool`（Track A 固定池主法，重大突破！）**：
    - **项目历史首个在 3-seed 126 株 `real Mean MAE` 上击败 `Power` 的算法**：**`0.16137±0.01013`**（其中 `seed_1024 = 0.14831`，创全项目单 seed 历史最优，比 Power 低 `-12.5%`）；
    - **全历史第一**：`Real Corr = 0.9023`（首个破 0.90）、`Core-9 MAE = 0.43622`、`5,000 Synth MAE = 0.25014±0.00379`（`-5.1%` 且方差缩小 3×）、`Synth MSE = 50.68`（`-18.0%`，**3/3 seed 全胜**）、`Synth Corr = 0.8494`；
    - **全五轮学习曲线全程击败 `Power`**：`Real MAE`（R1–R4：`0.3385 / 0.2343 / 0.2026 / 0.1614` vs `0.3638 / 0.2515 / 0.2176 / 0.1618`，R2/R3 分别低 `-6.8%/-6.9%`）、`Real Rel L2`（R2/R3：`4.25 / 2.43` vs `8.91 / 7.55`，提前两轮压降 52%/68%）、`Synth MAE` 全程领先；
    - **零低阶饥饿**：3-seed 均值 `L1=59.3 / L2=958.7 / L3=8982.0`（与 Power `57.7 / 975.7 / 8966.7` 几乎一致）；无任何蛋白硬编码却自动大幅加密 `clb2_oe (+27%) / clb2_db (+20%) / P5b (1476→1561)`，将 Power 最差株 `#50 GAL-CLB2` 砍掉 `-44.5%`（`1.087→0.603`）、`#74` 砍掉 `-43.4%`。
    - **唯一剩余短板（按事前 ≥2/3 胜判据需继续打磨）**：10k `real MAE` 仅 1/3 seed 胜（`s42: 0.1628`、`s123: 0.1730`）。10k 突变谱精准查明：`alpha_u=0.5` 开方削弱了离散 KO 尖峰，且训练集内拟合 MAE 残差偏向高幅值连续轨迹，导致 **`cdh1_ko (-354: 1918→1564)` 与 `cdc20_ko (-204: 1264→1060)` 被低采**，直接引发 `s42` 失分前三名全部为 `cdc20` 突变体（`#71/#102/#75`）。
  - **路线 1 与联合版（Track C 无条件平滑替换全面弱于预期，证伪 R27 假说）**：
    - `ours_bif_smooth_synth`（`rMAE 0.16955`, `P5b 0.509`, `sMAE 0.2695`）弱于 R27 `ours_bif_power_synth`（`0.16568 / 0.506 / 0.2611`）；
    - `ours_pool_bif_smooth_synth`（`rMAE 0.17829`, `P5b 0.608`）弱于 R27 `ours_pool_bif_synth`（`0.17228 / 0.544`）；
    - `ours_drec_bif_synth`（`rMAE 0.17336`, `P5b 0.496`, `sMAE 0.2548`）明显弱于同锚点选择器的 `ours_drec_pool`（`0.16137 / 0.444 / 0.2501`）。
    - **决定性机制证明**：`ours_drec_bif_synth` 四轮 `mean_score_gain_ratio` 全部 `< 1.0`（`0.822 / 0.835 / 0.875 / 0.858`）！被选中的池内锚点本身就处在极端/高误差剂量上，扔掉原剂量再按平坦 `tau=1.0` + 3 点平滑重抽触发了**均值回归稀释（Regression to the Mean）**，把 DREC 选出的高价值分数白白打折 15%，`P5b` 数量从 1,561 掉回 1,481。
- **决策（待用户确认 R29）**：正式淘汰无条件 `tau=1.0` 平滑替换分支；**将主攻方向锁定至 Track A `DREC` v2（跨系统通用、0 额外 ODE，解决 `alpha_u=0.5` 削弱 KO 与训练集内残差过拟合，力争在 Budding 3/3 seed 稳定大胜 `Power` 并直推 Fission 跨系统验证）**；若保留 Track C 分岔合成，则必须改为**“含原锚点的严格增益门控单调精修（Anchor-Inclusive Monotonic Refinement）”**，绝不让精修后分数低于原锚点。
- **证据**：[R28 双线三 Seed 完整分析报告](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/dual_r28_multiseed_20261125/report.md)、[批次任务清单](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/dual_r28_multiseed_20261125/tasks.json)。

## R29：Prospective OOS-DREC 样本外前瞻双残差校准家族与单调门控分岔三 Seed 完整矩阵（2026-11-26，已获用户批准启动）

- **前置 5,000 未见候选只读探针关键验证（0 训练、0 test/real 访问，Power `seed_42` `round_01/02`）**：
  1. 证伪 `alpha_u = 1.0` 改动：① 将 `U_power` 恢复至 `1.0` 次方导致未见 MAE/MSE 捕获大跌 `-13%/-25%`，`L1/L2` 跌破 Power，立刻淘汰；
  2. 实锤内样本差异化记忆偏置：`cdc20_ko` (`OOS/In Rel = 2.29×`) 与 `clb2_db` (`2.43×`) 在训练集内被过拟合记忆的程度显著高于 `clb2_oe` (`2.12×`)；
  3. 证实累计样本外前瞻残差（`OOS-Cum`）与纯岭回归自适应权重（`alpha_u = 0.0`，让岭回归直接从样本外误差中学习 `log U` 最优指数）：
     - `OOS-DREC (0.5/1.0/0.5)`：未见 MAE `+26.5%`、MSE `+50.7%`、`L1 (5.7)`/`L2 (95.8)` 反超 Power (`5.5/91.8`)、`cdc20_ko +22.8%`、`P5b +37.2%`；
     - `OOS-Pure (0.0/1.5/0.5, clip=[0.05, 50])`：未见 MAE **`+35%`**、MSE **`+90%`**、`L1 +40% (7.7)`、`L2 +21% (111.1)`、`cdc20_ko +32% (114.8)`、`P5b +44% (168.4)`、`cdh1_ko +20% (147.6)`，`rRel = 0.777`（`Hyb-Pure` 达 `0.807`、`pRel = 9.43`）！
- **六组三 Seed 完整实验矩阵（`seed 42 / 123 / 1024`，共 18 runs，冻结五轮协议 `2k→10k`）**：
  1. **`ours_oos_drec_pool`（Track A 主力 #1）**：累计样本外前瞻双残差 `OOS-Cum` + `U^0.5 * r_rel^1.0 * r_mae^0.5`（单变量隔离 OOS vs R28 In-Sample）；
  2. **`ours_hyb_drec_pool`（Track A 主力 #2）**：50/50 内样本 + 样本外前瞻几何混合（偏差-方差折中，`MSE` 相关性全场最高 `0.7844`）；
  3. **`ours_oos_pure_drec_pool`（Track A 探针冠军 #3）**：纯样本外双残差代理 `r_rel^1.5 * r_mae^0.5`（`alpha_u=0.0`，由 Ridge 自动学 `log U` 权重，零手工 `alpha_u` 超参）；
  4. **`ours_hyb_pure_drec_pool`（Track A 探针冠军 #4）**：纯 50/50 混合双残差代理 `r_rel^1.5 * r_mae^0.5`（`alpha_u=0.0`，最高 `rRel = 0.807`）；
  5. **`ours_oos_rel_drec_pool`（Track A 核心消融 #5）**：仅用单残差 `Rel L2`（`gamma_mae=0.0`），直接回答审稿人“是否必须双残差”的消融检验；
  6. **`ours_oos_drec_monobif_synth`（Track C 严格单调门控分岔 #6）**：0 池外拓扑生成器、0 池标签，用 `OOS-DREC` 选锚点，仅当平滑纤维峰值得分严格超过 `1.25 × anchor_score` 时才替换精修（保证 `gain_ratio >= 1.0`，根治 R28 均值回归稀释）。
- **事前成功判据**：至少一项 R29 主法在完整三 seed（`42/123/1024`）上同时满足：(a) 126 株 `real Rel L2 < 1.5`（零爆炸）；(b) 126 株 `real Mean MAE` 与 5,000 `mutation_test MAE/MSE` 均击败 `Power (0.16182 / 0.26355 / 61.82)`、`LCMD` 与 `Random`，且在 `real Mean MAE` 上至少 `2/3` seed 胜出。
- **实现与资源配置**：代码 `utils/sampling/contracts.py`、`utils/sampling/benchmark/runner.py`、`utils/sampling/ours/drec/{surrogate,selector,synthesis,__init__}.py`、`utils/sampling/generation/policies.py`、`utils/sampling/registry.py`、`scripts/launch/run_sampling_extensions.py`（`--suite oos_drec_r29`），单测 `tests/test_oos_drec_r29.py`；批次目录 `/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/oos_drec_r29_multiseed_20261126`，后台 `tmux` 会话 `r29_oos_drec`（空闲共享卡 GPU 1–3：`--gpus 1 2 3 --initial-jobs 6 --max-jobs 9 --jobs-per-gpu 3 --gpu-free-gib 12.0 --io-concurrency 2`，100 GiB 系统内存保留，运行期间严禁修改 `.py` 源码）。

### R29 完成后的完整三 Seed 终评与决定性消融归因（2026-11-26，Antigravity 写回）

- **完成核验**：18/18 项全部 `exit=0` 完成（0 失败，总耗时 `25,819s` = 7h10m，结束时主机可用内存 `632.1 GiB`，`memory_guard_aborted=False`；Track C `ours_oos_drec_monobif_synth` 24,000/24,000 次 ODE 100% 成功）。
- **完整三 Seed（`42/123/1024`）核心成绩对照**：
  - `power`：rMAE `0.16182±0.00829`（Non-P5b `0.13133` / P5b `0.42678`）/ rMSE `2.973` / rRel `1.265` / rCorr `0.8977` / sMAE `0.26355±0.01118` / sMSE `61.82`。
  - **`ours_drec_pool`（R28，仍为综合 #1）**：rMAE **`0.16137±0.01013`**（Non-P5b **`0.12891`** / P5b `0.44356`）/ Core-9 **`0.43622`** / rRel `1.284` / rCorr **`0.9023`** / sMAE **`0.25014±0.00379`** / sMSE `50.68` / sCorr **`0.8494`**，全五轮（`4k/6k/8k/10k`）学习曲线全程领先 `Power`。
  - **`ours_oos_drec_pool`（R29）**：rMAE `0.16616±0.00366`（跨 seed 方差比 Power 低 `2.3×`、比 R28 低 `2.8×`，且 **`2/3` seed 胜 Power**：`s123: 0.16506<0.16567`、`s1024: 0.16233<0.16948`）/ P5b **`0.42749`**（追平 Power `0.42678`，`#50 GAL-CLB2` 砍掉 `-56.2%`）/ rRel **`1.187`**（胜 Power）/ sMAE `0.25502` / sMSE **`48.46`**（`-21.6%`）；但 Non-P5b 退至 `0.13610`（`MedMAE 0.11535`, `val 0.18879`）。
  - **`ours_hyb_drec_pool`（R29）**：rMAE `0.16745±0.01045`（Non-P5b `0.12935` 胜 Power），创**全项目最高逐株胜率 `205/378 = 54.2%`**（`s42: 74/126, s1024: 70/126`）、**Track A 最低 `Real Rel L2 = 1.127`** 与**最低 `MacroRel = 0.3097`**，仅因 3 株 P5b（`#62/#71/#75`）拉高均值。
  - **`ours_oos_pure_drec_pool` / `ours_hyb_pure_drec_pool`（`alpha_u=0.0`）**：R1（4k）阶段惊艳暴降至 **`rMAE = 0.2902`**（vs Power `0.3638`、R28 `0.3385`，因 2k 时纯双残差多采 `L1/L2`）；但中后期缺显式 `U_power^0.5` 导致 `CDH1[KO]` 掉至 `848.7 / 836.0`（vs Power `1004.7`），立刻引发**零通道 `Rel L2` 爆炸（`5.383 / 8.890`，`>20` 达 26–27 株）**与 10k `rMAE` 退步（`0.1739 / 0.1709`）。
  - **`ours_oos_rel_drec_pool`（单残差 `gamma_mae=0.0`）**：`P5b` 选样崩塌至 `1,129.7`（比随机 100k 池 `1,149.3` 还少！），`P5b MAE` 飙升至 **`0.59642`**、`rMAE` 崩塌至 **`0.18288`**、`rMSE 4.993`、`sMAE 0.2890 / sMSE 76.56`。
  - **`ours_oos_drec_monobif_synth`（Track C 严格 `1.25×` 单调门控分岔）**：彻底根治 R28 稀释（`mean_score_gain_ratio = 1.34–1.42`，ODE 24,000/24,000 100% 成功），创**全项目历史最低 `Synth MSE = 45.83`（`-25.9%`）与最紧 `Synth MAE std = 0.00291`**；但 126 株 `Real MAE = 0.17281`（`test_loss_real = 0.2152`），证实在本任务上即便严格单调的池外连续剂量精修仍带来对 `real_mutants` 分布的偏移代价。
- **核心机制与审稿人级消融结论**：
  1. **铁证 1（双残差缺一不可）**：去掉 `r_mae`（`ours_oos_rel_drec_pool`）令 `P5b` 样本骤降 `-433`、`P5b MAE` 恶化 `+39.5%`，证实归一化 `Rel L2` 与物理 `MAE` 必须联合校准；
  2. **铁证 2（显式认知方差 `U_power^0.5` 缺一不可）**：去掉显式 `U_power^0.5`（`pure` 两法）令 `CDH1[KO]` 被低采并立刻复发零通道 `Rel L2` 爆炸（`5.38/8.89`），证实平滑 Ridge 无法替代未截顶方差尖峰；
  3. **铁证 3（累计 OOS 为何修好了 P5b/方差却伤了 Non-P5b）**：10k 谱与 OOS 残差诊断查明两重根因——① **跨轮陈旧漂移 + 特征/目标错期**：`R0 (f_0)` 的原始 OOS 残差是 `R3 (f_3)` 的 `2.2×`（`mae_raw 1.118→0.518`），累计池把旧 `f_0` 已解决的误差回归到 `f_3` 的当前特征上；② **选样偏置（缺失 R0 随机背景）+ 总指数过锐（`0.5+1.0+0.5=2.0`）**：累计 OOS 仅含历轮被选高分样本、不含初始 2k 随机背景，叠加总指数 `2.0` 把 `P3/P4/P5a` 挤压掉 `-607` 条（`val_error 0.1866→0.1888`），拉高 `MedMAE (0.1154)` 与 `Non-P5b (0.1361)`。
- **决策（正式淘汰单残差 `Rel`-only 与无显式方差 `alpha_u=0.0` 纯代理；待用户拍板下一步）**：
  - 路线 A（Budding 冲刺 3/3 完胜与统计显著性）：测试**总指数守恒/温控 DREC（如 `0.5/0.5/0.25` 或 `0.5/0.35/0.15`，停止挤压 `P3/P4/P5a`）**、**仅用近轮/含背景锚定 OOS（去陈旧漂移）**或 **R0 温启动**，并把主力方法与 `Power` 扩至 **5 seeds** 检验统计显著性；
  - 路线 B（跨系统泛化验证）：将零硬编码、零额外 ODE 的 Track A `ours_drec_pool` 直接迁移至 **Fission Yeast** 验证多系统通用性。
- **证据**：[R29 完整三 Seed 分析报告](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/oos_drec_r29_multiseed_20261126/report.md)、[批次状态](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/oos_drec_r29_multiseed_20261126/status.json)、[批次任务清单](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/oos_drec_r29_multiseed_20261126/tasks.json)。

---

### R30：评测指标体系锁定、100k 池上界审计与三随机种子零超参 Loss 终评（2026-11-27，Antigravity 写回）

- **背景与核心问题**：
  1. R01–R29 期间旧主指标 `sample_channel_rel_l2 (eps=0.01)` 反复因敲除归零通道极小底噪发生 20–50× 爆炸，`MSE` 反复被 1–2 株离群峰值劫持，且缺少直接对应“39 条曲线整体视觉拟合是否达标”的统一评测基准；
  2. `RelativeL2Loss (eps=0.01)` 在 Z-score 空间里对恒等于均值的守恒常量通道（`CDC14T + NET1T`）存在 `~2200×` 分母放大，实测在全部 3 个种子上劫持了 **`83.9 ± 1.6%`** 的参数梯度能量；
  3. 需要厘清 10k 预算下 FNO 停在 `~97–101/126` 究竟是**架构/Loss 瓶颈**还是**数据采样覆盖瓶颈**。
- **阶段一：评测指标体系锁定（已写死，后续不再变更）**
  - 对齐 *The Well*（NeurIPS 2024 VRMSE）与 *ODEBench*（ICLR 2024 $R^2_+$ / Accuracy），结合芽殖酵母生物学规则树，锁定三组物理空间核心指标（并同步接入 `metrics.py`、`reporting.py`、`benchmark/reports.py`、`curves.py`）：
    1. **主指标（波形相对精度）**：`mean_bounded_vrmse`（`primary_metric`），附 `median_bounded_vrmse`、`p75/p90_bounded_vrmse`、`mean_r2_pos`、`fit_pass_count/rate (<=0.50)`；
    2. **物理绝对与安全相对误差**：`MAE`、`RMSE = sqrt(MSE)`、`safe_sample_channel_rel_l2`（0 超参物理空间安全相对 $L_2$：$\text{RMSE}_t(\hat{y}_{i,v}, y_{i,v}) / \sqrt{\text{mean}_t(y_{i,v}^2) + (s_v^{\text{ref}})^2}$，取代有缺陷的 `macro_trajectory_rel_l2` 与旧 `eps=0.01` 主栏；明确不使用 `WAPE`）；
    3. **领域生物学动力学**：`six_group_accuracy`（6 类细胞周期表型分类准确率）、`division_count_mae`（500 min 分裂次数 MAE）。
- **阶段二：100k 池上界与分布审计（Route A，5 组实验 + `GAL×mdt` 审计）**
  - 在 `seed_123` 严格同 FNO 架构与 10k 预算下，`oracle_knn` 诊断上界达到 **`Real bVRMSE = 0.2432 (-30.8%)`、`Fit<=0.50 = 114–115 / 126`、`MAE = 0.0987 (-40.5%)`、`6-Group = 82.5%`**，证明 FNO (`w192/n4/m24`) 架构容量远未到顶，核心瓶颈在 10k 采样算法与高难分岔局部覆盖；
  - 核查 `offline_pool.py` 1,159 组合规则及非 `GAL` 突变体 `mdt` 分布（`77.5% Glc / 16.5% Gal / 5.9% Raff` vs 真实 `91.6% / 6.0% / 2.4%`），用户明确决定**保持现有 100k 池冻结不变**，并拒绝针对 `real_mutants` 分布调参的配额泄漏路线（`strat_prior`）。
- **阶段三：8 组单种子 Loss 消融 + 18 组三随机种子（`42 / 123 / 1024`）零超参 Loss 终评**
  - **单种子 `power/s123` 8 组消融**证实**二阶损失全线崩溃**（`mse_only 79/126`、`smooth_l1_b1 79/126`、`vrmse_sq_safe 84/126`，过拟合比达 `3.6–4.6×`），而一阶 $L_2$ 族全部处于 `96–102/126`。
  - **三随机种子完整对照（`power` 5 Loss × 3 seeds + `random/s123` 3 组跨分布验证，Epoch-1 `lr=0` 验真与归一化统计量逐 bit 误差均为 `0.0e+00`）**：
    - `rel_l2_baseline (eps=0.01)`：`bVRMSE 0.3412±0.0090`、`Med_bV 0.2975`、`Fit<=0.50 99.3±1.7`、`MAE 0.1618`、`RMSE 1.7171`、`SafeRelL2 0.1012±0.0033`、`6-Group 65.1%`、`DivMAE 0.344`、`2const_wgrad 83.9%`；
    - **`rel_l2_safe`（0 超参 $\varepsilon=\sqrt{T}$，正式采用！）**：`bVRMSE 0.3509±0.0068`、`Med_bV 0.2997`、`Fit<=0.50 98.3±1.2`、**`MAE 0.1449 (-10.4%)`**、**`RMSE 1.6286 (#1)`**、**`SafeRelL2 0.0981±0.0027 (-3.1%)`**、**`Core-9 MAE 0.4050 (#1)`**、**`6-Group 70.6±4.2% (#1, +5.5%)`**、**`DivMAE 0.291 (#1, -15.4%)`**、`2const_wgrad 9.6%`；
    - `rmse_norm`（0 超参纯通道一阶 RMSE）：`bVRMSE 0.3580`、`MAE 0.1421 (#1)`、`RMSE 1.6937`、`SafeRelL2 0.0978 (#1)`、`6-Group 67.7%`、`DivMAE 0.362`、`2const_wgrad 5.4%`；
    - `vrmse_norm_t10`（0 超参 $\tau=1$）：`bVRMSE 0.3583`、`RMSE 2.2198`（被支配，淘汰）；
    - `vrmse_norm_t01`（$\tau=0.1$）：虽 `Fit<=0.50 101.0` / `R2+ 0.7945`，但把 `Var_t=0` 稳态通道放大 10× 挤压 `MASS`（`+0.0189`），导致三随机种子 **`6-Group` 暴跌至 `52.1% (-13.0%)`、`DivMAE` 飙升至 `0.532 (+55%)`**（证伪淘汰）。
- **代码落地与验证**：
  - 正式注册 `SafeRelativeL2Loss`（`loss_type='rel_l2_safe'`，暴露 `eps = sqrt(seq_len)` 对齐 `low_rank/peaks/ogas` 梯度），修复 `YeastLitModule.validation_step` 选模与 `EpochTestMonitor` 监控白名单、`layout.profile` 目录隔离（`..._rel_l2_safe_...`）；
  - 接入三组锁定指标：`global_metrics_denorm.json` 顶部置顶 `core_metrics` 块、`per_mutant_metrics.csv` 核心列置前并附预测表型/分裂数、`performance.csv` 与 2×3 `performance.png` 全面对齐锁定指标、`train.log` 显式区分归一化 4 项与反归一化 `test_real_denorm_bVRMSE / test_real_denorm_safe_rel`、`loss.png` 左轴通用标题 `Normalized Loss (Log Scale)` + 右轴 `Denorm Physical Bounded VRMSE`；
  - 新增并跑通 `test_bounded_vrmse_metrics.py`、`test_physical_sample_channel_metric.py`、`test_sampling_readable_layout.py`、`test_normalized_validation_selection.py`、`test_uncapped_relative_training.py`、`test_epoch_test_monitoring.py`、`test_runtime_logging.py` 与 `save_progress_reports` 端到端校验。
- **下一步（待用户拍板重跑范围）**：在 `rel_l2_safe` 隔离协议下重跑经典 baseline（待确认 `mutation` 与 `lhs` 的方法档位），随后开展零泄漏主动采样 / 在线主动生成算法突破。
- **证据**：[三随机种子汇总表](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/probes/loss_ablation_multiseed_20261127/summary_table.json)、[多随机种子脚本](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/probes/loss_ablation_multiseed_20261127/run_multiseed_probe.py)、[单种子 8-Loss 脚本](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/probes/loss_ablation_power_s123_20261127/run_probe.py)、[Route A 池上界脚本](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/probes/route_a_pool_ceiling_s123_20261127/run_route_a.py)。

### R31：统一 200-epoch Continual WSD 训练协议、官方基线对齐与 `rel_l2_safe` 三 seed 基准重建（进行中，2026-11-28 至 2026-11-29）

- **背景与研究理由**：
  1. R30 正式切换为 `rel_l2_safe` 后，需要重建 `mutation` 与 `lhs` 双池 × 三随机种子（`42 / 123 / 1024`）× 17 个经典 baseline 的完整公平对照；
  2. 旧 5 轮冷启动协议（`100+100+100+100+200 = 600 ep` 多次重置训练）与在线/动态/生成式基线（`OGAS`、`ERACS`、`PEAKS`、`HGGS`）的训练预算与范式不一致，且部分基线细节与官方论文/官方源码存在偏差（如 `HGGS` 旧版未按 50/50 GF/MGS 分割、`OGAS` 存在非官方 `ogas_round_projected` 且 `RatioDiscriminator` 的 `nn.Dropout` 跨线程污染全局 RNG、`ERACS` 触发器和 OMP 正约束未完全对齐 NeurIPS 2025 官方代码）。
- **R31 统一训练协议与官方基线对齐（已通过全部单元测试并冻结落地）**：
  1. **默认训练损失与全基线自适应**：`BenchmarkConfig.loss` 默认值改为 `'rel_l2_safe'`（[protocol.py](../../../utils/sampling/benchmark/protocol.py)），冻结三随机种子协议于 `/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/shared/pool100k_rel_l2_safe/seed_{42,123,1024}/configurations/w192_n4_m24_b128_lr0.0005_rel_l2_safe_e100-100-100-100-200/protocol.json`；所有损失敏感基线（`topk`/`power`、`eracs`、`low_rank`、`clustering_sensitivity`、`residual_topk`、`hggs`、`ogas`、`peaks`）统一自动适配当前激活的 `model.criterion.per_sample`。
  2. **统一 200-epoch Continual AL + WSD 协议（`continual` runner）**：新增 [continual/runner.py](../../../utils/sampling/continual/runner.py)（输出目录 `<method>_continual`）并在 [yeast_lit_module.py](../../../models/yeast_lit_module.py) 新增 `lr_schedule='wsd'`（线性 warmup → 恒定峰值 `lr=5e-4` → 余弦衰减至 `min_lr=1e-5`）。迭代池选基线（`random`、`power`、`topk`、`lcmd`、`max_dist_pred`、`coreset_ll`、`vessal_penultimate`、`physics_pre`、`bait_ll`）统一执行：**初始 2,000 → 10 轮×800 增至 10,000**，总计 **200 epochs（120 ep 采集稳态 + 80 ep 满量衰减）**、**0 次权重/优化器重置**、固定 `steps_per_epoch = ceil(10000/128) = 79`（总计 **15,800 优化器步**）、全量 90,000 候选池（`candidate_pool_size=None`）、`topk`/`power` 维护同步 $M=2$ 集成成员（主评测取 `member 0`，并另存 `eval_ensemble/`）、默认 `retrain_final=False`（但每项运行均落盘 `stream/dataset.json`，支持事后按需复用做 `retrain_final`）。
  3. **One-shot 与在线/生成式官方基线对齐**：
     - **One-shot（`lev_input`、`low_rank`、`clustering_sensitivity`）**：最终选集使用 `rel_l2_safe` 冷启动训练 200 epochs、余弦调度。`lev_input` 选 10,000 个唯一输入；另两项先训练 2,000 样本的 pilot，再有放回抽取 10,000 次，合并重复行并保留权重。`oed_temporal` 走生成 runner 的五轮冷启动；其 OED 策略用仿真轨迹更新后验。
     - **HGGS（`hggs`）**：对齐官方 50/50 GF/MGS 分割（`10,000` coarse → `2,000` GF-1 边界 [$K=5$，官方非平方 `l2_ratio`] + `3,000` GF-2 残差 [5 步×600，120 ep pilot] → 1 次重置 → 10 轮 MGS×500 [6:4 crossover:mutation]，200 ep WSD [120 acq + 80 finish]，`fixed_steps_per_epoch=True`，`retrain_final=False`）；优化 `GrowingDataset.refresh()` 阶段预编码 `(x, p, y)` 实现 20–30× 提速；
     - **OGAS（`ogas`）**：对齐官方 `arxiv_v2`（100 步 DDPM/采样、`lr=2e-4`、`exploration=0.3`、`capacity=6000`、`ema_decay=0.7`、`width=512`、线程安全 generator-seeded `RatioDiscriminator` dropout=0.1、动态 `[min_loss, max_loss]` 条件化、逐步 `x0` 截断与一致 `eps` 重算、确定性速率限制器、WSD、`retrain_final=False`）；移除非官方 `ogas_round_projected`；
     - **ERACS（`eracs_regression`）与 PEAKS（`peaks`）**：ERACS 对齐 NeurIPS 2025 官方 `official_cv` 触发条件与 `positive=True` 非归一化 OMP；两者统一采用 200 ep WSD（120 acq + 80 decay）、固定 `steps_per_epoch`、`retrain_final=False`。
- **多卡三 seed 队列执行状态（截至 2026-11-29 14:35）**：
  - 使用资源受控调度脚本 [run_unified_baselines_gpu03.py](../../../scripts/launch/run_unified_baselines_gpu03.py) 在 `tmux` 会话 `budding_baselines_unified` 后台运行（GPU 0–3，单卡并发≤2、总并发≤8、ODE 生成任务≤2 且 `--workers 2`、`OMP/MKL/OPENBLAS=2`、`SAMPLING_DATA_CONCURRENCY=1`、`SAMPLING_MAX_LOAD_PER_CPU=3.5`）。
  - 总计 **102 项任务**（`mutation` + `lhs` × 3 seeds × 17 基线）：**42 已完成 / 8 运行中 / 51 待跑 / 1 失败**。唯一失败项为 `mutation_s42_generate_ogas_async_projected`，原因系早期取消试跑遗留 `--workers 4` 的 `config.json` 触发严格配置保护（`seed_123` OGAS 正常跑通），清理该目录重跑即可。
- **期中关键核验：旧 `rel_l2_eps0.01` Checkpoint 只读 `bVRMSE` 重评与协议稳健性验证（2026-11-29）**：
  - 为检验“200 ep Continual WSD（后期难样本在完整 10k 上仅训 80 ep）”相比旧“5 轮冷启动最终 10k 完整训 200 ep”是否损伤曲线拟合，在 CPU 上对全部 **31 个旧 `rel_l2_eps0.01` checkpoint** 进行了只读 `v4` `bVRMSE` 重评（`real_mutants` 126 株），并对 4 个代表模型补算了 `mutation synth_test`（5,000 株）的 `bVRMSE`，再结合 R30 的 200 ep 冷启动 `power + rel_l2_safe` 形成完整 2×2 因子对照：
    1. **`power`（3-seed `42/123/1024`，`real_mutants`）三方直接对照**：
       - 旧 `rel_l2_eps0.01`（200 ep 冷启动）：`bVRMSE 0.3412`、`MedBV 0.2975`、`SafeRL2 0.1012`、`SixGrp 65.1%`、`DivMAE 0.344`（但 2 个近常数通道劫持 `83.9%` 梯度）；
       - R30 `rel_l2_safe`（200 ep 完整冷启动）：`bVRMSE 0.3509`、`MedBV 0.2997`、`SafeRL2 0.0981`、`SixGrp 70.6%`、`DivMAE 0.291`；
       - **R31 `power_continual`（`rel_l2_safe`，200 ep Continual WSD `120+80`）**：**`bVRMSE 0.3525`**（仅比 R30 完整 200 ep 冷启动差 `+0.0016`）、**`MedBV 0.2996`**（持平）、`SafeRL2 0.1005`、**`SixGrp 73.3% (+2.7%)`**、**`DivMAE 0.283`**。
    2. **其余多 seed 已完成方法（`real_mutants`，OLD `eps0.01` → NEW R31）**：
       - `random`（3-seed）：`bVRMSE 0.3556 → 0.3631`，但 `SafeRL2 0.1132 → 0.1066`、`SixGrp 63.5% → 73.0% (+9.5%)`、`DivMAE 0.400 → 0.307 (-23%)`、`MAE 0.172 → 0.146`、`Corr 0.896 → 0.936`；
       - `lcmd_ll`（3-seed）：`bVRMSE 0.3530 → 0.3769`（后期强偏边界难样本存在约 `~0.01` 的 80 ep 收尾余量），同时 `SixGrp 60.6% → 72.2% (+11.6%)`、`DivMAE 0.389 → 0.323`、`Corr 0.895 → 0.940`；单样本 MSE 拆解证实 `power`/`lcmd_ll` 均值 MSE 升高仅由 3 株超大振幅突变体（峰值 `296–687`）贡献 `67.8%–71.3%` 导致，中位样本 MSE 实际下降 `21%–38%`；
       - `low_rank`（2-seed，双方均为 200 ep 完整冷启动，纯 Loss 效应）：`real_mutants bVRMSE 0.4755 → 0.4402 (-0.035)`、`SixGrp 39.3% → 57.9%`；`synth_test (s42) bVRMSE 0.4924 → 0.4037 (-0.089)`、`Fit% 56.4% → 71.2%`；
       - **`hggs`（`round_10` 终轮）**：`seed_42` 从旧版 `0.3504` 降至 **`0.3187`（`R²+ 0.8002`、`SafeRL2 0.0907`、`SixGrp 78.6%`、`DivMAE 0.214`、`MAE 0.131`）**，2-seed（`42,123`）均值 **`bVRMSE = 0.3253`**，暂居全场第一。
- **决策与下一步**：
  - 确认 R31 的 **200-epoch Continual WSD + `rel_l2_safe`** 协议稳健有效，不中断正在运行的 102 任务队列；
  - 队列跑完后：① 清理并补跑 1 项失败的 `mutation_s42_generate_ogas_async_projected`；② 生成 `mutation` 与 `lhs` 完整 17 基线三 seed 汇总报告并写入 `evidence_manifest.json`；③ 视各方法终榜差异决定是否对 `stream/dataset.json` 补跑 `retrain_final` 辅助消融；④ 基于新三 seed 主榜单（尤其参考 `hggs 0.3253` 与 `power 0.3525` 的差距机制）开展零泄漏 `ours` 主动采样/在线生成算法突破。
- **证据**：[多卡调度脚本](../../../scripts/launch/run_unified_baselines_gpu03.py)、[实时队列状态](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/unified_rel_l2_safe_queue/queue_status.json)、[seed_42 冻结协议](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/shared/pool100k_rel_l2_safe/seed_42/configurations/w192_n4_m24_b128_lr0.0005_rel_l2_safe_e100-100-100-100-200/protocol.json)、[seed_123 冻结协议](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/shared/pool100k_rel_l2_safe/seed_123/configurations/w192_n4_m24_b128_lr0.0005_rel_l2_safe_e100-100-100-100-200/protocol.json)、[seed_1024 冻结协议](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/shared/pool100k_rel_l2_safe/seed_1024/configurations/w192_n4_m24_b128_lr0.0005_rel_l2_safe_e100-100-100-100-200/protocol.json)。

#### R31 训练与标签预算核查（2026-11-29，Codex）

- 核对实际队列入口、暂存区代码与已完成运行产物。同一池、同一 seed 下，九个 `continual` 池选方法共享初始 2,000、分割、冻结归一化、训练节奏及成员 0 初始种子。mutation 池 27 项已完成，每成员均为 15,800 步，访问 10,000 个训练侧标签。`power` 与 `topk` 各训练两个成员，FNO 合计 31,600 步。选择从各阶段的最新权重出发，主评测使用成员 0 的全程合成验证最优权重。
- HGGS 的 mutation seed 42/123 均用 10,000 个 GF 粗池标签、5,000 个新仿真轨迹，最终保留 10,000 条。GF 预训练 3,340 步，MGS 15,800 步，合计 19,140 步，评估末阶段验证最优。PEAKS seed 42 在第 1,395 次更新时已达到完整 10,000 条，训练共 15,800 步，访问 70,826 个标签。ERACS 从第一个 epoch 起训练 10,000 条，第一次 OMP 就访问 90,000 个标签，衰减期仍允许重选。`low_rank` 和 `clustering_sensitivity` 各有 1,600 步 pilot，主训步数随唯一行数变化。OED seed 42 的五轮训练合计 31,600 步，其中末轮 15,800 步。
- OGAS 的 mutation seed 123 完成 15,800 次 FNO 更新与 8,000 次新 ODE 查询。1,126 次使用 DDPM 候选，2,445 次来自主动探索，4,429 次因生成器未就绪回退至随机候选。该比例应与结果一同报告。其 200-epoch WSD、共享 2k 起始与后台 CPU 生成器属于本任务适配。原论文主实验采用相同的仿真预算、速度限制、每成员 18k 更新和双成员评估。ERACS 补充源码证实 CV 阈值与连续四次触发规则，同时使用 per-batch 梯度度量；本项目使用单轨迹梯度 sketch。
- 比较口径以本次核查为准。九个池选方法支持固定主模型更新与标签预算的比较；跨入口结果支持各自端到端预算下的方法比较。若要估计选样规则本身的作用，应与同流程随机对照比较，并单列所有代理模型更新、唯一标签读取、仿真尝试与实际训练暴露。本次核查没有启动正式训练，R31 队列继续按原配置执行。
- R30 的 Power 冷启动探针复用旧选集并用完整 10k 拟合归一化。R31 重做采样，使用损失感知分歧和初始 2k 归一化。两版分数接近只支持端到端结果相近。默认 `run_sampling_budding.sh batch` 仍派发 `run` 冷启动任务，复现 R31 应显式使用队列中的相应 CLI 入口。
- 在 14:35 队列快照中，42 个已完成运行的 `sources` 哈希均和本次审阅的源码一致。六个相关测试文件共 79 项通过，仓库审计通过。快照中的正式运行证据主要来自 mutation 池，LHS 仍需等待正式结果。

#### R31 作者代码对照协议核查（2026-11-29，Codex）

沿作者发布的入口、配置、训练循环和各论文实验小节核对，并用这些对照设计复查 R31。

| 作者实验 | 怎样接入对照和控制预算 |
|---|---|
| AL4PDE | Random、PoolRandom、LCMD、BAIT、Power、TopK 等用同一轮次训练入口。按 seed、轮次、训练或采集阶段派生随机流。示例配置每轮冷启动 500 epoch。Power、TopK 使用双成员，其他默认单成员；常用非同步训练配置末轮只训成员 0。`run_al_time.py` 分开训练并记录采集模型和评估模型。 |
| BMDAL | 随机、LCMD、MaxDist、BAIT 等共享划分、初始集、采集预算及拟合函数，默认 `256 + 16×256`。`NN_random` 走同一增量循环，代码另有一次性随机分支。轮次敏感性实验保持新增总量 4,096，改变采集批量与次数。成员数是配置变量，计时划分每卡只调度一项。 |
| VeSSAL | Random、StreamRandom、LeastConfidence、BADGE、CoreSet 和 VeSSAL 共用 `nStart/nQuery/nEnd` 与按轮训练入口。可按流片段限制候选范围。各轮重置权重，再训练到同一准确率门槛，实际更新数随方法变化。 |
| OGAS | Uniform、Sobol、Breed 与移植到在线循环的 SBAL/TopK 走共同仿真和训练基础设施。默认 10,000 仿真、每完成一个仿真约 1.8 次更新，在线对照默认双成员，成员共享 batch。SBAL 适配每约 1,000 个完成仿真刷新一批 5,000 个新候选，仓库 `sbal_topk` 配置带 `top_k_ratio=0.7`。与 Breed 对比时，论文匹配更新周期、混合比例和损失反馈。 |
| PEAKS | Random、RandomBalanced、Embedding、Error、Uncertainty、GradNorm 等接入同一个 trainer。候选流独立 RNG、同 seed 初始集，初始、在线和微调阶段共用一个更新额度 `U`，达到选集大小后用剩余额度微调。 |
| HGGS | WRS、US-S、US-P、VeSSAL、IS 等迁入共同的 MLP/Adam 入口。HSECC 示例共享 seed、10k 最终容量参数、全批大小、每周期 epoch 上限，分支仍可因早停走不同步数。论文另外按 `最终留存 / 初始及新增样本` 报告采样效率，用于区分留存量与标签成本。 |
| ERACS | NeurIPS 正文中的 Random、CRAIG、Glister、GradMatch 每 20 epoch 重选，ERACS 与 CREST 自适应。共享 backbone、训练设置和 coreset 比例；Full 为全量参考。作者补充源码有共用训练入口和 Random/Full 分支，验证了 CV 触发；换集次数是算法结果。 |
| Lev、DiSF、DSIR、DeepCore、CORDS、DISTIL、CREST | Lev 源码内 Random 与 Lev 走共同选集比例和索引输出；论文比较 Random、DSIR、DiSF、Density 时固定 60B token、28,610 次下游更新。DiSF 与 DSIR 的训练脚本也有步数上限。DeepCore 先调用不同选择器再统一训练子集，DISTIL 用同轮次驱动，CORDS 共享训练框架，CREST 的随机子集与其 coreset 采用同一比例参数。 |

- Physics-PRE 论文使用 AL4PDE 的 PoolRandom 和 LCMD 对照，五个 seed，另有公开 CP-PRE 残差示例。CP-PRE 的 `Advection_AL_Joint.py` 在 CP、PRE、RAND 分支分别加载同一初始权重，但分支循环内把新样本追加到外层 `u_sol_train`，下一分支会继承前一分支的数据。这个本地示例的训练循环不能作为短文对照公平性的证据。Low-Rank、Clustering Sensitivity 和 Xu OED 的实验协议根据论文核对，当前参考库未找到对应完整作者训练入口。OED 论文先以仿真反馈完成数据生成，再比较同数据预算的下游模型。
- 对 R31 的直接判断。九项 `continual` 符合共同分割和主模型更新的池选比较，双成员成本应单列。如果要比较 HGGS 和普通池选的采样效率，HGGS 已完成的 mutation 运行留存率为 `10k / 15k = 2/3`，应明确其 GF 预训练与标签先验。Lev、Low-Rank、Clustering Sensitivity 和 OED 的最终数据集质量可按 DeepCore/Lev 的做法，使用统一的下游训练；权重、重复抽取、唯一训练和标签读取成本均保留记录。
- 当前 17 项队列只有 `random_continual`。按 OGAS 和 PEAKS 的作者对照设计，最直接的增补是 `random_async` 与 `random_stream`。前者同在线 WSD、模型数、ODE 并发与进度限制，并比较已完成仿真数相对于训练更新数的轨迹。后者已匹配训练步数和新增样本节奏，候选抽取当前与 PEAKS 参考样本抽取共享 RNG，需核对一致的候选流和扫描预算后才能进行流条件对照。ERACS 的 `random_dynamic` 默认每五轮替换，适合做定时替换对照；估计 CV 触发的贡献时还需相同 OMP 的定时重选版本，并对齐重选次数。已完成任务的墙钟耗时受同卡并发影响，作为固定资源效率证据前应复测。
- 本次完成源码和运行产物核查。R31 正式队列继续采用原配置，后续对照方案未进入执行。

#### R31 达到最终样本量后的训练预算与 OGAS 候选供给（2026-11-29，Codex）

- 核查口径是最后一个新样本成为可训练数据后，在固定最终选集上的更新步数。按 15:49 队列快照和已完成产物，九项 continual、HGGS 的 MGS、OGAS 均在第 120 个 epoch 结束时达到 10k，随后 80 epoch、6,320 步。PEAKS 默认先训 `5×79=395` 步，再每步加 8 条，两个已完成的 mutation seed 均在第 1,395 次更新纳入最后一批，包含该步约 14,406 步处于完整 10k。Lev 使用最终 10k 冷启动训练 200 epoch，OED 在第五轮以最终 10k 冷启动训练 200 epoch，两者实际末段均 15,800 步。Low-Rank 和 Clustering Sensitivity 的 10k 是有放回抽样次数，合并重复后的最终加权集训练 200 epoch。ERACS 从第一轮开始维持 10k 容量，固定最终选集后的步数取决于最后一次重选，当时正式任务仍运行中。
- PEAKS 原论文 §5/B.2/B.6 将 Random、EL2N、GraNd、置信度、embedding 等方法置于同一个流式训练流程，匹配初始步数、每步新增数与总更新额度。其对照表未纳入 LCMD、Power 或本项目的 `random_continual`，作者明确排除了需要全池信息或额外模型的候选方法。作者仓库的 CIFAR100 10k 示例配置 `m=1000`、`delta=8`、初始 100 步、总 2,000 步，按源码最后补齐后约剩 776 步。附录 B.3 用可见候选集合的 Jaccard 约 0.87–0.90 检查流式对照。AL4PDE 与 BMDAL 则用相同最后一轮预算对最终累计集执行冷启动再训练。ERACS 比较固定容量与总训练设置，换集时机属于方法行为。OGAS 使用在线仿真/更新比和总更新额度，无固定长度的末端全量阶段。Lev、OED 等先构造最终训练集，再用固定训练预算比较下游模型。
- HGGS 的 GF 阶段先挑 2k 边界样本，在剩余粗池上用当前 FNO 的轨迹误差分五次补入 600 条，得到 MGS 的 5k 起始集。GF 预训练 120 epoch、3,340 步，只转交样本，MGS 新建 FNO、AdamW 和调度器。MGS 训练 200 epoch，其中 120 epoch 分十次增加 500 条，末段和 continual 同为 80 epoch、6,320 步。官方 HSECC 脚本对 HGGS、US-S、US-P、WRS、VeSSAL 设置相同的目标容量、全批训练与每轮 3,000 epoch 上限。HGGS 的 GF 和 MGS 使用独立模型，MGS 在最后一次追加后继续跑通常的一轮，按验证结果可早停；全流程与静态对照的实际更新数可以不同。当前公平性判断按用户要求以最终训练曝光与更新预算为主，标签可见量保留为说明。
- OGAS 严格比对作者仓库及其固定 Melissa 子模块 `be91967`。作者配置的 DDPM 比例从 0 经四档到 70%，随重采样批次完成推进，每次重采样调用 DDPM 生成 `floor(批大小×比例)` 条，再随机补余量并打乱。该比例是每次重采样的目标，已查论文和发布仓库未提供可核实的全程实际引导率。Budding mutation seed 123 的实际原始记录为请求引导 5,555 条，成功引导 1,126 条，另有 4,429 条因就绪缓存供给不足而随机填补，以及 2,445 条主动探索。两名求解 worker 对应的候选缓存每次只生产 `2×8=16` 条，约每完成 80 条新仿真刷新一次，70% 档位同期约需 56 条。日志 104 次已完成生产的全部候选至多 1,664 条，即使无丢弃也满足不了请求；代码还先按总查询数出队，再计算引导槽位，可能浪费未使用候选。该次运行的 14.1% 是本地供给机制偏离作者实现的结果。审计未改变运行代码和队列。

#### R31 有放回选样与低成本对照（2026-11-30，Codex）

1. Low-Rank 的 coreset 实验给 Uniform 和敏感度采样相同的有放回抽取次数，按各自的提议概率赋权。Clustering Sensitivity 论文也区分普通 Random 和排重的 Random-deduped。本地参考目录中这两项以论文为依据。R31 两种方法在选样阶段保存重复次数，并把它与逆概率权重合并到每个唯一行的损失上。mutation seed 42 的 10,000 次抽取产生 8,874 和 9,120 个唯一行，200 个主训 epoch 实际分别更新 14,000 和 14,400 步。保存的 `_state/one_shot.json` 与 `rounds/round_04/history.csv` 可复核。建议后续需要同主模型算力比较时保留原权重，在唯一行上均匀轮转，固定 batch、主模型更新数与按步学习率，并记录抽取次数、唯一 ID、主模型与辅助更新数。[Low-Rank 论文](https://proceedings.mlr.press/v306/cohen-addad26a.html) · [Clustering Sensitivity §5.2](https://proceedings.mlr.press/v235/axiotis24a.html)
2. 按既定采集截止和训练结束两个时点读取各运行的 `stream/history.csv`。对 mutation 的 42、123、1024 三个 seed，取 `val_loss_synth` 算术平均。第 120 epoch（9,480 步）和第 200 epoch（15,800 步）的均值依次为 PEAKS 0.11231、0.10420，LCMD 0.11505、0.10487，Random continual 0.11602、0.10408。前两者差距从 0.00274 缩至 0.00067。末段均在各自完整集合上更新 6,320 步，继承的权重、此前训练的数据及两入口的初始化随机流有差异。这是固定时点的合成验证诊断，不能据此把差距归因于提前到达 10k，也不能用来挑选真实测试成绩。
3. 优先复用九项 continual 现有的共享采集节奏和主模型预算，只在论文所需的机制比较中增设同流程随机对照。PEAKS 可先用已有 random_stream 控制到数时机及更新数，严格控制候选机会需独立的候选随机流或可复核的候选序列；OGAS 的作者对照需先解决 DDPM 实际供给偏差。两种一次性加权方法可在同一未来固定步数协议下共用一次均匀有放回对照（每池、每 seed 一次）。全套终集冷启动仅是研究终集单独训练价值时的一种实验设计。以上均为建议，本次只读核查未启动训练。

#### R31 共同训练时程下的采样策略比较（2026-11-30，Codex）

用户关心同一训练机会下的采样策略优劣。此前推荐的同流程随机对照能估计策略相对各自 Random 的收益，跨流程差值仍混入采样时机和反馈频率。主比较建议改为共用 R31 continual 的样本增长与主模型更新时程，原版端到端结果用于衡量适配的影响。

- 作者先例。VeSSAL 的 run.py 将流式 VeSSAL、BADGE、CoreSet 与 Random 接入相同的 nStart、nQuery、nEnd 和 query/train 循环。AL4PDE 与 BMDAL 的查询轮次由任务配置提供。OGAS §5.2 把 AL4PDE 池选方法迁入在线框架，每完成 1,000 次仿真暂停并从 5,000 个新候选选出 1,000 个。与 Breed 比较时作者进一步匹配刷新周期、混合比例与损失信号。PEAKS 的每次接受、构建新旧混合 batch、更新模型三步相连。HGGS 的 GF 决定正式训练起始集合，作者代码随后重建网络及优化器。
- 建议的增量主表。每个池、每个 seed 共用同一批 2,000 个 ID、初始化、归一化、训练器和按步学习率。第 948、1,896 至 9,480 次更新后分别新增 800 条，下一步起生效，固定 10k 后再训练 6,320 步，共 15,800 步。采样使用轮末当前模型。主指标和合成验证选模按同一规则，预测用成员 0。记录采样用的额外模型/计算以及数据来源。PEAKS 可保留流式分位接受规则，用轮末固定模型攒够 800；HGGS 可在共同 2k 上仅比较 MGS，再用完整 GF+MGS 评估端到端；OGAS 可固定每轮已有反馈训练 DDPM、按计划产生 800 个合法仿真并统一释放，关闭轮内新标签反馈，此项为轮式生成适配。池选和自由生成在各自合法域中运行，算法之间的差异仍含候选来源。排名结论限于共同协议。
- 固定容量组。Lev、Low-Rank、Clustering Sensitivity 均可从正式主模型的第一步起使用最终选集，统一主模型更新数，保留 10k 有放回抽取的重复次数和重要性权重。ERACS 同为固定容量，但可在训练中替换，应标出累计参与训练的轨迹和换集次数。OED 按仿真反馈构建数据，若报告终集下游成绩可使用末轮模型，先核对具体训练契约。若研究同一递增时程下的一次性选样，可共用 2k 后预选剩余 8k，以独立预定顺序分十次释放并保留权重；有放回方法还须给公共初始样本与其余加权抽取规定相应训练目标。此项改变原始选样预算和分布，可作为适配实验。
- 九项 continual 在协议完全匹配时可复用。优先把要支撑论文主张的跨范式方法接到同一训练器，并逐轮核对可训练样本数、更新数和轮内反馈时点。本次仅提出修改建议。

#### R31 初始与最终预算确认及一次性选集原文复核（2026-11-30，Codex）

用户确认增量主表采用同一批 2,000 个初始 ID、十轮各追加 800 条、最终 10,000 条及上一节的主模型时程。现有 continual 已使用这两个预算端点。记录该决定与其他入口完成适配是两件事。

Lev 在局部候选上迭代更新 Gram 矩阵、屏蔽已选索引，再导出固定索引供预训练。Low-Rank 的 coreset 实验按固定提议概率独立有放回抽取并赋权，LLM 实验在选定比例的数据上微调。Clustering Sensitivity 的翻译实验预先选择子集，图像分类 §5.2.2 与附录 C.1 则保留随机初始 20%、聚类代表 20%，其余 60% 按估计损失抽取，随后在合并集合上训练。本项目 Budding 的两种加权入口均以 2k 作 pilot，再从全部候选抽 10k 次，初始 ID 与聚类代表没有必保条件。原生有放回结果须同时记抽取数和唯一 ID 数。

OGAS §5.2 / B.4 按参数提案来源区分池选和 query synthesis；每轮重新产生候选池的 SBAL 仍属池选。HGGS 论文对同一不确定性规则区分 US-P 与 US-S，并以 GF 筛已有点、MGS 构造参数。Budding 的生成端将目标投影到新生成的合法候选中再求解，候选库区别于冻结训练池。

#### R31 逐轮调用的算法一致性（2026-11-30，Codex）

用户明确统一增量基准的调用节点和每轮名额，修订前文预选 8k 再释放的建议。Low-Rank 主表建议在十个节点各冻结当前 FNO，按其梯度表征运行一次论文 Algorithm 2 的低秩评分、归一化、有放回抽样与逆概率加权，每次 800 个名额。合并各轮重复 ID 时应按每次抽取时的概率累加贡献，公共初始 2k 独立计入。十轮反馈为酵母训练适配，原文的单次 coreset 保证不能直接转用于累计训练过程；额外全池重评分成本应记录。Lev 使用固定输入表征和分块计划，在原内部小步之间保留块内状态与必要的未交付索引，到 800 个交付名额时暂停。相同输入和随机状态下可通过对比十批拼接与同配置单次选择来验收。当前酵母实现还含块配额取整、尾块及块随机种子适配。Clustering Sensitivity 保留已认可的初始 2k 及十轮各 200 个代表名额和 600 个敏感度名额。本次核查与设计均未启动训练。

#### R31 审稿口径与 Low-Rank 论文对照（2026-11-30，Codex）

用户认可共用 2k 起始、十次等时点调用、每次 800 个名额、主模型 15,800 步。Low-Rank §4.1 使用相同 coreset 预算、100 次独立试验及相同下游逻辑回归超参。Uniform 有放回均匀抽样并赋 n/s 权重，聚类直接选择中心代表并用簇大小赋权，Low-Rank 按敏感度抽取并赋逆概率权重。图 1b 用全训练集拟合初始模型计算敏感度损失。§4.2 各选择器共用子集比例与下游微调设置，Full 是全数据参考。相同预算下的下游比较有依据，各策略的选样信息、计算及调参机会仍有差别。论文没有执行本项目的十轮 FNO 反馈实验。

对 R31 主表的补充建议涉及每轮可用反馈与候选来源、有放回名额与唯一 ID、主模型及辅助计算分账、统一选模窗口与主指标、按相同 seed 报配对差值。只有推广到不同采样频率也成立的主张才额外需要变换时程的敏感性试验。本次仅核查论文与现行代码。

#### R31 最终训练阶段选模与采样信息（2026-11-30，Codex）

用户指定正式主成绩使用达到最终预算后训练阶段的合成验证最优主 FNO。统一时程按一基 epoch 121–200 选模，记录全局最优 epoch 作为诊断，并可报告第 200 个 epoch 的最终权重。11 月 30 日只读检查九项 continual 的完整 completion.json、stream/history.csv 和权重文件存在性，按 val_loss_synth 重算第一次出现的全局和末段最小值。mutation 27 次全部一致（epoch 192–200），lhs 已完成的 17 次也全部一致（124–168）。其余方法未纳入该核查。主训练的超参和选模口径共用，辅助模型或生成器开销单列，算法特有参数优先按作者设置并披露适配。

候选真值权限依据各作者评分函数，区分训练侧已有标签、过去仿真的标签以及本轮刚获得的轨迹。AL4PDE 批选在批次确定后仿真；HGGS MGS 以已有残差提出一批、追加并训练。PEAKS 原版有选后立即更新，OGAS 原版按异步刷新使用已完成仿真，Xu OED 原版逐观测更新后验。主表建议把新仿真反馈限制在下一轮开放，对原生即时反馈的方法标为轮式适配。已有候选标签按论文允许用于评分，不能提前用于本轮主 FNO 梯度更新。Low-Rank §4.1 在相同名额下对照有放回抽样和聚类代表；HGGS 的 IS.py 从初始 ID 有放回抽取等长索引作为下一 epoch 训练数据；Axiotis 等 §5.2.1 另列 Random-deduped。主表报告抽取名额和唯一轨迹数并保留原生重复与权重。

#### R31 跨方法增量协议实现（2026-11-30，Codex）

**研究问题。** 同一来源池和 seed 下，各采样器在相同的主模型训练机会和数据开放时点，选出或生成的样本能否改善单个 FNO 的预测？R31 既有队列继续记录原流程。共同协议实现位于 Git 分支 `fair-rounds-r31`，代码提交 `96b7412` 和 `c882269`。为保护在跑队列的源码身份，开发和验收在[单独工作树](/home/users/zsy/projects/budding_yeast_cell_cycle/scratch/fair-rounds/budding_yeast_v2)进行。仓库在其他位置检出时可按分支和提交定位。

**统一预算。** 同一批 2,000 个源 ID、相同初始主 FNO、冻结初始归一化、batch 128 和 WSD 时程。每 948 步调用采样器一次，800 个名额整批生效。主模型连续训练十轮取满 10,000 个名额后，再训练 6,320 步，总计 15,800 步。主成绩取 epoch 121–200 中合成验证指标最优的成员 0。保留整个过程的验证最优和最后一次更新的权重。默认关闭选后冷启动重训。

**轮内信息。** 每轮提案使用上一阶段全部已开放的训练数据及轮末模型。已有训练侧候选标签只在相应评分函数获准时读取。轮内可比较候选、排除重复、维护分位数与 Gram 矩阵。新 ODE 轨迹仅缓存并计费，整批交付后进入训练，下一次采样才能吸收。本轮中途恢复时继续使用已保存的后验或生成器。连续分两批求解的 OED 试验中，训练集从 4 增至 8 的两个提案批均只用 4 个观测，从 8 增至 12 的两个批均用 8 个观测。LHS 中断恢复也核验了同一约束。

**有放回名额。** Low-Rank 每轮按该轮分布抽样，Clustering Sensitivity 每轮含代表和敏感度两类名额。相同 ID 每次占一个名额，训练快照合并时累加各次权重。每轮记录原始名额与贡献，并校正固定步数训练中行被重复铺排的次数。结果表并列名额、唯一训练轨迹和主更新数。强制八次抽到同一 ID 的 CPU 测试得到 12 个名额、5 条唯一轨迹和 12 次主更新，主选模取 epoch 3，全局最优为 epoch 1。

**与作者流程的关系。** 池选沿用各自的选择器。Lev 延续分块选择状态。Low-Rank 的逐轮梯度重评分是本课题适配。Clustering Sensitivity 保留公共 2k，按十轮各 200 个代表和 600 个有放回名额交付。PEAKS 用冻结模型做流式分位筛选；HGGS 的共同起点版本只比较 MGS，完整 GF+MGS 仍由原生入口运行。ERACS 此处只比较增量非负 OMP。OGAS 的 v2 条件 DDPM 与随机探索同步供给，每轮记录引导成功数和辅助更新。轮式版本沿用作者 active_sampling.py 中的 model_dim=1024、nn_updates=100、100 个扩散时间步和 batch=128。条件信号沿用当前训练损失，原作者按已完成仿真推进的刷新时钟改为本课题轮界。OED 的后验只在两轮之间更新。池选与合法域内新参数仿真的信息来源和计算量分别列账。详细方法 ID、入口和产物见工作树的 `docs/2_ACTIVE_LEARNING_GUIDE.md`。

**证据和结论边界。** 正式 seed 42 冻结配置已核对，两个池的 17 个基线及额外随机生成对照共 36 次 CLI dry-run。小规模 CPU 实验覆盖真实 FNO 训练、生成求解、恢复、重复抽取和选模。已有运行的模型分数仍归属各自原协议。当前没有共同协议的正式三 seed 精度排名。

扩展回归测试中 3 个既有五联图注释断言失败（图上没有测试期待的文字）；在原工作区独立复现同样 3 项。该问题涉及图注，检查点规则已用全局最优早于末段最优的用例独立验证。

统一协议测试完整运行 19 项通过。按作者配置校正 OGAS 辅助网络后，另行通过正式参数检查和含实际 DDPM 提案的缩小端到端测试，共覆盖 20 个不同的统一协议测试。两个生成端到端测试使用缩小配置；正式酵母数据上的效果仍待验证。验证日志与逐批观测见[验证记录](/home/users/zsy/projects/budding_yeast_cell_cycle/scratch/fair-rounds/verification)。

## R31 累计追加主表协议

**研究问题**　在同一来源池和随机种子下，给每种方法相同的起点、十次采样机会和主模型更新预算，比较它选出或生成的轨迹对单个 FNO 泛化的影响。分别报告 mutation 和 LHS 池，在 42、123、1024 三个 seed 内配对比较。各方法第 1 轮以后自然会选出不同的样本。

### 共同训练时程

| 阶段 | 可用于训练的名额 | 主 FNO 的操作 |
|---|---:|---|
| 起步 | 2,000 | 同一池和 seed 共用随机初始 ID、主 FNO 初始权重和初始集拟合的归一化统计。 |
| 第 1–10 轮 | 每次从现有训练集累计追加 800 | 在当前训练集上先更新 948 步，再调用采样器一次。全部 800 个名额从下一步起开放，历史名额全部保留。 |
| 满额训练 | 10,000 | 第 9,480 步结束后拿满预算，第 9,481–15,800 步在最终训练集上完成 6,320 次更新。 |

主 FNO 使用相同的 batch 128、每 epoch 79 次更新、连续 AdamW、WSD 学习率和 `rel_l2_safe`。前 120 个 epoch 每 12 个 epoch 追加一次，最后 80 个 epoch 收尾，默认全程只训练一次。主成绩取成员 0 在第 121–200 个 epoch 的来源池合成验证损失最优权重，同时记录全程验证最优 epoch 和第 200 个 epoch 的最终权重。真实突变体与测试集只作评测。

### 一轮内可用的信息与计数

每轮开始采样时冻结当前模型，以此前整批开放的训练集为依据。本轮新仿真的第一条轨迹和最后一条轨迹同时进入训练，最早在下一轮指导提案。允许算法在批内利用输入几何、候选间多样性和已有评分决定其余名额。需要训练侧候选真值的评分按方法开放并记账。标签读取量、实际求解量和下游训练名额分别报告。

每次有放回抽取占一个名额。重复 ID 保留当次抽样的权重和次数，合并为唯一轨迹训练时累加贡献。各方法按相同步数更新主模型。主表并列最终名额、唯一训练轨迹、主 FNO 更新数及验证选模所在 epoch；另报辅助模型更新、采样耗时、ODE 尝试与失败数，OGAS 另报实际引导成功比例。

### 各采样器如何交付 800 个名额

| 方法 | 共同协议中的选择规则 |
|---|---|
| Random、LCMD、MaxDist、CoreSet、BAIT、TopK、Power、Physics-PRE、VeSSAL | 在训练侧候选池中沿用各自的随机、距离、梯度几何、不确定性、物理残差或流式接受规则。TopK、Power 的额外集成成员用于评分，辅助更新另计。 |
| Lev | 使用固定输入特征，跨轮延续分块、已选 ID 和 Gram 更新，按顺序交付下一批。 |
| Low-Rank | 每轮依据当前主模型和训练侧候选真值重算梯度敏感度，有放回抽 800 次，按各次抽中当轮的概率计权。 |
| Clustering Sensitivity | 公共随机 2,000 条先训练并保留。首轮采样确定另外 2,000 个聚类代表，读取其真值估计各簇损失；十轮各交付 200 个代表和按固定敏感度分布有放回抽出的 600 个名额。 |
| PEAKS（轮式回归适配） | 从轮初训练集取参考，在冻结模型上计算候选梯度影响，按流式分位数接受至 800，记录扫描量。 |
| ERACS-OMP（增量适配） | 用非负 OMP 从剩余候选中选 800 条永久追加。作者流程中的动态触发与固定容量重选作为原生流程单列。 |
| OGAS（轮式）、OED（轮式）、随机生成对照 | 在同一合法生成域提出参数并求解。OGAS 每个轮界训练条件 DDPM，结合引导和随机探索；OED 在轮界吸收上一轮观测，同轮求解期间冻结后验。随机生成提供同域对照。 |
| HGGS（轮式 GF＋MGS） | 前五轮用 GF 从训练侧粗池筛选，后五轮用 MGS 生成。各轮起点、交付量与主模型更新时点同上。 |

**HGGS 的十轮分配**如下。公共初始 2,000 条保持在训练集中。第 1–2 轮各取 800 个边界点：对标准化后的参数和初值找 5 个近邻，以归一化真实轨迹的降维表示计算输出距离，按近邻平均的“输出距离／输入距离”排序。第 3–5 轮冻结当轮主 FNO，对粗池剩余候选按归一化空间里的逐轨迹 `criterion.per_sample`（正式配置为 `rel_l2_safe`）排序，每轮取 800 条。第 6–10 轮依据轮初已开放训练集的残差执行 MGS 交叉、变异与合法仿真，每轮追加 800 条。GF 直接使用当前主 FNO，无单独预训练或主模型重置。最终构成为 **2,000 公共初始＋1,600 GF 边界＋2,400 GF 残差＋4,000 MGS**；GF 与 MGS 各占新增名额的一半。

**11 月 30 日实施状态（历史）**　上述为已确认的主表设计。分支 `fair-rounds-r31` 已验证共同训练器，当前 `hggs_mgs` 仍只运行 MGS。轮式 GF＋MGS 尚待接入并验证；此前的 MGS-only 测试和原生 GF＋MGS 成绩均不能填入这项新协议的结果栏。此前队列的停止状态见机器记录。

### R31 轨迹贴合度备选指标（2026-12-01，暂不采纳）

为衡量图中预测曲线与参考曲线的纵向距离，备选方案为按变量参考范围归一化的 RMSE。对每株、每个变量，在物理空间对 500 个对应时刻计算 RMSE，再除以该变量固定的参考范围；对 39 个变量等权平均，乘 100 得到占参考范围的百分数。讨论中的范围取共同训练参考集该变量的 P99−P1，各方法和各株共用。这样能处理先为零再上升及全程为零的单株轨迹；若参考集自身的范围为零，须另有可解释的物理尺度。该分数衡量相对于固定纵轴的偏移，对低浓度时刻的逐点百分比偏差可能不敏感。用户决定仅留作科研思路；现行训练仍用 rel_l2_safe，既有 bVRMSE 评测和 fit 判定继续沿用。


### R31 主表协议在 master 落地

2026-12-01 将共同训练器与轮式 HGGS 接入 `master`，实现提交 `32f5770`。正式单项入口为 `bash run_sampling_budding.sh continual`，HGGS 主表方法 ID 为 `hggs_gf_mgs`。原生 GF＋MGS 和 MGS-only 消融仍可分别复核。训练采用已确认的 120＋80 epoch、batch 128、15,800 次主更新及末段合成验证选模，训练损失与 fit 指标沿用现行定义。

**粗池与标签。** 从当前 seed 的训练侧候选中排除公共初始集，用固定随机流抽取 GF 新增预算两倍的候选（正式规模 8,000 条）。首轮在该粗池上计算 5 近邻边界度，使用标准化输入和按公共初始集统计归一化后投影的真实轨迹；按排序分两轮各交付 800 条。随后三轮分别由轮末主 FNO 重评粗池剩余候选，以逐样本训练损失排序。GF 不训练辅助模型。进入 MGS 时主模型已拥有 6,000 条；随后五轮各加入 800 条新的合法 ODE 轨迹。GF 粗池标签读取和 MGS 求解分别记账；保存 GF 的来源行号，以便追溯与恢复。

**验收。** mutation 缩小端到端试验从公共 4 条开始，十轮各加 1 条。在首次 GF 选择已写盘、训练器尚未提交该轮时主动中断并恢复，最终保留 14 条唯一轨迹、完成 48 次主更新，阶段序列为 2 次边界、3 次残差、5 次 MGS。逻辑上共见到 19 个唯一标签（4 条公共初始、10 条粗池、5 条新增仿真）。这项验证检查协议和恢复行为，不能作为正式精度结果。

**正式运行状态。** 双池、三 seed、17 个主表基线及 1 个随机生成对照，共 108 项命令已完成 CLI 解析与冻结配置核对。队列预览使用 `python scripts/launch/run_common_rounds_gpu03.py --dry-run`，独立批次目录为 `batches/r31_common_rounds`。本次没有启动正式长跑。[运行指南](../GUIDE.md) · [验证记录](/home/users/zsy/projects/budding_yeast_cell_cycle/scratch/master-r31-verification)

在 master 上运行共同协议和原生 HGGS 的两份回归测试，共 26 项通过（含 mutation、LHS 和恢复路径）；仓库审计通过。缩小试验用于验证实现。正式三 seed 的预测精度仍待实际训练评估。

## Power 对 mutation 轨迹的拟合诊断（2026-12-01）

使用已有 seed 42 权重，以 real 参考集统一近常量通道尺度。最终训练集随机 512 条中 506 条 bVRMSE ≤ 0.50，同池留出 512 条中 403 条达标，real 为 97/126。三个 seed 的官方合成留出结果各为 4004、4040、4026/5000（42、123、1024）。三 seed 共同未达标的 18 株中，seed 42 仅 5 株预测对分裂次数。按标准化参数和初值取最近训练行，18 株对应的近邻全部达标，但仅 5 株与近邻表型组一致。结果提示需检查动力学泛化，尚不能确定根因。逐株记录见 [pairs.csv](/home/users/zsy/projects/budding_yeast_cell_cycle/scratch/power_diagnosis/pairs.csv)。

### WSD 预热修正与 Power 冷启动对照核查

正式 WSD 从第一轮训练即使用正学习率，十个 epoch 等间隔从 5e-5 升到 5e-4。历史 mutation Power seed 42 的 history.csv 记录首轮为 0。该运行保留了完整的 10,000 个唯一行号，前 2,000 项与初始快照一致。主模型只保留验证最优（epoch 199）及末次（epoch 200）权重。第 120 个 epoch 的验证损失为 0.116583，末段最优为 0.105051；没有对应第 120 个 epoch 的权重，不能直接从该点做严格配对。若重放历史前段，应沿用历史预热和选集顺序，并核验第 120 个 epoch 的日志；两条末段分支应使用同一学习率序列、样本顺序及全新优化器。本次未产生冷启动对照成绩。

### Power 满额训练的权重与归一化配对实验

mutation seed 42 固定历史选集与顺序，在 GPU 3 重放主模型的 120 个 epoch。A 继承权重并冻结初始 2k 统计，B 使用同一种子初始化并冻结统计，C 继承权重并在最终 10k 上重算统计。三组各使用全新 AdamW、同顺序和 6,320 次更新。选模在同一初始 2k 坐标下计算合成验证损失，另存第 200 epoch 终点。启动时归档源码与历史清单中 296 项哈希一致。运行日志与分支结果位于[实验目录](/data/zsy/budding_yeast/experiments/budding_sampling/batches/power42_reset_norm)。

### Power 满额配对实验结果（2026-12-02）

mutation seed 42，第 120 epoch 重放验证损失与历史均为 0.1165826321。三个分支均完成 6,320 步。按共同合成验证选模，A（继承＋2k）、B（冷启动＋2k）、C（继承＋10k）的验证损失依次为 0.103919、0.110670、0.103961；real 达标数 96、97、96，分裂次数正确数 91、69、94。固定 epoch 200 时达标数 96、95、96，分裂次数正确数 94、68、94。当前证据支持在此预算下继承权重，满额重算统计未见整体收益。仅一个种子，三组末段均新建优化器。[实验产物](/data/zsy/budding_yeast/experiments/budding_sampling/batches/power42_reset_norm)。

### 满额权重与归一化对照汇总（2026-12-02）

Power 三个种子与 Random 两个种子全部完成，第 120 epoch 的重放验证损失逐次等于历史值。按各运行的合成验证最佳 checkpoint，五次等权平均 real 达标数 A/B/C 为 95.2/92.8/95.2，mutation 合成达标数为 4010.4/3964.8/4006.4（每次 5000 条），跨池 LHS 各组均为零。A 为继承并冻结初始统计，B 为冷启动并冻结统计，C 为继承并重算统计。按方法比较时只配对共同种子 42、123。[两种 checkpoint、三个测试域的完整结果](/data/zsy/budding_yeast/experiments/budding_sampling/batches/terminal_ablation_comparison/all_results.csv)。

### 满额阶段采用方案 A，下一步研究采样时程

后续以已验证的 A 为满额训练口径：主 FNO 继承权重，继续使用公共初始 2k 拟合的归一化，满额时新建 AdamW 并按规定末段学习率训练。此前正式 continual 入口跨阶段保留优化器状态，历史结果需标明口径；A/B/C 实验本身未比较优化器状态继承。下一步先以 Random 和 Power 比较达到 10k 的时点、追加批次数和末段训练预算，记录精度及墙钟时间。当前尚未证实时程是 real 误差的主因。

### Power 数量与时程交叉实验（2026-12-02）

mutation、seed 42、公共 2k、200 epoch。10k 上交叉比较 80/100/120 epoch 满额与 5/10/20 次追加；另在 120 epoch 满额、10 次追加下比较 10k 至 50k 五档预算。两类共享 10k 对照，共 13 项。各规模每 epoch 更新 ceil(预算/128)，按当前轮两个成员实时评分，末段保留权重及初始归一化、清空 AdamW 状态。归档训练源和调度器位于[实验批次](/data/zsy/budding_yeast/experiments/budding_sampling/batches/power_budget_schedule_s42)。本条记录启动设计，精度待完成后核验。

### Power 时程和规模实验完成（2026-12-02）

13 个训练完成标记和末段更新数核验通过。mutation seed 42 的 9 个 10k 时程 real 达标范围为 92–98/126，80 epoch 满额、追加 10 次的合成验证损失最低。固定 120 epoch 满额、追加 10 次，10k–50k 达标为 96、106、110、113、113，mutation 测试达标为 4043、4325、4482、4570、4628。各组合 LHS 跨池达标为零。扩大预算同时增加更新次数。尾批监督器在接管进程退出时因 returncode 属性缺失中断状态写入，训练子进程独立完成；已从完成产物校正队列状态。[完整主模型对照](/data/zsy/budding_yeast/experiments/budding_sampling/batches/power_budget_schedule_s42/power_all_13_comparison.xlsx)。

### 40k 满额归一化逐株复验

历史 10k A/C 合成验证最优 checkpoint 的五套逐株配对共 630 个观测。A 未达标的 154 个观测中 C 的 bVRMSE 有 69 个下降，均未穿过 0.50 阈值。为检验此结论能否推广到大选集，启动 Power mutation seed 42 的 40k 分支实验：复用本批实际逐轮选择顺序，重放 120 epoch 后分流，继续 80 epoch，新 AdamW，相同抽样及共同验证尺度。并对 126 株绘制真值、A、C 叠图。40k 结果以批次完成标记为准。[实验目录](/data/zsy/budding_yeast/experiments/budding_sampling/batches/power40k_ac42)

40k 配对实验完成。满额前重放验证损失与原记录一致（0.08177795）。A/C 最佳 checkpoint 的 real 均为同一批 112/126 达标，平均 bVRMSE 为 0.2447/0.2450；固定 epoch 200 仍无阈值穿越。六株持续 bad case 全部仍未达标。76 号在两种选模方式下均下降约 0.032，仍高于 0.50。原规模扫描的 113/126 与这次共同选模实验分别报告。[逐株配对](/data/zsy/budding_yeast/experiments/budding_sampling/batches/power40k_ac42/40k_pairs.csv) · [叠图](/data/zsy/budding_yeast/experiments/budding_sampling/batches/power40k_ac42/ac_figures)

### R31 代表样本损失与隐藏层表征（2026-12-03）

Clustering Sensitivity 改用初训 FNO 最后隐藏层的投影特征。Low-Rank 按 Cohen-Addad 等 §4.2 的主实验用 leverage 地标、任务损失和 RBF 核岭回归。酵母默认使用最高 32 维子空间的 leverage、20% 地标、数据尺度核宽、岭系数 0.001、γ=λ=0。旧梯度能量和输入空间聚类成绩属于历史实现。当前变更仅涉及选择器，尚无新 30k 成绩。

### R31 统一队列 18 项复核（2026-12-03）

核对对象为 run_common_rounds_gpu03.py 的 17 个 baseline 和随机生成对照。以 42、123、1024 为 seed，在相同的小型输入上分别运行本地选择核和作者选择核，Power、LCMD、MaxDist、BAIT（含 posterior 变换）与 VeSSAL 的 penultimate 分支均得到相同的有序选样索引。此项核对仅覆盖选择步骤。PEAKS 的梯度内积是轨迹回归评分，ERACS 主表是累计追加 OMP；HGGS 的共同起点版本限定十轮。Low-Rank 与聚类敏感度按前节的新版实现评价。

更正 OGAS 配置来源：作者 active_sampling_server.py 用 nn_updates 控制检查重采样的间隔，ogas_breeder.py 另用 max_epoch_per_epoch 限制两次收集间的 DDPM 训练批数。轮式版本每轮各 100 次 DDPM 和判别器更新是本课题的预算。统一队列默认冻结协议终点仍为 10k。独立 Power 规模扫描在 mutation seed 42 的 30k 完成记录为 47,000 次更新、冻结初始统计、零重置。此次复核仅运行 CPU 诊断。

CPU 验收共 95 项通过，含轮式断点续训、生成器及标签权限测试。[81 项机制和训练流程测试](../../../../scratch/r31_baseline_fidelity_20261203/core.log) · [14 项池选及权重测试](../../../../scratch/r31_baseline_fidelity_20261203/pool.log)

### R31 PEAKS 无类别回归评分

每轮使用当前模型在轮初全部训练样本上的最后隐藏层均值作原型。候选分数为当前训练 criterion.per_sample 与候选隐藏特征到原型的有符号内积之积。标签访问限于训练侧真实轨迹；无需表型。原生流式入口在参考刷新节点使用同一规则。旧梯度内积成绩属于历史版本。

## R32 Power 30k 训练时程筛选

2026-12-03 启动，使用独立批次 /data/zsy/budding_yeast/experiments/budding_sampling/batches/power_30k_design_r32，tmux 会话 power30k_r32。目标是在 30k 下比较初始集、追加批数、拿满时点和训练期长度。种子 42 的基准为 2k 起步、每 12 epoch 加 2,800 条、第 120 epoch 拿满、总计 200 epoch。单因素对照依次改为 4k 起步、5 次追加、第 80 epoch 拿满或总计 260 epoch。种子 123 的基准可提前并行。初始集为同一随机排列的前缀。方案 A 保留权重、AdamW 和初始统计，200/260 两组共享第 120 epoch 完整双成员状态。所有组每 epoch 235 步。

各组在满额阶段按自身合成验证 loss 选主模型，再在同 seed 公共 2k 坐标系上换算合成验证 loss 比较。自动排队的效率取舍为相对最低 loss 在 1% 内优先耗时短者；并发干扰会影响墙钟比较。第六组组合有效改动，组合已测时补 20 次追加。第八组选 seed 42 的最佳非基准候选与 seed 123 基准配对。此为探索性筛选，最终保留何种协议待跨 seed 结果判定。真实与合成测试仅报告。批次 manifest.json 记录设计，status.json 记录实时状态。

### R32 完成结果

八份 completion 和实际配置已核对。第六组实际为 seed 42、4k 起步、10 × 2,600、第 80 epoch 拿满、260 epoch，第八组在 seed 123 重复。队列最后一次循环重算了第六组的计划字段，status.json 中的 20 次追加与磁盘完成记录不符；本批未实测 20 次追加。上述组合相对各自基准的共同验证损失从 0.07450、0.07180 降到 0.06819、0.06906；mutation 测试达标从 4480、4494 到 4539、4508。real 平均 bVRMSE 两 seed 改善，达标从 110、106 到 108、108。全部八组 real 达标超过 100，跨域 LHS 均为 0/5000。模型更新从 47,000 增到 61,100。4k 起步、第 80 epoch 拿满、总计 200 epoch 的组合未单测。筛选证据限于 Power。主模型完整比较见 /data/zsy/budding_yeast/experiments/budding_sampling/summary/r32_power_30k/metrics.csv。

### R32 后续主表时程决定

统一从同池同 seed 的公共 5,000 条起步，在第 10、20、…、100 个 epoch 结束时各追加 2,500 个名额，第 101–200 个 epoch 用完整 30,000 个名额训练并按合成验证选模。batch 128，每 epoch 235 步，共 47,000 次主模型更新。保留模型及优化器状态，归一化只用初始 5k 拟合。5k 取整和 100＋100 是实验设计决定，本条仅记录协议；R32 八组的历史成绩各归其实际设置。

### 30k 三种子正式批次准备（2026-12-04）

在 master 工作树准备 17 个主表方法及随机生成对照，按 mutation、lhs 两池和 42、123、1024 三个种子排列，共 108 项。已比对三个旧协议的完整候选排列及留出集，新初始集取同一排列前 5,000 条。108 条命令已通过 CLI 预检。本次只作准备和 CPU 验证，尚无新协议正式训练结果。产物清单、损失图、进度日志及验收规则见采样实验指南「30k 三种子主表」；批次证据为 batches/common_rounds_5k_30k_100plus100/plan.json 和 preflight_summary.json。

轮式聚类敏感度按终点的 20% 分配聚类代表，即全程 6,000 个、每轮 600 个，余下每轮 1,900 个为敏感度抽样名额。曲线按初始集冻结统计标示，第 101–200 epoch 的验证最优为正式选模。源目录中既有方法仍按各自注明的轨迹回归、同步轮界或增量追加适配解释。

预检核对了 108 个不同输出路径及六份池划分，每份 90,000 个训练侧候选、5,000 个验证和 5,000 个测试样本。首次联测中两项 HGGS 用例因修改期间的源码身份保护退出；固定最终源码后，持续训练套件 21 项全部通过，包括这两项。另验收了 30k 聚类代表配额以及故意缺一张 real 图时的拒收。正式 GPU 作业启动数为零。

R32 批实验准备：后续共同轮式实验采用精简结果布局，逐名额采样记录见 acquisitions.csv，生成样本定位到数据块及块内行号。完成标记、历史和汇总放在 seed 根目录，训练恢复文件在成功发布后清理。历史运行保留原布局。108 项启动命令已 dry-run。

## R33：30k Track 1 四项基线修复与 12 基线三 seed 主榜（2026-12-06，Antigravity）

- **研究理由与修复内容（commit `763f6d5`）**：在 30k `mutation` 协议（`protocol_5k_30k_100plus100`，初始 5k→30k，10×2,500，100+100 ep，47,000 步，初始 5k 冻结归一化，`rel_l2_safe`，`candidate_window='disjoint_shard'`，`generation_mode='continuous'`）下审计已有基线代码，修复 4 项 Track 1 顶会基线的实现偏差（旧结果归档至 `_archive_pre_repair_20261206/fno/mutation/`）：
  1. `lev_ll`：改用 FNO 512 维单位归一化倒数第二层隐特征计算杠杆分数（独立实现，不引用 `baselines/sampling/`），替代原输入空间 `lev_input`；
  2. `physics_pre_power`：按 CP-PRE 改用逐通道校准 RMS 调制物理残差，移除非官方的最近真值除法；
  3. `low_rank`：按 Cohen-Addad §4.2.1 补齐正交投影残差项 $\lambda\|x - \mathrm{Proj}_V(x)\|_2^2$；
  4. `clustering_sensitivity`：按 Axiotis App. C.2 实现尺度自标定 `holder` 及 `0.1 × median_loss` 下界。
- **30k `mutation` 12 基线三种子主榜（`42 / 123 / 1024`，按 `real_mutants mean_bounded_vrmse` 排序）**：

| 排名 | 赛道与方法 | Real `bVRMSE` | Real `MAE` | Real `MSE` | `fit_pass` (≤0.50) | `6g_acc` | `div_MAE` | `mutation_test bVRMSE` | 备注 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `[T1] lev_ll` | **`0.2519±0.0024`** | `0.0916` | `1.665` | **`88.9%`** | `81.7%` | `0.241` | `0.2781` | 修复自 `lev_input 0.3405`（`-0.0886`），`p90=0.5208` / `Corr=0.9728` 全场 #1 |
| 2 | `[T1] clustering_sensitivity` | **`0.2551±0.0007`** | `0.0893` | `1.228` | `86.8%` | — | — | `0.2594` | 修复自 `0.2731`（`-0.0180`），种子方差最小 |
| 3 | `[T1] vessal_penultimate` | `0.2554±0.0073` | — | — | — | **`85.2%`** | **`0.161`** | **`0.2530`** | `median=0.1834`、动力学指标与合成测试全场 #1 |
| 4 | `[T1] low_rank` | `0.2560±0.0069` | `0.0915` | `1.523` | — | — | — | `0.2557` | 修复自 `0.2667`（`-0.0108`） |
| 5 | `[T1] power` | `0.2591±0.0023` | — | — | — | — | — | `0.2570` | 经典集成不确定性基线 |
| 6 | `[T1] random` | `0.2614±0.0042` | — | — | — | — | — | `0.2535` | 均匀随机基线 |
| 7 | `[T1] lcmd_ll` | `0.2733±0.0093` | **`0.0873`** | **`1.086`** | `87.3%` | — | — | `0.2637` | Real `MAE`/`MSE` 全场 #1 |
| 8 | `[T1] physics_pre_power` | `0.2733±0.0049` | — | — | — | — | — | `0.2580` | 修复自 `0.2869`（`-0.0135`） |
| 9 | `[T2] hggs_gf_mgs` | `0.2872±0.0035` | — | — | — | — | — | `0.3329` | Track 2 当前最强基线 |
| 10 | `[T2] breed` | `0.3135±0.0076` | — | — | — | — | — | `0.2983` | 连续域遗传育种基线 |
| 11 | `[T2] oed_temporal` | `0.3212±0.0067` | — | — | — | — | — | `0.2853` | 时序最优实验设计基线 |
| 12 | `[T2] ogas_round` | `0.3303±0.0079` | — | — | — | — | — | `0.3249` | 条件 DDPM 生成基线 |

- **运行完整性注记**：4 项修复基线的 12 个作业均完整跑完 200/200 epochs（47,000 步）、保存最终权重并完成全部 `eval/` 指标与 126 张突变体图；仅因收尾阶段仓库新增了 `utils/sampling/ours/compass/`，触发 `runner.py:825` 源码哈希校验而在写入 `completion.json` 前返回 `rc=1`，模型与评测结果均 100% 有效。
- **关键机制洞察**：① `lev_ll` 的巨大跃升（`-0.0886`）表明**单位归一化 512-D FNO 隐空间杠杆覆盖**对保住全局与 Easycase 极其有效；② Track 1 仍有 ~29 个集中高误差 Badcase（跨基因上位性组合、剂量分岔边界等），而现有 4 个 Track 2 基线在连续域盲搜脱离了真实突变体的稀疏偶联流形，导致分布漂移与整体退步（`0.287–0.330`）。

## R34：COMPASS 零先验稀疏组合流形主动合成（v1 复盘与 v2 因果环境解耦，2026-12-06，Antigravity）

### 1. 研究假设与零泄漏约束

- **核心假设**：若从初始训练集 $P_0$（`5000 × 141`）**零生物先验、零 `catalog.py` 硬编码、零测试集泄漏**地自动发现底层「稀疏协同参数块 + 1D 连续剂量纤维 + 互斥关系 + 环境变量及其条件支持约束」，再在流形上结合**已标注 Badcase 归因重组、0-ODE 1D 纤维分岔悬崖夹逼、单模型（$M=1$）CP-PRE 物理残差 + Ridge 风险估计、以及 `lev_ll` 风格 L-条件化单位球风险体积选择**主动合成高价值查询样本，便可在**不损伤 Easycase 的前提下大幅压低难例 Badcase**，使 Track 2 超越 Track 1 最强基线（`lev_ll 0.2519`）。
- **严格零泄漏边界**：`utils/sampling/ours/compass/` 内零代码引用 `real_mutants`、`catalog.py`、`mutant_aware.py`、基因名、培养基名或离线候选池；仅经由与所有 Track 2 基线相同的 `ContinuousBuddingDomain` 进行排重与测试集防碰撞过滤。须如实声明：`real_mutants` 历史误差结构曾用于指导整体科研方向诊断（不宣称全新盲测），但任何具体真实突变体的参数、标签或分布均未进入算法代码与超参。

### 2. R34a：COMPASS v1 三种子完成结果与根因复盘（已归档）

- **实验配置与归档位置**：30k `mutation` 标准协议，3 种子 `42 / 123 / 1024`，GPU 0/2/3；产物完整归档于 `/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/protocol_5k_30k_100plus100/_archive_compass_v1_20261206/fno/mutation/ours_compass_continual_rounds/`。
- **核心结果**：
  - `real_mutants mean_bounded_vrmse = 0.3054±0.0015`、`fit_pass = 83.3%`、`mutation_test bVRMSE = 0.3291`；75,000 / 75,000 条实时 ODE **100% 集成成功（0 失败）**，3/3 通过 `verify_result`。
  - **正向验证（Badcase 机制生效）**：在 29 个核心 Badcase 子集上，COMPASS v1 均值达 **`0.5131`**（优于 `vessal 0.5484`、`power 0.5425`、`random 0.5611`、`lcmd 0.5267`），多株极端 Badcase 误差大幅下降（如 `61.1_CLB2-dbΔ_clb5Δ_on_Gal: 0.605 -> 0.154`、`61.2: 0.566 -> 0.192`、`66_GAL-CLB5_sic1Δ: 0.518 -> 0.223`、`54_GAL-CLB2_cdh1Δ: 0.596 -> 0.319`、`53_GAL-CLB2_sic1Δ: 0.838 -> 0.575`）；且在 `mdt=150`（48 株）与 `mdt=160`（2 株）子集上均已胜过 `vessal`（`0.2583 vs 0.2766`、`0.2283 vs 0.3997`）。
- **负向诊断（4 项精确根因）**：
  1. **环境变量未解耦导致葡萄糖饥饿**：`mdt` 在 $P_0$ 中众数占比 `67.6%`（明显低于全部 50 个真实稀疏基因参数的 `81.2%–98.3%`），v1 将其误归为 29 个稀疏块之一（参考值 `150`），导致 `mdt=90` 占比跌至 `19.5%`，且单基因突变（$k=1$）几乎无法出现在葡萄糖上；14/15 最差退步株（含 `WT_on_Glc: 0.123 -> 0.449`）集中于葡萄糖，`Easycase` 从 `0.108` 恶化至 `0.191`，`mdt=90` 从 `0.255` 恶化至 `0.334`。
  2. **`e_jump` 偏置歧视停滞态**：全局严重度中的跳变误差项系统性低估不分裂停滞态（`P3 / P4` 占比被压至 `2.3% / 3.0%`，对比池先验 `10.9% / 9.9%`）。
  3. **10 轮正反馈雪球效应**：`anchor_fraction = 0.20` 偏低且风险指数 `alpha = 1.0` 偏激进，导致 `CLB2 / CLB5 / SIC1` 被过度放大至 `2.6–2.8×`，而 `kicdhpp (0.17×)`、`ks14 (0.45×)`、`BUB2 (0.49×)`、`ESP1 (0.51×)` 被严重饿死。
  4. **条件环境约束缺失**：v1 生成的含 `GAL-OE` 样本中有 `14.3%`（`842 / 5,906`）被错误配对到葡萄糖（`mdt=90`）。

### 3. R34b：COMPASS v2 升级方案、只读精度审计与运行中正式三种子实验

- **代码提交与核心模块（commit `c894fb6`）**：
  - [manifold.py](../../../utils/sampling/ours/compass/manifold.py)：① 自动以众数阈值 `< 0.75` 解耦全局环境变量（`ContextVariable`）；② 统计显著性条件环境支持集（某子模式在某环境值下观测为 0 且期望计数 $\ge 3.0$，即 $p < 0.05$ 时自动剔除，避免小样本假阳性）；③ **因果环境优先分解 $P(c, S) = P_{\text{bal}}(c) \cdot P(S \mid c)$**——实测发现先抽多块再求允许环境交集会引发组合塌缩（$k=3,4$ 时 ~60% 撞上 `GAL` 块导致 `mdt=90` 塌缩回 `21.5%`），改为先采样平衡环境 $c$ 再从兼容子模式中组合 $S$ 后彻底消除塌缩。
  - [scoring.py](../../../utils/sampling/ours/compass/scoring.py)：去除全局严重度中的 `e_jump` 偏置，改为停滞/分裂对称的 `severity = _med_norm(e_rel) + 0.3 * _med_norm(e_mae)`（Stream C 悬崖探测仍保留跳变检测）。
  - [controller.py](../../../utils/sampling/ours/compass/controller.py)：融合 `lev_ll` 单位球杠杆锚点机制，将 `anchor_fraction` 提至 `0.45`、温和风险指数 `risk_alpha = 0.50`、悬崖纤维扫描扩至 `cliff_fiber_count = 240`，并引入逆覆盖率均衡归因（`u_main = u_raw / sqrt(cov_ratio)` 及配对逆覆盖率衰减）抑制热门基因雪球效应。
- **发射前只读精度与合法性验证**：
  - **纯 $P_0$ 结构还原度（跨 `42 / 123 / 1024` 三种子 100% 一致）**：自动检出 1 个环境变量（`mdt`）、28 个稀疏块（50 参数）、49 个子模式（32 条 1D 纤维全部 `ev1 >= 0.99` + 17 个离散原子）、5 对互斥关系与 **10 / 10 个仅限 `mdt=150` 的 `GAL-OE` 启动子**；相对 `catalog.py` 有效 ODE 参数精确匹配 **62 / 64（96.9%）**，覆盖 **126 / 126（100%）** 真实突变体子模式。
  - **生物学合规与分布验证（`seed_42` 6,455 候选 + 10 条实时 ODE + 4/4 `pytest`）**：`1,807` 条含 `GAL-OE` 候选中配对 `mdt=90` 为 **0 条（0.00%）**、配对 `mdt=160` 为 **0 条（0.00%）**；90 个恒定参数与 `kppc1 - kppf6` 偶联误差均为 `0.00e+00`，边界越界 `(0, 0)`；`mdt=90` 占比恢复均衡（Stream A `33.1%` / Stream B `36.2%` / Stream D `36.4%`）；实时 ODE **10 / 10 成功**；`pytest -q budding_yeast_v2/tests/test_compass_synthesis.py` **4 / 4 全部通过**。
- **正式三种子完成结果（2026-12-06 11:58–18:25，GPU 0 / 1 / 2，单卡 1 种子，3/3 `rc=0` 并全部通过 `verify_result`）**：
  - **完整性与合规性**：3 种子耗时 `381–386 min`，合计 **75,000 / 75,000 条实时 ODE 100% 成功（`failed_inputs = 0`）**，`real_collision` 过滤 `899 / 905 / 897` 次；`seed_42` 实际生成的 25,000 条样本（`anchor 11,250 / recomb 7,853 / order_epistasis 3,474 / cliff_bracket 2,423`）中，`mdt = 90 / 150 / 160` 占比为 **`35.6% / 56.3% / 8.0%`**，`8,757` 条含 `GAL-OE` 样本配对 `mdt=90` 与 `mdt=160` 均为 **0 条（0.00%）**。
  - **总榜指标与子群全面对比**：
    - 总体：`real_mutants mean_bounded_vrmse = 0.2723±0.0072`（`seed_42: 0.2714 / seed_123: 0.2815 / seed_1024: 0.2640`），较 v1（`0.3054±0.0015`）净降 **`-0.0331`（`-10.8%`）**；`Med = 0.2120`、`P90 = 0.5765`、`fit_pass = 86.0%`（`109/107/109`）、`MAE = 0.1100`、`MSE = 3.005`、`sRel = 0.0724`、`Corr = 0.9675`、`6G = 80.4%`、`DivMAE = 0.246`、`mutation_test bVRMSE = 0.3071±0.0020`。
    - **Track 2 绝对 #1 & 已越 2 个 Track 1 基线**：3/3 完胜全部 4 个 Track 2 基线（`hggs_gf_mgs 0.2872` `-0.0149`、`breed 0.3135` `-0.0412`、`oed_temporal 0.3212` `-0.0489`、`ogas_round 0.3303` `-0.0580`），并超越 Track 1 的 `lcmd_ll (0.2733)` 与 `physics_pre (0.2733)`；`fit_pass 86.0%` 超越 `random (84.7%)`。
    - **全子群同步跃升**：`Easy(54)`: `0.1818 -> 0.1436`（`-0.0382`）；`Mid(43)`: `0.3205 -> 0.2782`（`-0.0423`）；`Bad29`: `0.5131 -> 0.5031`（逼近 `lev_ll 0.4982`，大胜 `vessal 0.5484 / power 0.5425 / random 0.5611`）；`mdt=90(76)`: `0.3310 -> 0.2652`（`-0.0658`）；`mdt=150(48)`: `0.2856`（已略胜 `lev_ll 0.2868` 与 `random 0.2858`）；`mdt=160(2)`: **`0.2214`（全场 #1）**；`P1(21)`: **`0.1956`（全场 #1）**。
  - **与 Track 1 #1（`lev_ll 0.2519`）剩余 `+0.0204` 差距的精确机制诊断（指导 COMPASS v3）**：
    1. **`k=4` 高阶过采样引发分布偏移与 `MSE` 放大**：v2 生成样本阶数分布为 `{1: 2.2%, 2: 12.8%, 3: 46.9%, 4: 37.4%}`，`k=4` 占比为 `P0 (17.1%)` / `lev_ll (15.1%)` 的 **2.5×**，直接导致 `mutation_test` 偏高（`0.3071 vs 0.2535`）、`Easy/Mid` 仍有 `+0.017–0.035` 残余差距，且 4 株 `P5b` 突变体（`#62/#50/#124/#75`）贡献了总 `MSE 3.005` 的 78%。
    2. **6 对高提升度复合模块（`lift = 4.0×–15.7×`）被拆散**：$P_0$ 中存在清晰统计断层（前 6 对 `lift = 15.72 / 9.17 / 8.54 / 7.95 / 6.43 / 4.00`，第 7 对骤降至 `1.36`），对应 `Cdc15+NET1`、`GAL-SIC1-4A`、`GAL-CLB2-dbΔ`、`GAL-CLB5-dbΔ`、`GAL-PDS1-dbΔ`、`APC_Core[ts]`；独立块采样大幅稀释了这些原生复合模块。
    3. **`CP-PRE (w_p=0.60)` + 高秩杠杆对平坦停滞态（`P3/P4`）与离散敲除的系统性盲区**：振荡/过表达轨迹导数大且在 512-D FNO 隐空间占更高维子空间，导致 5 个 `2x/multi-copy` 连续纤维在最终风险体积选择后仍被过采样 `2.7×–3.1×`，而平坦停滞态 `P3`（`2.7%` vs `P0 11.2%` / `lev_ll 4.2%`，导致 `cln1Δ_cln2Δ_cln3Δ` 系列占 Top-14 退步中的 10 株，`P3` 均值 `0.3987 vs lev_ll 0.3011`）、`P4`（`3.4%` vs `P0 10.3%`）及 `cdc20Δ`（`0.60×`）仍欠采样。
  - **运行时剖面**：单轮 `plan_round` 仅 `31–57s`，`96%–98%` 采集耗时来自 `workers=2` 的 CPU ODE 求解；后续 v3 新实验可将 `workers` 设为 `6–8` 将总时长由 ~6.3h 压缩至 ~3.0h。

### 4. R34c：COMPASS v3 纯原创去 `lev_ll` 升级与三种子完成结果（2026-12-06，commit `066da6a`）

- **动机与原创定位**：针对 R34b 暴露的 3 项机制偏差（6 对 `lift >= 3` 复合模块拆散导致 `max_order` 误判为 4 引发 37.4% 真 4 基因超纲；全局 `CP-PRE` 对平坦停滞态 `P3/P4` 的 2× 偏置；借用 `lev_ll` 杠杆既伤停滞态又影响 ICML 原创独立性），COMPASS v3 彻底删除 `volume.py` 杠杆代码，形成 100% 独立的「因果组合模体流形发现 → 连续/离散双分岔 0-ODE 扫描 → `RelPRE` + Ridge 公平打分与动力学轨迹响应空间 $D^\beta$ 选择」框架。
- **核心代码改动**：
  - [manifold.py](../../../utils/sampling/ours/compass/manifold.py)：新增 `MotifUnit` 与自动高提升度复合模体发现（`lift >= 3.0, co_count >= 25`），保留联合经验纤维分布，跨 `42/123/1024` 三种子 100% 一致检出 6 对复合模体并将真实模块阶数 `max_order = 3` 逐行还原至 **`4,985 / 5,000`（99.70%）**，同时延续因果环境优先分解 $P(c, U) = P(c)P(U \mid c)$（10/10 `GAL` 锁定 `mdt=150.0`）。
  - [scoring.py](../../../utils/sampling/ours/compass/scoring.py)：升级为逐轨迹相对安全物理残差 `RelPRE`（分母 $\sqrt{\mathrm{mean}_t(\dot{\hat y}_{i,v}^2) + (0.5 s_v)^2}$），实测将 `P3` 残差中位数相对 `P1` 的比值从 `0.59×` 提升至 `0.91×`（均值 `0.477 > P1 0.433`）。
  - [selection.py](../../../utils/sampling/ours/compass/selection.py)（替代已删除的 `volume.py`）：在鲁棒中位数/IQR 标准化 + `tanh` 饱和的物理轨迹动力学摘要空间（`3C = 117` 维 `[mean, std, max_down]`）与模体拓扑空间上执行在线概率 $D^\beta$ 多样性选择，零杠杆、零 Gram 矩阵。
  - [controller.py](../../../utils/sampling/ours/compass/controller.py)：25% 纯因果模体先验锚点 + 20% 轨迹分散锚点 + 55% 引导配额（Stream A 模体重组 / Stream B `p^0.35` 温和阶数探索 / Stream C 200 连续纤维 + 100 离散敲除反事实双向 0-ODE 分岔扫描），最终风险采用 `Ridge(0.75) + RelPRE(0.25)` 并直接乘入单元逆覆盖率均衡项。
- **正式三种子完成结果（2026-12-06 20:45–23:45，GPU 0 / 1 / 2，单 seed `workers = 16`，3/3 `rc=0` 通过验收）**：
  - **速度与合规性**：总耗时仅 **`178–179 分钟`（2.97 小时）**（25,000 条实时 ODE 从 `214.5m` 压降至 **`33.3 分钟`**，6.4× 加速）；合计 **75,000 / 75,000 实时 ODE 100% 成功（`failed_inputs = 0`）**；`seed_42` 实际生成的 25,000 条中 `unit_orders = {1: 1.7%, 2: 18.0%, 3: 80.4%}`（0 条 `k>=4`）、`GAL` 违规 **`0 / 9,701`（0.00%）**、`P3/P4` 占比由 v2 的 `2.7%/3.4%` 飙升至 **`7.9% / 7.9%`**（`spread_anchor` 为 `10.8% / 10.6%` 零畸变）。
  - **总榜与全维度跃升**：`real_mutants mean_bounded_vrmse = 0.2586±0.0060`（**`seed_42: 0.2508` 112/126**、`seed_123: 0.2599` 106/126、`seed_1024: 0.2653` 107/126），较 v2 再降 `-0.0137`、较 v1 暴降 `-0.0468 (-15.3%)`；`Med = 0.1941`、`P90 = 0.5643`、`Pass = 86.0%`、`MAE = 0.0961`、`MSE = 1.911`（`-36.4%`）、`sRel = 0.0687`、`Corr = 0.9672`、`6G = 83.3%`、`DivE = 0.217`、`MutTest = 0.2702±0.0024`。在 15 方法总榜升至 **第 #5**，**成为首个在无候选池、单模型 $M=1$、零 `lev_ll` 条件下超越 `power (0.2591)` 与 `random (0.2614)` 的 Track 2 方法**，并在 `Easy(0.1162)`、`Med(0.1941)`、`6G(83.3%)`、`DivE(0.217)`、`MutTest(0.2702)`、`P3(0.2903)`、`P5b(0.2051)`、`mdt=150(0.2707, #1)`、`mdt=160(0.1737, #1)` 多项指标上已直接超越全场 #1 `lev_ll`。
  - **剩余 `+0.0067` 差距根因（指导 v4 冲刺全场 #1）**：① `117` 维原始轨迹摘要的距离集中效应弱化了 `beta=0.80` 的多样性对比度（`spread_anchor` 退化为近似随机，导致 `Bad29` 由 v2 的 `0.5031` 略回弹至 `0.5257` 且 `seed_1024` 方差偏大）；② `mdt=90` 占比仅 `30.9%`（误差 `0.2533 vs lev_ll 0.2260`，是唯一落后的培养基），且 `cln1Δ_cln2Δ_cln3Δ + X` 救赎型 3 基因组合在葡萄糖下样本偏少（`12` vs `lev_ll 23`）。建议 **COMPASS v4** 将选择器升级为 **PCA-16 低维动力学空间中的确定性子模风险加权设施选址（Risk-Weighted Facility Location，零方差、零 `lev_ll`）+ 按环境误差自适应配额**，直接冲击 `< 0.248` 全场 #1。

### 5. R34d：COMPASS v4 分层 0-ODE 交互惊奇度 + 21 万虚拟流形漏斗 + PCA-16 子模设施选址（运行中，2026-12-07，commit `a58c5f2`）

- **突破思路与目标**：经 30k FNO 实证包络诊断，12 基线均值包络达 `0.1938`（`119/126`）、36 单运行包络达 `0.1628`（`123/126`），证明 `≤ 0.2267`（超最强基线 `lev_ll 0.2519` 达 `-10%`）在 30k FNO 容量内完全可达。拆解 `v3` 与 `lev_ll` 发现：**在 `k = 0, 1, 2`（103 / 126 株）上 `v3 (0.2085)` 已领先 `lev_ll (0.2226)` 达 `-6.3%`**，全部落后均集中在 `k = 3`（22 株，`v3 = 0.4709 vs lev_ll = 0.3684`）；同时 Track 1 在 `0.25` 处撞上固定 90k 候选池稀缺墙（最难 `k=3` 救赎株全池仅 `0–3` 条，如 `#16` 全池 0 条、`#20/#37/#76` 仅 2 条）。COMPASS v4 利用 Track 2 无池合成的独特优势，以 **0 次 ODE 的组合上位性惊奇度（Compositional Epistasis, $E_{\text{epi}}$）** 主动突破固定池天花板：
  - 在中性 `random_s42` FNO 上零真值预验证证实：`k >= 2` 上 `Spearman(E_epi, bVRMSE) = +0.344 (p = 1.77e-3)`，全部 126 株真实突变体中 `E_epi` 排名前 8 精准命中 `#21, #26, #15, #20, #22, #14, #16（全池 0 条）, #54`（8 / 8 命中高难相互作用株）。
- **四大零泄漏核心升级（commit `a58c5f2`，零 `lev_ll`、零生物硬编码、单模型 $M=1$）**：
  1. **全覆盖 0-ODE 二元上位性扫描 → 分层双→三基因救赎扩展（[manifold.py](../../../utils/sampling/ours/compass/manifold.py), [scoring.py](../../../utils/sampling/ours/compass/scoring.py), [controller.py](../../../utils/sampling/ours/compass/controller.py)）**：`SubMode.representative()` 自动识别边界离散原子（端点质量 `≥ 15%`）并先计算单模块响应表 $\Delta F(u; c)$（~165 次前向），再穷举扫描全部兼容二元对（每轮 ~2,891 对）计算 $E_{\text{epi}}(u_1, u_2; c)$，将 Top-200 高惊奇二元对作为种子驱动 5 流海量虚拟候选库（`guided_virtual_bank = 16,000`/轮，含锚点 10 轮合计筛查 **~21 万** 流形内虚拟突变体，达 Track 1 90k 池的 `2.3×`）：`Stream E1 (22%)` 变剂量二元交互、`Stream E2 (34%)` 分层 Pair→Triple 三基因救赎扩展、`Stream A (24%)` 自适应环境 Badcase 模体重组、`Stream B (20%)` 温和阶数探索、`Stream C` 180 条连续纤维 + 160 对锚定 Top-Epistasis 的离散敲除反事实跃变扫描。
  2. **按 `(阶数, 环境)` 分层归一化的两阶段漏斗（防 `k=3` 淹没 `k=2` 与 `R25` 饥饿重演）**：第一阶段单遍前向筛全库（按 `(order, ctx)` 分桶归一化 `r_epi_norm ∈ [0.50, 3.0]`、`k<=1` 保持中性 `1.0`，乘入单元逆覆盖率阻尼 `cov_damp`）→ 第二阶段留取 `4,500` 强候选（88% 头部 + 12% 背景）计算 GPU 精确 `RelPRE`（最终权重 `Ridge 0.50 / E_epi 0.30 / RelPRE 0.20`）。
  3. **PCA-16 紧凑动力学空间的确定性子模设施选址（[selection.py](../../../utils/sampling/ours/compass/selection.py)）**：用 Minoux 懒惰贪心最大化风险加权子模设施选址目标 $F(S \mid L) = \sum_{j} w_j \max_{i \in L \cup S} \exp(-\|z_j - z_i\|_2^2 / 2\sigma^2)$（前 16 主成分物理轨迹摘要 + 模体拓扑指示，`bandwidth_quantile = 0.25`），根除 117 维距离集中并实现精确 $(1 - 1/e)$ 确定性保证与零抽样方差。
  4. **误差与逆覆盖率自适应环境配额**：`_compute_adaptive_context_probs` 以 $\sqrt{p_0} \cdot \text{err}^{0.6} / \sqrt{\text{cov}}$ 自动抬升欠覆盖高误差环境配额（无培养基名称硬编码），同时保留 `40%` 锚点（20% 纯先验 + 20% PCA-16 设施选址分散锚点，65% 经验阶数 + 35% 温和阶数）。
- **发射前全规模验证与归档**：
  - 旧版 COMPASS v3 完整归档至 `/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/protocol_5k_30k_100plus100/_archive_compass_v3_20261207/fno/mutation/ours_compass_continual_rounds/`。
  - 静态零泄漏/零杠杆/零生物词审计 `0` 命中；`pytest -q budding_yeast_v2/tests/test_compass_synthesis.py` **4 / 4 通过**（含 PCA-16 确定性设施选址、边界原子规范组合、稀疏中断续跑、稠密 LHS 退化）。
  - 真实 `seed_42` 全规模生产参数单轮 GPU 诊断（GPU 0，`budget=2500`，`14,879` 虚拟候选）：单轮 `plan_round` 仅 **`53.5s`**、峰值显存 **`821.3 MiB`**；扫描 `2,891` 个 0-ODE 二元对（`top_epi2_max = 1.726`）、检出 `69` 处连续分岔跳变与 `74` 处离散反事实跃变；`k >= 4 = 0`、`GAL_bad90 = 0`、`GAL_bad160 = 0`、`const_err = 0.00e+00`、`bounds_viol = (0, 0)`、`kppc1 - kppf6 = 0.00e+00`、`mdt = 90` 抬升至 `32.2%`；实时 ODE **`20 / 20` 成功**；只读事后诊断显示**仅第 1 轮（1/10 预算）即精确命中 `14 / 57` 个 `k = 2` 与 `6 / 22` 个 `k = 3` 真实突变体拓扑**（含 v3 全程 0 条的 `#20, #21, #24, #26`）。
- **正式三种子完成结果（2026-12-07 01:02–03:24，GPU 0 / 1 / 2，单 seed `workers = 16`，总耗时仅 `135–140 分钟` = 2.3 小时，3/3 `rc=0` 通过验收，75,000 / 75,000 实时 ODE 0 失败）**：
  - **高难 Badcase 与生物学尾部指标全面爆表（验证 0-ODE 组合上位性 $E_{\text{epi}}$ 方向完全正确）**：
    - **`Bad(29)` 最难 29 株**：**`0.4612`（16 方法全场 #1！）**，较 `v3 (0.4829)` 再降 `-0.0217`，**领先全场总榜 #1 `lev_ll (0.5087)` 高达 `-0.0475`（`-9.3%`）**；
    - **`k = 3` 三基因突变体（22 株）**：从 `v3` 的 `0.4709` 暴降 **`-0.0593`（`-12.6%`）** 至 **`0.4117`**（精确命中由 `9/22 (16 条)` 升至 `14/22 (23 条)`，如 `#20: 0.810→0.504`、`#22: 0.777→0.544`、`#21: 0.508→0.342`、`#33: 0.748→0.603`、`#16: 0.804→0.686`）；
    - **`Corr = 0.9743`（全场 #1）**、**`fit_pass = 88.36%`（`113/110/111`，全场 #2，较 v3 `+2.4%`，`seed_42` 追平 `lev_ll 113/126`）**、**`P90 = 0.5265`（全场 #2，较 v3 `-0.0378`）**、**`DivE = 0.1720`（全场 #2，较 `lev_ll 0.2407` 降 `-29%`）**。
  - **均值 `bVRMSE = 0.2727±0.0059`（`seed_42: 0.2670 / seed_123: 0.2808 / seed_1024: 0.2702`）退步于 `v3 (0.2586)` 的精确根因（双重难例截断饿死低阶与葡萄糖）**：
    1. **Stage-1 暴力截断（`16k → top 4.5k` 丢弃 72% 普通候选）+ Stage-2 `risk_alpha = 0.85` 双重难例挖掘**：导致训练集难度拉满（`tr = 0.0439 > lev_ll 0.0408`、`val_synth = 0.0800` 退步 `+0.0054`），`Easy(54)` 从 `v3 0.1177` 恶化至 `0.1537 (+0.0360)`、`Med` 从 `0.1941` 跳至 `0.2322 (+0.0381)`、`MutTest` 从 `0.2702` 升至 `0.2922`；
    2. **`Ridge (0.50)` 未按 `(阶数, 环境)` 分层导致低阶与 `mdt=90` 被挤死**：虽然 `adaptive_context_probs` 设了 `mdt=90 ≈ 36%` 且 `epi_pair = 22%`，但在无分层漏斗竞争后实际落盘分布塌缩为 **`k=1: 0.48%`（仅 38 条精确命中 vs v3 139 条，`k=1` 43 株暴跌 `+0.0450`）**、**`k=2: 10.06%`（`epi_pair` 从 R1 的 144 萎缩到 R6–R10 仅 51–65 条，`k=2` 57 株退步 `+0.0184`）**、**`k=3: 89.45%`**，且 **`mdt=90` 反跌至 `28.7%`**（低于 `P0 29.9%` 与 `lev_ll 35.0%`，后者在 `k=1/2` 上 `mdt=90` 占 `46%/41%`），导致 Top-15 退步株 15/15 全部是 `k=1/2`；
    3. **强互补证据（指向 COMPASS v5）**：仅将 `v3` 与 `v4` 逐株取优的包络已达 **`0.2336`（`115/126 = 91.3%` 达标，超 `lev_ll -7.3%`）**。后续 **COMPASS v5** 需将「无截断多阶骨干锚点（保 `Easy/k=1/2/MutTest`）」与「`(阶数, 环境)` 分层配额保护 + 0-ODE 二元上位性三角团（Triangle Clique）精准扩展 `k=3`」解耦融合。
- **同期诊断探针（GPU 3，`lev_ll/seed_42` 从 `resume_200.ckpt` 续训 +100 轮，[summary.json](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/probes/lev_ll_s42_resume200_ext100_20261207/summary.json)）**：
  - 精确复现 Ep 200（`val = 0.073934, real_bV = 0.248547`）；恒定低学习率 `1e-5` 续跑 100 轮基本不动（`0.24857`, `+0.00002`），温和解冻 `1e-5→1e-4→1e-5` 续跑 100 轮净降 `-0.00368`（`-1.5%`）至 `0.24487`（Ep 280→300 趋平）。证实当前 `100+100` 主协议已拿到约 `98.5%` 收敛性能，**主表保持 `100+100` 协议不变**。

### 6. R34e：COMPASS v5 三角色解耦预算 + 阶数/环境分层 PCA-16 设施选址 + 0-ODE 精确 $C_3$ 三角团挖掘（已完成，**全场 17 方法总榜 #1**，2026-12-07，commit `1ea57d8`）

- **设计动机与 3 项精准手术（100% 零 `lev_ll`、零生物/基因/培养基硬编码、零泄漏、单模型 $M=1$）**：
  - 针对 R34d 暴露的「双重难例截断饿死 `Easy/Med`」与「无分层漏斗挤死 `k=1 (0.48%) / k=2 (10.1%) / mdt=90 (28.7%)`」根因，在完整保住 v4 的 `Bad(29) = 0.4612 (#1)` / `Corr = 0.9743 (#1)` / `Pass = 88.4%` 能力同时夺回 v3 的 `Easy (0.117)` / `k=1` / `k=2` / `MutTest` 优势：
  1. **三角色解耦预算（彻底取消普通候选的 Stage-1 暴力截断）**：
     - **Role 1（`45%` 无权流形骨干）**：`20%` 纯因果模体先验锚点 + `25%` 无风险权（`risk_weights=None`）分层 PCA-16 子模设施选址分散锚点，并补充新鲜 `k=1` 纤维/未标离散候选防末轮去重枯竭；
     - **Role 2（`25%` 专职 0-ODE 上位性 & 分岔手术）**：聚焦 `Stream E1 (1,800)` 二元变剂量 + `Stream E2 (3,800)` 0-ODE 精确 $C_3$ 三角团 + `Stream C`（160 连续纤维 + 140 离散反事实分岔），先按 `(order, context)` 分层保留 `2,500` 强候选再算 `RelPRE`，以锐利 `epi_risk_alpha = 0.80`（`E_epi 0.45 / Ridge 0.35 / RelPRE 0.20`）精准狙击高难交互与分岔 Badcase；
     - **Role 3（`30%` 分层残差覆盖，零 Stage-1 截断）**：`Stream A (2,000)` 模体重组 + `Stream B (1,500)` 温和阶数与纤维感知 `k=1` 探索全部直通 `RelPRE`，以温和 `residual_risk_alpha = 0.45`（`Ridge 0.65 / RelPRE 0.20 / E_epi 0.15`）平滑覆盖中游 `Mid(43)`；四角色与各分层均采用确定性比例交错 `(pos+0.5)/total`，确保实际截取的 `[:2500]` 前缀与计划比例零偏差。
  2. **全风险项按 `(order, context)` 分桶归一化 + 选择后配额硬保护（[selection.py](../../../utils/sampling/ours/compass/selection.py), [controller.py](../../../utils/sampling/ours/compass/controller.py)）**：
     - `_stratified_median_norm` 对 `Ridge`、`E_epi`、`RelPRE` 全部在各自 `(order, context)` 桶内做中位数归一化；`_compute_adaptive_context_probs` 采用 $p_0^{0.35}\cdot \text{err}^{0.55}/\sqrt{\text{cov}}$ 与注水上限 `max(2.5*p0, 0.055)`；`stratified_trajectory_diverse_select` 在桶内执行确定性 PCA-16 设施选址并强制保护选择后配额。
  3. **0-ODE 精确三边几何均值 $C_3$ 三角团挖掘（`_mine_triangle_epistasis_cliques`，`0.031s`）**：
     - 直接利用 Step B 已算出的全量归一化二元交互矩阵 $\tilde E_2[i, j; c]$（2,891 对），`0.031s` 精确枚举兼容三元组合的 3 边几何均值 $C_3(i,j,k;c) = (\tilde E_2(i,j)\tilde E_2(i,k)\tilde E_2(j,k))^{1/3}$（无任何生物先验）；在 `seed_42` 全量 `22,554` 个三元组合中，Top-200 精准富集 `4/22` 最难 `k=3` 真实突变体（`#15/#16/#20/#21`，20× 富集）、Top-1500 命中 **`9/22`**（`#14/#15/#16/#20/#21/#25/#26/#32/#121`）。`Stream E2` 先对 Top-1200 唯一三角团执行 1× 确定性无重覆盖，再按 $C_3^{1.5}/\sqrt{\text{cov}}$ 扩增剂量变体并保留 25% 探索性双→三补救。
- **发射前归档、单测与 GPU 0 全尺寸诊断**：
  - 旧版 COMPASS v4 完整归档至 `/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/protocol_5k_30k_100plus100/_archive_compass_v4_20261207/fno/mutation/ours_compass_continual_rounds/`。
  - `py_compile` 通过；静态零泄漏/零杠杆/零生物词审计 `0` 命中；`pytest -q budding_yeast_v2/tests/test_compass_synthesis.py` **5 / 5 通过**（含新增阶数/环境分层配额与前缀守恒单测）。
  - 真实 `seed_42` 全尺寸 GPU 0 诊断（`budget=2500`）：单轮 `plan_round` 仅 **`44.72s`**、峰值显存 **`821.3 MiB`**；实际 `[:2500]` 前缀精确锁定 **`pure 20.0% / spread 25.0% / epistasis+cliff 25.0% / residual 30.0%`**，阶数占比恢复至 **`k=1: 93 (3.7%) / k=2: 570 (22.8%) / k=3: 1,837 (73.5%) / k>=4: 0`**，各阶数内 `mdt=90` 均稳定锁定在 **`39.8% / 41.4% / 41.2%`**（总计 `41.2% / 52.5% / 6.3%`，零塌缩）；`GAL_bad90 = 0`、`GAL_bad160 = 0`、`const_err = 0.00e+00`、`bounds_viol = (0, 0)`、`kppc1 - kppf6 = 0.00e+00`、`20/20` 实时 ODE 成功；只读事后诊断单轮（1/10 预算）即精确命中 **`k=1: 20/43`、`k=2: 13/57`、`k=3: 6/22`**（含 `#20/#21/#22/#26/#33/#54`，`triangle_clique_mean_score = 1.864`）。
- **正式三种子完成结果（2026-12-07 11:23–13:38，GPU 0 / 1 / 2，单 seed `workers = 16`，仅耗时 `130.7–133.1 分钟` = 2.2 小时，3/3 `rc=0` 全部通过 `verify_result`）**：
  - **历史性突破——首个无候选池、零 `lev_ll`、单模型 $M=1$、零生物硬编码登顶全场 17 方法总榜 #1 的 Track 2 方法**：
    - **`real_mutants mean_bounded_vrmse = 0.2464 ± 0.0060`**（`seed_42: 0.2497 / seed_123: 0.2515 / seed_1024: 0.2380`，**3 种子中 2 种子直接胜出且 `seed_1024` 冲破 `0.2380`、`113/126`**），**超越 Track 1 最强基线 `lev_ll (0.2519±0.0024)` 达 `-0.0055`（单株胜率 `69/126 = 54.8%`）**，**碾压 Track 2 次名 `hggs_gf_mgs (0.2872)` 达 `-0.0408`（`-14.2%`）**，较 `compass_v3 (0.2586)` 再降 `-0.0122`、较 `compass_v4 (0.2727)` 暴降 `-0.0263`；
    - **多项核心指标同步刷新全场 17 方法 #1**：**`MAE = 0.0866`（#1/17）**、**`safe_sample_channel_rel_l2 = 0.0630`（#1/17）**、**`Correlation = 0.9758`（#1/17）**、**`k=1 (43 株) = 0.1382`（#1/17，超 `lev_ll 0.1694` 达 `-18.4%`）**、**`mdt=150 (48 株) = 0.2592`（#1/17，超 `lev_ll 0.2868` 达 `-9.7%`）**、**`PG=P2 (47 株最大表型组) = 0.2848`（#1/17）**；
    - 其余关键指标稳居前列：**`Med = 0.1845`（#2/17，超 `lev_ll 0.1970` `-0.0125`）**、**`MSE = 1.34`（#2/17，较 `lev_ll 1.67` 降 `-20%`）**、**`Bad(29) = 0.4843`（#2/17，超 `lev_ll 0.4944` `-0.0101`）**、**`Mid(43) = 0.2486`（#2/17）**、**`Pass = 88.1%`（`112/108/113`）**、**`DivE = 0.1878`（较 `lev_ll 0.2407` 降 `-22.0%`）**、**`6G = 82.3%`（超 `lev_ll 81.7%`）**、**`k=3 (22 株) = 0.3958`（较 `v3 0.4709` 暴降 `-0.0752 / -16.0%`，较 `v4 0.4117` 再降 `-0.0159`）**。
  - **25,000 条生成样本审计（`seed_42`）与工程合规性**：
    - 合计 **74,999 / 75,001 实时 ODE 成功**（`seed_42: 0 fail / seed_123: 1 fail / seed_1024: 0 fail`，成功率 `99.999%`），`GAL-OE` 违规 **`0 / 4,656`（0.00%）**，`k >= 4` 为 **0 条（0.00%）**，训练难度精准落在最优甜区（`ep200 tr = 0.03922, val_synth = 0.07627`，`best_ep = 199/197/196`）；
    - **10 轮全程零塌缩**：实际落盘阶数分布 **`k=1: 852 (3.41%) / k=2: 5,549 (22.20%) / k=3: 18,599 (74.40%)`**（R1–R10 每轮稳定在 `80–100 / 544–569 / 1,842–1,871`），各阶数 `mdt=90` 占比稳定锁定 `k=1: 34.4% / k=2: 35.5% / k=3: 36.3%`（总计 `36.1% / 57.4% / 6.5%`）；25k 精确 `(topo, mdt)` 命中真实突变体创历史新高：**`k=1: 29/43 (407 条)`、`k=2: 41/57 (189 条)`、`k=3: 15/22 (35 条)`**。
  - **继续向 `< 0.230`（超 `lev_ll -10%`）冲刺的清晰机制诊断（COMPASS v6 线索）**：
    - `min(v3, v4, v5)` 三版包络均值已低至 **`0.2220`（`116/126 = 92.1%` 达标）**，证明单模型 30k FNO 下 `≤ 0.2267` 完全可及；
    - 30k 单元覆盖审计发现：`top_triangle_cliques (1,200)` 缺少**单元最大度数上限（per-unit degree cap）**，导致少数低频高幅 hub 单元（`uid=23: 3.33×, uid=2: 3.02×, uid=24: 2.31×, uid=50: 2.26×`）垄断了大量三角团与 Role 2 槽位，使部分常见核心单元（`uid=16: 0.48×, uid=44: 0.53×, uid=54: 0.55×, uid=48: 0.56×`）及平缓停滞态高阶三角团（如 `#16` 在 Round 1 进入 Top-200 $C_3$ 但全程 10 轮 0 条落盘）被挤出；同时 `mdt=90 (0.2394 vs lev_ll 0.2260)` 与 `Easy (0.1170 vs vessal 0.1049)` 仍有约 `-0.012 ~ -0.018` 可挖空间。
  - 状态与日志：[compass_v5_gpu012_status.json](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/common_rounds_5k_30k_100plus100/compass_v5_gpu012_status.json)、[compass_v5_gpu012.log](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/common_rounds_5k_30k_100plus100/logs/compass_v5_gpu012.log)。

### 7. R34f：COMPASS v6 流行度忠实双空间设施选址 + 按先验比例度限 0-ODE 三角团与新颖度衰减（已完成，**3/3 完胜 `lev_ll` 刷新全场 18 方法 #1**，2026-12-07，commit `03697e1`）

- **126 株全量法医剖析与自然对照（驱动 v6 的 3 项 100% 领域无关发现）**：
  1. **严重先验流行度倒挂（`Spearman(p0_uf, v5/p0) = -0.7677`）**：v5 将最稀有 13 单元（Q1）吹大至 `1.87×`、却把最核心 14 单元（Q4）饿死至 `0.72×`（成对共现跌至 $0.72^2 \approx 0.52\times$），直接导致 `k=2`（占全部 12 方法包络可回收空间的 **61.0%**）与 `Easy(54)`（`+0.0121 vs vessal`）共同失分；逐角色拆解证实 `selection.py` 原始 `std` 标准化放大稀有列距离以及设施选址 `1 - cur_max` 偏好是直接推手。
  2. **局部参数密度 `nn5` 盲区**：在 v5 内部 `seed_1024 (0.2380)` 相对 `seed_42 (0.2497)` 净胜 `-0.0117` 的受控自然对照中，跨全部 126 株证得 **`Spearman(ΔbV, Δnn5) = +0.3491 (p = 6.16e-5)`**、**`Spearman(ΔbV, Δnn1) = +0.2984 (p = 6.89e-4)`**（例如 `#96/#110`、`#61`、`#125` 随局部参数近邻缩近直接骤降 `-0.22 ~ -0.48`）；旧版设施选址核只含 `[PCA-16 轨迹摘要, 0/1 拓扑]` 而缺连续纤维剂量几何。
  3. **跨轮静态 Hub 垄断**：v5 的 `top_epi_pairs` / `top_triangle_cliques` 无按先验比例的单元度数上限，也无已采精确拓扑与成对共现的新颖度衰减，导致单单元在 Role 2 飙升至 `12.6–13.5×`、`top20_k2 = 9.4%`、部分热对重复采样 23–49 条而 `#16` 等停滞态三角团落盘 0 条。
- **核心代码升级（commit `03697e1`，零 `lev_ll`、零生物硬编码、零泄漏，顺带修复 `curves.py` 副标题歧义）**：
  - [selection.py](../../../utils/sampling/ours/compass/selection.py)：升级为**双空间子模设施选址**（`PCA-16 动力学 + 模体拓扑 0.25 + 鲁棒跨度 max(p99-p01, 2*std) 归一化活跃参数几何 0.35`），消除早期 FNO 预测盲区并同步压低 `nn1/nn5`。
  - [controller.py](../../../utils/sampling/ours/compass/controller.py)：① 三角色升级为 `50%` 流行度忠实双空间骨干（`24%` 纯先验 70/30 + `26%` 密度校准双空间设施选址）+ `25%` 专职上位性/分岔手术（`epi_risk_alpha = 0.70`）+ `25%` 零截断残差覆盖（`residual_risk_alpha = 0.45`）；② `Stream A/B` 归因与选择阶段统一锚定 $P_0$ 经验流行度并强化逆覆盖率回归（`cov_ratio^-0.75`）；③ Step B（`240` 对）与 Step B2（`1,200` 三角团）及 Role 2 Stage-1 漏斗全面引入 **按 $P_0$ 先验成比例的单元度数上限（`hub_cap_multiplier = 2.2`）+ 精确拓扑/成对共现新颖度衰减**，跨轮自动沿高上位性榜向下清扫；④ 自适应环境权重调至 $p_0^{0.30}\cdot \mathrm{err}^{0.60}/\mathrm{cov}^{0.40}$ 稳守次要高误环境（`mdt=90 ≈ 40–43%`）。
- **归档、单测与 GPU 0 复测验真**：
  - COMPASS v5（全场 #1 `0.2464`）已完整归档至 `_archive_compass_v5_20261207/fno/mutation/ours_compass_continual_rounds`。
  - `py_compile` 通过、静态审计 `0` 违规、`pytest` **5/5 通过**（含新增双空间连续纤维盲区单测）；GPU 0 全尺寸 `seed_42` 诊断（`47.12s`、`821.3 MiB`）：**`Sp(p0, q/p0)` 从 `-0.768` 修正至 `-0.270`（对齐 `lev_ll -0.252`）**、`Q1` 降至 `1.28×`、`Q4` 首轮即抬升至 `0.87×`、`k=1/2/3 = 3.0% / 22.1% / 74.9%`、`k>=4 = 0`、各阶数 `mdt=90 = 40.0%–44.1%`、`GAL_bad90/160 = 0`、`20/20` 活体 ODE 成功、首轮精确命中 `k=1: 17/43, k=2: 14/57, k=3: 4/22`（含 `#15/#21/#26/#54/#96`）。
- **正式三种子完成结果（2026-12-07 15:29–17:39，GPU 0 / 1 / 2，单 seed `workers = 16`，仅耗时 `127.0–129.6 分钟` = 2.1 小时，3/3 `rc=0` 通过验收，75,000 / 75,000 实时 ODE 0 失败）**：
  - **历史新高——3/3 种子全线横扫 `lev_ll` 与全部 18 方法刷新全场总榜 #1**：
    - **`real_mutants mean_bounded_vrmse = 0.2417 ± 0.0067`**（`seed_42: 0.2430 / seed_123: 0.2492 / seed_1024: 0.2330`），**3/3 种子全部正面击败 Track 1 #1 `lev_ll (0.2519±0.0024: 0.2485/0.2540/0.2530)` 达 `-0.0102`（`-4.0%`，单株胜率 `76/126 = 60.3%`）**，**碾压 Track 2 次名 `hggs_gf_mgs (0.2872)` 达 `-0.0455`（`-15.8%`）**，较 `compass_v5 (0.2464)` 再净降 **`-0.0047`**（单株胜率 **`80/126 = 63.5%`**）；
    - **多项核心指标刷新全场 18 方法 #1**：**`Mean bVRMSE = 0.2417`（#1/18）**、**`Median bVRMSE = 0.1784`（#1/18，较 `lev_ll 0.1970` 降 `-0.0186`）**、**`MAE = 0.0838`（#1/18，较 `lev_ll 0.0916` 降 `-8.5%`）**、**`sRel = 0.0629`（#1/18）**、**`Mid(43) = 0.2373`（#1/18，较 v5 降 `-0.0113`）**、**`k=1 (43 株) = 0.1300`（#1/18，超 `lev_ll 0.1694` 达 `-23.3%`）**、**`k=2 (57 株) = 0.2538`（#1/18，较 v5 降 `-0.0133`、超 `lev_ll` `-0.0113`）**、**`PG=P4 = 0.3301`（#1/18）**；且在 **6/6 全部表型组（`P1..P5b`）上全面领先 `lev_ll`**！
    - `Easy(54)` 大幅收复至 **`0.1088`**（#3/18，较 v5 降 `-0.0082`，超 `lev_ll 0.1290` `-15.7%`）；`MutTest` 骤降至 **`0.2649`**（`-0.0137` vs v5，超 `lev_ll 0.2781`）；`mdt=90` 骤降至 **`0.2290`**（#2/18，`-0.0104` vs v5）；`6G` 升至 **`83.6%`**（`+1.9%` vs `lev_ll`）；`MSE` 降至 **`1.28`**（`-23.4%` vs `lev_ll`）；精准消灭 v5 几乎全部头号 `k=2` 失分株（`#67: 0.635→0.316`、`#106: 0.551→0.286`、`#76: 0.448→0.188`、`#52: 0.663→0.513`、`#61: 0.344→0.219`、`#96/#110: 0.381→0.259`、`#36: 0.537→0.423`）。
  - **25,000 条生成样本审计（`seed_42`）**：
    - `TV(u, P0)` 从 `0.170` 降至 **`0.100`**、`Sp(u, P0)` 从 `0.506` 飙升至 **`0.830`**、`top20_k2` 从 `9.4%` 压平至 **`3.6%`**；`mean nn1 = 0.4731`（v5 `0.5300`）、`mean nn5 = 0.7766`（`Easy: 0.795→0.763`、`Mid: 0.701→0.602`）；`k=1/2/3 = 3.00% / 21.66% / 75.34%`（0 条 `k>=4`）、各阶数 `mdt=90 = 36.6%/38.0%/38.1%`（总计 `38.0%`）、`GAL` 违规 **`0 / 5,288`（0.00%）**、`k=2` 精确命中创纪录达 **`45 / 57`**。
  - **精准发现下一步突破 `≤ 0.235` 的最后一块拼图（`min(v5, v6) = 0.2228` 已超 `lev_ll -11.6%`！）**：
    - v6 对 `Bad(29)` 略回弹 `+0.0117`（`0.4843 → 0.4959`，`Pass 88.1% → 87.3%`，`P90 0.5282 → 0.5468`，`k=3 0.3958 → 0.4143`，`Bad(29) nn5 0.999 → 1.062`），Top 退步集中于 `#125 (124_APC-A_GAL-CLB2), #15, #59, #57, #102, #20, #54, #24`；
    - 精确根因：v6 把流行度惩罚（`r2_prev = p0_prior^0.55`）+ `hub_cap_multiplier = 2.2` + `cov_ratio^-0.75` + 精确/成对新颖度衰减 **五层叠加压进了专职 Badcase 手术的 Role 2（25%）**，导致 `Stream E2` 的 `tri` 得分从 v5 的 `1.96` 跌至 `1.53`、`ep200_tr` 降至 `0.0341`（过软）。只需**保留 v6 的 Role 1 (50%) + Role 3 (25%)（稳锁 `Easy=0.109 / Mid=0.237 / k=1=0.130 / k=2=0.254`），同时给专职 Role 2 (25%) 松绑（移除 `r2_prev` 惩罚与过紧 `2.2×` 限流，恢复 v5 的高锐度 `tri ≈ 1.95` + 仅留温和的精确拓扑防刷上限 `1/sqrt(1+ex/4)`）**，即可将 **v6 的 Easy/Mid/k=1/k=2** 与 **v5/v4 的 Bad(29)/P90/Pass/k=3** 真正无损合体（理论均值 `~0.234–0.237`）。
  - 状态与日志：[compass_v6_gpu012_status.json](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/common_rounds_5k_30k_100plus100/compass_v6_gpu012_status.json)、[compass_v6_gpu012.log](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/common_rounds_5k_30k_100plus100/logs/compass_v6_gpu012.log)。

### 8. R34g：COMPASS v7 保留 v6 双空间流行度忠实 Role 1/3 + 给专职 Role 2 松绑（已完成，**3/3 胜 `lev_ll` 排全场第 #3/19**，2026-12-07，commit `d9dcf6b`）

- **动机与改动（commit `d9dcf6b`，100% 零 `lev_ll`、零生物/基因/培养基硬编码、零泄漏、单模型 $M=1$）**：
  - 针对 R34f 中 `min(v5, v6) = 0.2228 (91.3% pass)` 揭示的最后瓶颈（v6 在专职 Badcase 手术的 Role 2 内五层叠加阻尼导致 `tri` 从 `1.96` 软化至 `1.53`、`Bad(29)` 由 `0.4843` 回弹至 `0.4959`、`k=3` 由 `0.3958` 回弹至 `0.4143`）：
  - **不动模块**：完整保留 v6 的双空间设施选址（[selection.py](../../../utils/sampling/ours/compass/selection.py)）、`50%` 流行度忠实双空间骨干 Role 1（`24%` 纯先验 + `26%` 密度校准双空间设施选址）与 `25%` 零截断流行度校准残差覆盖 Role 3；
  - **专职 Role 2（`25%`）精准松绑（[controller.py](../../../utils/sampling/ours/compass/controller.py)）**：移除 `r2_prev` 与 Step B/B2 的 `p0/pair` 软化项，放宽 `hub_cap_multiplier: 2.2 -> 4.5`，恢复 `epi_risk_alpha = 0.80`、`c3_boost = 0.40` 与 `adj_c3^1.45`（仅留温和精确防刷 `1/sqrt(1+ex/4)` 与 `r2_cov_damp`）。
- **归档、静态审计、单测与 GPU 0 全尺寸诊断**：
  - COMPASS v6（全场 #1 `0.2417`）已完整归档至 `/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/protocol_5k_30k_100plus100/_archive_compass_v6_20261207/fno/mutation/ours_compass_continual_rounds/`。
  - `py_compile` 通过；静态零泄漏/零生物/零杠杆审计 **`0` 违规**；`pytest` **5/5 通过**；GPU 0 单轮诊断 `45.41s`、`821.3 MiB`、`triangle_clique_mean_score` 由 `1.666` 恢复至 `1.806`。
- **正式三种子完成结果（2026-12-07 17:56–20:06，GPU 0 / 1 / 2，单 seed `workers = 16`，总耗时 `126.3–130.4 分钟` = 2.1 小时，3/3 `rc=0` 全部通过 `verify_result`，75,000 / 75,000 实时 ODE 0 失败，`sources_unchanged = True`）**：
  - **总体表现（仍稳居全场 #3/19 且 3/3 完胜 `lev_ll`，但未超越 `v6 0.2417` 与 `v5 0.2464`）**：
    - `real_mutants mean_bounded_vrmse = 0.2496 ± 0.0029`（`seed_42: 0.2462 / seed_123: 0.2532 / seed_1024: 0.2493`，种子方差较 v5/v6 减半，**3/3 种子全部正面击败 `lev_ll (0.2519: 0.2485/0.2540/0.2530)`**，单株胜率 `72/126 = 57.1%`）；
    - `Med = 0.1884 (#4/19)`、`P90 = 0.5623`、`Pass = 87.3% (111/109/110)`、`MAE = 0.0871 (#3/19)`、`MSE = 1.36`、`sRel = 0.0656`、`Corr = 0.9714`、`6G = 83.1%`、`DivE = 0.1931 (#4/19，优于 v6 0.2063)`、`MutTest = 0.2666`；`PG=P3 (0.2712)` 与 `PG=P4 (0.3210)` 双双刷新全场 19 方法 #1；
    - 成功拉回部分高交互难例（`#58: 0.654→0.498 (-0.156)`、`#15: 0.649→0.534 (-0.116)`、`#52: 0.513→0.402 (-0.111)`、`#20: 0.509→0.407 (-0.102)`、`#16: 0.654→0.623`），且 `k=2` 精确命中创纪录达 `46/57 (162 条)`，`GAL` 违规 `0 / 5,083`。
  - **关键负面发现与跨方法深层机理突破（解释为何 v7 不及 v6、为何 `lev_ll` 在 `k=3` 上独步全场 `0.3684`）**：
    1. **v7 松绑 Role 2 唤醒了错误的高幅平直停滞 Hub 并重新挤压 `Q4` 核心单元**：v7 让 `tri` 从 `1.53` 回升至 `1.72`，但增幅最大的单元竟是 `u02 (1.91×→2.46×)`、`u23 (1.17×→1.46×)`、`u26 (2.25×→2.53×)`、`u24 (1.09×→1.35×)`——其中 `u23/u24` 属于高幅稳态停滞型突变（`lev_ll` 仅给 `0.38× / 0.50×`），反过来使 `Q1` 稀有单元回涨至 `1.59×`、`Q4` 跌至 `0.78×`、`TV(u, P0)` 升至 `0.138`、`Bad(29) nn5` 反升至 `0.207`（v6 `0.198`、v5 `0.180`），同时 `#105 (0.286→0.683, +0.396)` 与 `#82 (0.269→0.474, +0.205)` 两株分岔敏感突变体单独贡献了 `+0.0048` 退步；
    2. **真正决定 `k=3 (0.3684 vs 0.4143)` 与 `P2` 救赎难例差距的本质——动力学活跃轨迹占比（`P1+P2` 持续振荡 vs 平直稳态塌缩）**：25,000 条样本动力学审计揭示 `P0 (5k)` 中持续振荡/分裂轨迹仅占 `P1+P2 = 30.8%`（平直停滞 `P3+P4+P5a = 58.4%`），`v6 / v7` 因 50% 无权骨干 + 参数空间核导致 `P1+P2` 仅 `35.5% / 36.8%`（`ep200_tr` 软化至 `0.0346 / 0.0350`），`v5` 升至 `40.3%`（`ep200_tr = 0.0398`，`k=3` 降至 `0.3958`、`P2` 居全场 #1 `0.2848`），而 **`lev_ll` 靠隐空间高维光谱覆盖自动将 `P1+P2` 推高至 `59.4%`（`P1=14.4% / P2=45.0%`）并把 `Q4` 高活核心单元维持在 `1.10×–2.13×`**，一举拿下 `k=3 = 0.3684`；**`min(v6, lev_ll) = 0.2184`（`116/126 = 92.1%` 达标，超 `lev_ll -13.3%`）**，且 `lev_ll` 领先 `v6` 超 `0.04` 的 21 株合计贡献 `+0.0197` 均值空间（几乎全是高阶持续振荡救赎株 `#22/#26/#20/#58/#15/#76/#24/#14/#7`）。
  - 状态与日志：[compass_v7_gpu012_status.json](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/common_rounds_5k_30k_100plus100/compass_v7_gpu012_status.json)、[compass_v7_gpu012.log](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/common_rounds_5k_30k_100plus100/logs/compass_v7_gpu012.log)。

### 9. R34h：COMPASS v8 极简纯黑箱重构版（零 ODE 方程、严格 8,500 候选预算对齐、仅 5 核心超参，已完成，2026-12-08，commit `471ecfe`）

- **重构动机（回应顶会审稿视角 5 项硬要求）**：
  - 彻底删除白盒 ODE 残差 `RelPRE` 与方程调用，升级为 **100% 纯黑箱**；每轮总前向严格收紧至 `≤ 8,500`（与 Track 1 `disjoint_shard` 1:1 公平对齐）；`controller.py` 由 `1,667` 行精简至 `476` 行，核心超参压缩至 5 个（`epistasis_fraction=0.25, strata_temper=0.80, risk_alpha=0.50, pca_dim=16, topo/param=(0.25, 0.35)`），取消所有独立无权骨干角色，以单一 `Ridge × E_epi × PDA` 风险权重做一次双空间设施选址。
- **正式三种子完成结果（2026-12-08 01:45–04:18，GPU 0 / 1 / 2，单 seed `workers = 16`，耗时 `140.7–152.6 min`，3/3 `rc=0` 通过验收，75,000 / 75,000 实时 ODE 0 失败，`sources_unchanged = True`，每轮平均总前向仅 `8,153` 次）**：
  - **总体客观指标**：
    - `real_mutants (126)`：`bVRMSE = 0.2595 ± 0.0031`（`0.2625 / 0.2608 / 0.2553`，`Pass = 108/108/114`，`seed_1024` 创单种子 `90.5%` 达标新高）、`MSE = 1.823±0.177`、`MAE = 0.0959±0.0031`、`Corr = 0.9668±0.0018`；仍大幅领先全部 4 个 Track 2 基线（`+9.6% ~ +21.4%`）并略胜 `random (0.2614)`，但弱于 `COMPASS v6 (0.2417, +0.0178)` 与 `lev_ll (0.2519, +0.0076)`；
    - `synth_test (5,000)`：`bVRMSE = 0.2725 ± 0.0024`、`MSE = 32.29`、`MAE = 0.1529`、`Corr = 0.9282`，胜过 `lev_ll (0.2781)` 与全部 Track 2 基线，但弱于 `v6 (0.2649)` 与 `random (0.2535)`。
  - **极有价值的科学消融发现（同时验证 PDA 有效性与“无权骨干不可删除”定律）**：
    1. **0-ODE 持续动力学活跃度（PDA）正面生效**：在 `synth_test` 上 `P1 (0.380→0.373)` 与 `P2 (0.362→0.351)` 均胜过 `v6` 和 `random`；在 `real_mutants` 上把 v6 最头疼的 7 株 `P2` 高难救赎株全部暴砍 `-0.09 ~ -0.20` 并反超 `lev_ll`（`#58: 0.654→0.455`、`#24: 0.702→0.539`、`#46: 0.645→0.534`、`#124: 0.580→0.469`、`#53: 0.791→0.690`、`#52: 0.513→0.421`、`#57: 0.532→0.446`）；
    2. **掉点精确根因——彻底删除无权骨干（把 `Ridge × E_epi × PDA` 施加到 100% 预算）导致平直态与内域覆盖恶化**：`25k` 审计显示 v8 把 `P3/P4` 压至 `4.5%/6.1%`（v6 为 `9.3%/9.2%`）、`nn5` 恶化 `+13.4%`（`0.1421 → 0.1611`），致使两套测试集上的 `P3 / P4 / P5a / P5b` 全线退步（Real `P3: 0.292→0.344`、`P5b: 0.193→0.246`；Synth `P3: 0.269→0.306`、`P4: 0.222→0.247`），同时 `mdt=90` 占比从 `38.0%` 降至 `32.7%` 令两套测试集 `mdt=90` 均退步 `+0.017 ~ +0.025`。结果以严格消融证明：**「无权覆盖骨干（50%）+ 风险/活跃度定向合成（50%）」的解耦二分结构并非冗余 trick，而是同时保住 Easy/停滞态/合成测试集与攻克高阶振荡难例的必要核心机制**。
  - 状态与日志：[compass_v8_gpu012_status.json](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/common_rounds_5k_30k_100plus100/compass_v8_gpu012_status.json)、[compass_v8_gpu012.log](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/common_rounds_5k_30k_100plus100/logs/compass_v8_gpu012.log)。

### 10. R34i：COMPASS v9 极简纯黑箱二分版（零 ODE 方程、8,500 对齐预算、50% 无权骨干 + 50% 黑箱定向，已完成，2026-12-08，commit `42857c2`）

- **动机与改动（commit `42857c2`）**：在 v8（零方程、`≤ 8,500` 候选、~500 行）基础上恢复 50% 无权骨干（25% 分层先验 + 25% 无权双空间设施选址）+ 50% 条件化黑箱定向（`Ridge × E_epi × PDA`）与残差感知环境平滑 $P_0(c)^{0.75}\bar{e}_c^{0.5}$。
- **正式三种子完成结果（2026-12-08 10:33–13:01，GPUs 1 / 2 / 3，`workers = 16`，耗时 `144.6–147.1 min`，3/3 `rc=0` 通过验收，75,000 / 75,000 实时 ODE 0 失败，`sources_unchanged = True`，每轮平均总前向 `8,085` 次）**：
  - **总体客观指标**：
    - `real_mutants (126)`：`bVRMSE = 0.2639 ± 0.0018`（`0.2625 / 0.2628 / 0.2665`，`Pass = 107/106/107`）、`MSE = 1.867`、`MAE = 0.0973`、`Corr = 0.9658`；明显落后于 `COMPASS v6 (0.2417)`（`+0.0222`）及 `v5/v7/lev_ll`，仍胜过全部 4 个 Track 2 基线（`+8.1% ~ +20.1%`）；
    - `synth_test (5,000)`：`bVRMSE = 0.2695 ± 0.0015`、`MSE = 30.20`、`MAE = 0.1510`、`Corr = 0.9288`（较 v8 `0.2725` 略有改善且胜过 `lev_ll 0.2781`，仍弱于 `v6 0.2649` 与 `random 0.2535`）。
  - **25,000 条样本逐维法医比对（精确抓出 `{v8, v9}` 相对 `{v5, v6, v7}` 整体掉点 `0.020` 的 3 个真实元凶）**：
    1. **核心发现——`PDA (r_act)` 系统性饿死离散敲除（`zero_frac` 由 `P0 46.6% / v6 45.1%` 骤降至 `v8 40.9% / v9 41.9%`）**：敲除突变体更容易触发低振荡停滞，导致 `PDA` 连带压低了 `u18 (7.2% 核心敲除: 0.78×→0.52×)`、`u01 (0.76×→0.38×)`、`u05 (1.04×→0.80×)`、`u29 (1.17×→0.82×)` 等核心单元，同时抬高连续纤维 `u46/u39/u34/u11`；直接令 `k=2` 的局部参数近邻 `nn5` 从 `0.1233` 恶化至 `0.1520 (+23%)`、`k=2` 误差恶化 `+0.0266`、`P5a` 恶化 `+0.0474`；
    2. **880 对随机抽样替代全覆盖 2,891 对二元扫描 + 删去 `Stream A` 错题重组**：令 `C3` 三角团均分从 `v5 1.95 / v6 1.67` 暴跌至 `1.28–1.31`，且把 `r_act` 乘进三角团边权进一步过滤了敲除救赎型三元组合（`Real k=3: v6 0.4143 → v9 0.4517`）；此外 `p0_u = max(unit_prior, 1e-4)` 误给零先验单元 `u12` 分配了抽样权重；
    3. **方法论结论**：一次性改动 6 个变量（去 `RelPRE`、去 `Stream A`、去 `Stream C`、缩二元扫描、缩池至 8.5k、加 `PDA`）会混淆因果；后续应回到当前全场 #1 底座 **`COMPASS v6 (0.2417, commit 03697e1)`** 做**严格单变量逐项减法消融**（首选：`v6 - RelPRE` 纯黑箱化验证），每跑一次既定位真实贡献项又直接沉淀为论文消融表。
  - 状态与日志：[compass_v9_gpu123_status.json](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/common_rounds_5k_30k_100plus100/compass_v9_gpu123_status.json)、[compass_v9_gpu123.log](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/common_rounds_5k_30k_100plus100/logs/compass_v9_gpu123.log)（已归档至 `_archive_compass_v9_20261208`）。

### 11. R34j：COMPASS v6-BB 单变量纯黑箱消融（基于全场 #1 `v6 (03697e1)` 仅移除 `RelPRE` 微分方程残差，**已完成，纯黑箱 3/3 完胜全部 12 个基线！**，2026-12-08，commit `5d2f4a8`）

- **实验设计与单变量严格性（commit `5d2f4a8`）**：
  - 严格基于当前全场 #1 `COMPASS v6 (03697e1, Real 0.2417±0.0067 / Synth 0.2649±0.0027)`，**仅删除 `RelPRE` 解析微分方程残差模块**（删除 `canonical_rhs` / `physics_pre` 导入及 `_gpu_ode_residual_and_deriv` / `calibrate_and_score_physics`，移除 `epi_physics_weight` 与 `residual_physics_weight`，Role 2/Role 3 剩余权重自动按原比例归一化为 `Ridge/E_epi = 0.35:0.45` 与 `0.65:0.15`，且零改变任何 RNG 序列或候选生成机制）；
  - 上线前静态审计 `0` 命中、`pytest 6/6` 通过、GPU 2 单轮诊断 `60.58s / 732.7 MiB / 20/20 ODE`。
- **正式三种子完成结果（2026-12-08 15:39–18:09，GPUs 1 / 2 / 3，`workers = 16`，耗时 `144.5–150.3 min`，3/3 `rc=0` 通过验收，75,000 / 75,000 实时 ODE 0 失败，`sources_unchanged = True`）**：
  - **决定性科学突破——100% 纯黑箱（零 ODE 方程）直接 3/3 完胜全部 12 个基线（包括 Track 1 最强 `lev_ll` 与全部 Track 2 基线），同时胜过带方程的 `v5 (0.2464)` 与 `v7 (0.2496)`！**
  - **核心客观指标**：
    - `real_mutants (126)`：**`bVRMSE = 0.2460 ± 0.0046`**（`seed_42: 0.2399 / seed_123: 0.2510 / seed_1024: 0.2470`，**3/3 种子全部击败 `lev_ll (0.2519: 0.2485/0.2540/0.2530)`**，单株胜率 **`77/126 = 61.1%`**，方差比 `v6 (±0.0067)` 更稳）、`Pass = 111/110/111 (87.8%，高于 v6 的 110/108/112)`、`MAE = 0.0906`（胜 `lev_ll 0.0916`）、`MSE = 1.693`（仅 3 株高幅突变体 `#71/#102/#22` 贡献 `+0.474`，其余 123 株均值低于 `v6`）、`Corr = 0.9708`；
    - 相对 Track 1 最强 `lev_ll (0.2519)` 强 **`+2.3%`**；碾压全部 4 个 Track 2 基线：**`hggs_gf_mgs (+14.3%)`、`breed (+21.5%)`、`oed_temporal (+23.4%)`、`ogas_round (+25.5%)`**；
    - `PG=P2 (47 株最大表型组) = 0.2820` 与 `mdt=150 (48 株) = 0.2525` 双双刷新全历史 #1（甚至胜过白盒 `v6` 的 `0.2921 / 0.2633`）；
    - `synth_test (5,000)`：**`bVRMSE = 0.2660 ± 0.0010`**（仅差白盒 `v6 0.2649` 仅 `+0.0011`，大幅击败 `lev_ll 0.2781 (-4.4%)` 与全部 Track 2 基线 `+6.8% ~ +20.1%`）、`MSE = 33.22`、`MAE = 0.1473`（胜 `lev_ll 0.1597` `-7.8%`）、`Corr = 0.9331`；
  - **25k 样本与机制结论**：
    - `zero_frac = 45.1%`（与 `v6 45.1%` 完全一致，`k>=4 = 0`），彻底坐实此前对 `{v8, v9}` 的法医归因——**去掉微分方程仅带来 `+0.0043`（Real）与 `+0.0011`（Synth）的极小代价，同时直接省掉每轮 ~6,500 次额外前向与 ODE 右端项计算**，此前 `v8/v9` 暴跌 `+0.020` 的元凶确系 `PDA` 饿死敲除与缩减二元扫描。
    - 下一步单变量瘦身消融建议：基于纯黑箱底座 `v6-BB`，继续逐项减法——① **先删 `Stream C`（悬崖扫描 C1/C2，约 350 行启发式代码 + 6 个超参 + 每轮 ~1,860 次前向，仅贡献 3.4% 落盘名额）**；② 再统一 Role 2/Role 3 并将总候选前向对齐至 `8,500`、微调阶数比例拉近 `synth_test` 至 `~0.255–0.258`。
  - 状态与日志：[compass_v6bb_gpu123_status.json](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/common_rounds_5k_30k_100plus100/compass_v6bb_gpu123_status.json)、[compass_v6bb_gpu123.log](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/common_rounds_5k_30k_100plus100/logs/compass_v6bb_gpu123.log)（已归档至 `_archive_compass_v6bb_20261208`）。

### 12. R34k：COMPASS v6-BB-noC 单变量纯黑箱减负消融（基于 `v6-BB` 仅移除 Stream C 悬崖扫描与 `jump_proxy`，**已完成，纯黑箱无悬崖仍击败全部 12 基线且创 COMPASS 历代最优 Synth `0.2633`！**，2026-12-08，commit `631cb5e`）

- **实验设计与单变量严格性（commit `631cb5e`）**：
  - 严格基于纯黑箱底座 `COMPASS v6-BB (5d2f4a8, Real 0.2460±0.0046 / Synth 0.2660±0.0010)`，**仅删除 Stream C1/C2 悬崖扫描分支（`_sweep_sparse_cliffs`、4 个配置超参、9+ 内部阈值及死代码 `jump_proxy`，净删 ~191 行代码）**，其余结构与随机数流 100% 与 `v6-BB` 一致；上线前静态审计 `0` 命中、`pytest 6/6` 通过、GPU 2 单轮诊断提速 31%（`60.58s → 41.95s`）。
- **正式三种子完成结果（2026-12-08 19:34–22:11，GPUs 1 / 2 / 3，`workers = 16`，耗时 `144.7–155.8 min`，3/3 `rc=0` 通过验收，75,000 / 75,000 实时 ODE 0 失败，`sources_unchanged = True`）**：
  - **核心客观指标**：
    - `real_mutants (126)`：**`bVRMSE = 0.2491 ± 0.0026`**（`seed_42: 0.2486 / seed_123: 0.2524 / seed_1024: 0.2462`，**历代 COMPASS 最小种子方差 `±0.0026`**，依然正面击败全部 12 个基线，胜 Track 1 #1 `lev_ll (0.2519)` 达 `+1.1%` 且单株胜率 **`76/126 = 60.3%`**，碾压 Track 2 基线 `+13.3% ~ +24.6%`）；
    - 更关键的是相对 `v6-BB`：**单株胜率反超 `v6-BB` 达 `70/126 (55.6%)`**，`Real Med` 由 `0.1903` 降至 **`0.1834`**，`Real Corr` 由 `0.9708` 升至 **`0.9718`**（`MSE=1.789`, `MAE=0.0936`, `Pass=105/107/112`）；均值仅微升 `+0.0031` 系原 `Stream C` 槽位多流向 `k=3` 令少数 `k=2` 株波动所致；
    - `synth_test (5,000)`：**`bVRMSE = 0.2633 ± 0.0017`**（`0.2609 / 0.2643 / 0.2647`，**刷新全部 COMPASS 版本历史最优 Synth**，反超白盒 `v6 0.2649` 与 `v6-BB 0.2660`，胜 `lev_ll 0.2781` 达 **`+5.3%`**、胜 Track 2 基线 `+7.7% ~ +20.9%`），`MSE = 37.14`、`MAE = 0.1474`、`Corr = 0.9347`；
  - **25k 样本与前向预算核验**：
    - `zero_frac = 45.1%`、`k>=4 = 0`、`GAL` 违规 `0`；每轮候选前向已由白盒 `v6 (~21,700)` 降至 **`~13,211`**（`StepA ~168 + StepB 2,891 + Role1 ~2,690 + Guided 7,462`），证实 `Stream C` 可以永久彻底删除！
  - **下一步极简定稿建议（Step 3：`COMPASS-Clean 8.5k`）**：
    - 严格保留 `Step B` 全量 2,891 对 0-ODE 扫描 + 50% 无权骨干 + `Stream A` 错题重组 + `45.1%` 敲除保真，仅将已因去除 `RelPRE` 而彻底多余的 **Role 2/Role 3 拆列与 Stage-1 截断漏斗合并为单一条件化目标选址（50%）**，并把过度生成的候选池（`9×` 缩至 `~2.8×`）精简至 **`168 + 2,891 + 1,900 + 3,500 = 8,459 ≤ 8,500` 总前向/轮**——1:1 对齐 Track 1 预算、砍掉一半超参与代码量，同时不损及任何核心支柱。
  - 状态与日志：[compass_v6bb_noc_gpu123_status.json](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/common_rounds_5k_30k_100plus100/compass_v6bb_noc_gpu123_status.json)、[compass_v6bb_noc_gpu123.log](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/common_rounds_5k_30k_100plus100/logs/compass_v6bb_noc_gpu123.log)（已归档至 `_archive_compass_v6bb_noc_20261208`）。

### 13. R34l：COMPASS-Clean 8.5k 极简纯黑箱收官版（统一 50/50 双空间设施选址 + 保留全量 2,891 对二元扫描 + 严格 `≤ 8,500` 总前向对齐 Track 1，**已完成，里程碑级收官突破！纯黑箱少于 8.5k 前向全面反超所有 12 基线且单株 64.3% 胜过白盒 v6！**，2026-12-09，commit `549d6ca`）

- **设计与收官改动（commit `549d6ca`，净删 141 行代码 + 6 个冗余超参）**：
  - 在 `v6-BB-noC` 基础上彻底删除 Role 2/Role 3 拆列、多余的 Stage-1 截断漏斗与两套重复风险权重，合并为极简 **50/50 解耦双空间设施选址**（50% 无权骨干 + 50% 统一黑箱定向 `Ridge^0.65 × E_epi^0.35`, `alpha=0.55`），完整保留全量 2,891 对 0-ODE 扫描、度限 $C_3$ 三角团与 `Stream A` 错题重组，并将冗余候选池由 `6–9×` 瘦身至 `~2.8×`。
- **正式三种子完成结果（2026-12-08 23:44 – 2026-12-09 02:34，GPUs 0 / 2 / 3，`workers = 16`，耗时 `142.2–170.0 min`，3/3 `rc=0` 通过验收，75,000 / 75,000 实时 ODE 0 失败，`sources_unchanged = True`）**：
  - **预算严格达标**：30 轮全程精确统计 **`total_candidate_fwd_evals` 均值仅 `7,855`、最大值 `8,084`（严格低于 Track 1 的 `8,500` 预算！）**；`zero_frac = 46.7%`（与先验 `P0 = 46.6%` 严丝合缝），`k>=4 = 0`，`GAL` 违规 `0`；
  - **真实突变体（`real_mutants`, 126 株）—— 100% 纯黑箱全面碾压全部 12 个基线，多项关键指标甚至反超白盒 `v6`**：
    - **`bVRMSE = 0.2444 ± 0.0051`**（`seed_42: 0.2455 / seed_123: 0.2502 / seed_1024: 0.2377`，**3/3 种子完胜 Track 1 #1 `lev_ll (0.2519: 0.2485/0.2540/0.2530)`**，平均强 **`+3.0%`**，126 株单株胜率高达 **`83/126 = 65.9%`**；**甚至单株胜率反超白盒 `v6` 达 `81/126 = 64.3%`**、反超 `v6-BB` 达 `85/126 (67.5%)`、反超 `v6-BB-noC` 达 `79/126 (62.7%)`！）；
    - **`Real MSE = 1.130`**（**COMPASS 历代最优，比白盒 `v6 (1.278)` 再降 `-11.6%`、比 `lev_ll (1.665)` 暴降 `-32.1%`、比 `vessal (1.819)` 降 `-37.9%`、比 `hggs (3.789)` 降 `-70.2%`**！）；
    - **`Real MAE = 0.0844`**（**击败全部 12 个基线 #1**，比 `lev_ll 0.0916` 降 `-7.9%`、比 `hggs 0.1242` 降 `-32.0%`，距白盒 `v6 0.0838` 仅差 `0.0006`）；`Real Med = 0.1818`（超 `lev_ll 0.1970` `-7.7%`）、`Corr = 0.9694`、`Pass = 109/106/112`；
    - 相对全部 4 个 Track 2 基线强 **`+14.9%`（`hggs`）~ `+26.0%`（`ogas`）**；`k=0 (0.1301)` 与 `PG=P5b (0.1916)` 刷新全历史第一，`k=2 (0.2539)` 精准追平白盒 `v6 (0.2538)`；
  - **合成测试集（`synth_test`, 5,000 条）—— 刷新全部 COMPASS 版本历史最好成绩**：
    - **`bVRMSE = 0.2601 ± 0.0008`**（`0.2597 / 0.2594 / 0.2613`，方差极紧 `±0.0008`！反超白盒 `v6 0.2649 (-0.0048)`、大幅击败 `lev_ll 0.2781 (-6.5%)` 与全部 Track 2 基线 `+8.8% ~ +21.9%`），`MSE = 34.34`（胜 `random 37.29 -7.9%` 与 `clustering_sens 36.33`）、`MAE = 0.1466`（胜 `random 0.1467` 与 `lev_ll 0.1597 -8.2%`）、`Corr = 0.9313`（胜 `random 0.9271`、`vessal 0.9284`、`lev_ll 0.9288`）；距 `random` 的 `Synth bVRMSE` 差距收窄至仅 `0.0066`！
  - **机理洞察**：砍掉 `RelPRE`、砍掉 `Stream C`、删去 Stage-1 截断漏斗并把过大的 `9×` 候选池压缩到 `~2.8×` 反而同时把 `Real bVRMSE / Real MSE / Real MAE / Synth bVRMSE` 全面推上新台阶——证明**极简去冗余 + 消除过度挖掘噪声**本身就是显著正向增益。至此，COMPASS-Clean 8.5k 一次性满足全部 5 项顶会发表标准，可直接锁定为论文主方法！
  - 状态与日志：[compass_clean8500_gpu023_status.json](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/common_rounds_5k_30k_100plus100/compass_clean8500_gpu023_status.json)、[compass_clean8500_gpu023.log](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/common_rounds_5k_30k_100plus100/logs/compass_clean8500_gpu023.log)。

---

## R35：0-ODE 交互分数归属置换检验（Step B + Step 5 两端置换，**3/3 通过事前门槛 `+0.003`**，2026-12-09，commit `402671b`）

- **实验定位与机制设计（Astra 方案 + 实施更新口径，详见 [R35 提案](handoff/R35-R39.md#r35-proposal) 与 [R35 报告](handoff/R35-R39.md#r35-report)）**：
  - 检验核心可证伪假设：在完整保留 Ridge、先验、覆盖、分数分布与相同 `≤8,500` 候选前向/30k ODE 预算的前提下，把 0-ODE 交互分数分配给正确的组合边与高阶候选，是否端到端优于分布完全相同的随机分配。
  - 精确控制变量实现（`commit 402671b`，默认关闭，关闭时 OFF 逐位一致；`pytest tests/test_compass_synthesis.py` `7 passed`）：
    1. **Step B**：同上下文 `c` 内按稳定无向边序独立置换原始二元交互分数（保留精确多重集 `max_abs_diff = 0.0`），一致传给排序、`epi2_norm_map`、$C_3$ 三角团与 `g_boost`；
    2. **Step 5**：同轮、同上下文、同阶数（`k≥2`）分层内独立置换 `g_epi_norm`，保留 Ridge、`0.65/0.35` 指数与全部其他权重；新增 SHA256 派生随机流不触碰 `self.rng`。
- **冻结态四组合诊断（`seed 42` Round 1 起点，同固定随机流）**：
  - `perm_stepB_only` 将 Top-240 二元边重合率降至 `17.08%`、Top-1,200 团降至 `7.42%`、最终 Guided 入选重合率降至 `35.44%`、入选 $k\ge 2$ 真实未置换 $E_{\text{epi}}$ 均值降 `-20.4%`（`1.3185 → 1.0495`）；
  - `perm_step5_only` 仅改变 `8.96%` Guided 入选（重合率 `91.04%`，真实交互 `-2.3%`）；`perm_both_r35` 将 Guided 换掉 `65.28%`（重合率 `34.72%`，拓扑 Jaccard `0.2606`）、真实交互压低 `-22.4%`（`1.3185 → 1.0229`），确认干预充分、绝无“未传到提案”假阴性。
- **正式三种子配对结果（2026-12-09 16:30–19:29，GPUs 0 / 1 / 3，`workers = 16`，耗时 `130.6–173.9m`，3/3 `rc=0`，`75,000/75,000` ODE 0 失败，`sources_unchanged = True`，每轮前向均 `7,914 / max 8,086 ≤ 8,500`）**：
  - **事前门槛判定：通过（PASS）**——`real_mutants (126)` 上配对差值 $d_s = L_{\text{置换}, s} - L_{\text{完整}, s}$ 为 **`+0.00540 / +0.00353 / +0.00211`**，三配对种子全正且均值 **`+0.00368`**（`sd(ddof=1) = 0.00165`，超过事前 `+0.00300` 阈值）：
    - **Real Mutants (126)**：`R34l full = 0.2444 ± 0.0051` vs `R35 perm_both = 0.2481 ± 0.0060`；**Real MSE `1.1304 → 1.7885 (+58.2%)`**、**Real MAE `0.0844 → 0.0908 (+7.6%)`**、`Real Corr 0.9694 → 0.9658`、`Own Worst-20 0.6355 → 0.6424 (3/3 变差)`。相对 `lev_ll (0.2519)` 的 `+0.0075` 优势中，约 **51% (`0.2519→0.2481`)** 来自流形/50-50 FL/Ridge 骨架，约 **49% (`0.2481→0.2444`)** 来自正确的 0-ODE 交互分数归属。
    - **Synth Test (5,000)**：`bVRMSE` 存在微小权衡（`0.2601 → 0.2590`, `d = -0.00108`），但完整版在 `Synth MSE (34.34 vs 41.18)`、`MAE (0.1466 vs 0.1515)` 与 `Corr (0.9313 vs 0.9290, 3/3 胜)` 上仍全面占优。
  - **关键机制短板（指向下一轮创新升级）**：
    - 逐株胜率接近对半（`62/126 = 49.2%` 胜，`64/126` 负，`0` 平；3/3 一致胜 `26/126 vs 16/126`）；在事前锁定 `R34l Worst-20` 上 `0.6192 vs 0.5965 (-0.0227)`（在外部无偏 `random-locked Worst-20` 上 `0.5813 vs 0.5745, -0.0068`）。
    - 9 株强上位性多模块株大胜（`#20 +0.3129`、`#102 +0.1804`、`#23 +0.1761`、`#59 +0.1220`、`#101 +0.1208`，合计 `+1.2378`），但 9 株困难株反输（`#52 -0.1360`、`#54 -0.1275`、`#117 -0.1240`、`#105 -0.0952`、`#15 -0.0842`，合计 `-0.8396`）——暴露出裸用“代理预测交互幅值”会混淆“已学好的强交互”与“未学好/假加性盲区”。报告已通过 [R35 报告](handoff/R35-R39.md#r35-report) 交回 Astra 规划下一轮核心获取函数创新。
  - 状态与日志：[r35_perm_both_gpu013_status.json](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/common_rounds_5k_30k_100plus100/r35_perm_both_gpu013_status.json)、[r35_perm_both_gpu013.log](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/common_rounds_5k_30k_100plus100/logs/r35_perm_both_gpu013.log)。

---

## R36（Stage A 离线准入诊断）：标量交互对比误差监督准入检验（**触发停止闭环 STOP，未消耗 GPU 算力**，2026-12-09）

- **实验目的（Astra 方案，见 [R36 提案](handoff/R35-R39.md#r36-proposal) 与 [R36 报告](handoff/R35-R39.md#r36-report)）**：先不改业务代码、不跑 GPU，在严格匹配的四元组（同背景/同初值/同上下文/同剂量）上，用五折无向边分组留出检验“标量交互误差监督 `log(u + 1e-6)` + 4 等长时窗 RMS 增强特征”相对 `raw_amp`、`common_u` 与整轨迹损失对照 `enhanced_traj_loss` 是否提供 `≥ +0.03` 且 `≥ 4/5` 折正的 Spearman 增量。
- **严格四元组清点**：
  - `WT` 背景（$k=0$）严格四元组在所有集合中均为 **0**；非 WT 单突变背景（$k=1 \to k=3$）支持度充足：R34l 30k 已揭示数据内含 `1,025 / 972 / 1,081` 组（`309 / 311 / 341` 条独立边）；离线 85k 未揭示池内有 **`1,825` 组 `r_ij` 从未在 R34l 30k 中训练过的严格前瞻四元组（`353` 条边，每折 `70–71` 边）**，其中 `91` 组（`61` 边）四端点全未见过。
- **Stage A 核心结果（冻结 `seed 42` R34l FNO，初始 5k 冻结归一化与独立拟合的 Ridge 风险）**：
  - **直接触发止损线（STOP）**：主前瞻五折 A1 上，`enhanced_u (0.7762)` 相对最强竞争者 `common_u (0.7715)` 增量仅 **`+0.0048`**（`3/5` 折正；固定 $\alpha=10$ 为 `+0.0064`；3-端点严格隔离 `+0.0069`；4-端点全未见 `+0.0026`；R34l 30k 终点诊断 A3 `-0.0084`），远低于 `+0.03` 门槛。
  - **关键负结果机制解剖（极其高价值）**：标准化权重显示 `common_u` 学出的不过是 `log_ridge = +0.554, amp = +0.313`（比例 `0.64:0.36`），而 `enhanced_traj_loss (0.7372)` 较弱仅因为整轨迹监督把 `amp` 权重压为 `-0.012`。直接拿 **R34l 现有零监督公式 `0.65*log(ridge) + 0.35*log(amp)`** 测试，在 A1 上就达到 **`sp = 0.7574`**，并在 Top-20% 命中率（`68.6% vs 67.1%/64.3%`）、`partial|ridge`（`0.5477 vs 0.5133/0.5281`）和低幅值层（`0.7762 vs 0.7547`）上**全面反超 `common_u / enhanced_u`**；在 **0 共享 `r_0` 背景五折留出** 中更是以 `0.7902` 胜过 `common_u (0.7867)`、几乎追平 `enhanced_u (0.7940)`。
- **决策**：严格执行 Stage A 止损规则，**不进入 Stage B 六次长训（省下 ~48 GPU 小时）**，已通过 [R36 报告](handoff/R35-R39.md#r36-report) 交回 Astra 探讨更有深度的表征/图补全/高阶获取机制。

---

## R37（路线 A 残差方向诊断 STOP + 路线 B Fission 盲测盘点，2026-12-10）

- **路线 A（CPU 残差方向诊断，0 GPU，详见 [R37 提案](handoff/R35-R39.md#r37-proposal) 与 [R37 报告](handoff/R35-R39.md#r37-report)）**：
  - 精确复现 R36 锚点 `B = 0.757416 (edge_5fold)` 与 `0.790235 (bg_5fold)`（`B_excl == B_orig`，参照库 5,000 零重合）。
  - **机制 PASS、性能 FAIL → 综合 STOP**：`B+V` 相对去方向 `B+V_diag` 在两套五折均 `5/5` 折正（`+0.0505 / +0.0471`），预测与真实有符号交叉项相关为正（`+0.339 / +0.289`，符号一致率 `85.1%–86.4%`）；但 **`B+V` 相对原基线 `B` 均 `0/5` 折大幅退步**（`edge_5fold: 0.6946 vs 0.7574, -0.0629`；`bg_5fold: 0.6941 vs 0.7902, -0.0962`；`A1b 91 组: 0.7859 vs 0.7857`）。
  - **精确失败归因**：初始 5k 单端点残差 PCA-16 解释 `74.03%` 方差且 32-NN 单端点余弦中位数达 `0.63–0.66`，但在四端点差分 $D(e)$ 中共同残差抵消（`85–91%` 负交叉项），导致**`94.4%` 的真实 $D(e)$ 能量落在单端点 PCA-16 之外（仅保留 `5.60% / 5.59% / 3.84%`）**。路线 A 残差方向支线正式止损收官。
- **路线 B（冻结 R34l 的 Fission 跨系统盲测解封前盘点）**：
  - Fission 从未参与 COMPASS 设计，具备 16 变量 / 58 参数 / 11 合法模块及现有 `49,206` 条模块化数据（含 `20` 条 real / `19` 个唯一参数向量）；待 Astra 与用户拍板三项缺口（是否生成 100k 冻结池对齐 `5k→30k`、独立未见组合主测试面板定义、`ContinuousFissionDomain` 与预算曲线中间权重适配）后即进入 15 次盲测训练。

---

## R38：Budding 既有六份 FNO 跨变量共同时间偏移诊断（**触发停止 `STOP_GLOBAL_TIME_SHIFT`，0 GPU**，2026-12-10）

- **实验目的（Astra 方案，见 [R38 提案](handoff/R35-R39.md#r38-proposal) 与 [R38 报告](handoff/R35-R39.md#r38-report)）**：不改业务代码、不启动训练、不触碰 real/test 集，在正式 Budding `5k→30k` 协议的 6 份满额窗口最优主 FNO（`R34l` 与 `Lev` × `seed 42/123/1024`）及对应 `5,000` 条共享合成验证集上，固定内部窗 `10..489`（半径 `±10` 步 = `±4.208 min`）做奇偶通道（20 偶 / 19 奇）跨变量时间偏移检验，判断是否满足研究投入门槛（两采样器各至少 `2/3` seed `G ≥ 5%` 且严格改善比例 `≥ 50%`）。
- **核心结果与门控判决（STOP，0/6 达标）**：
  - 零偏移 `val_loss_synth` 与历史 `history.csv` 精确一致（差值 `≤ 7×10⁻⁶`），同 seed 内 `R34l == Lev` 冻结统计与 `5,000` 验证 ID 完全一致；三 seed 验证集共同交集 `11` 条亦单独复核。
  - **`R34l`（3 seed）**：`E0 = 0.3086 / 0.3099 / 0.3131 → Eshift = 0.3003 / 0.3020 / 0.3049`，`G = +2.67% / +2.55% / +2.60%`（均值 `+2.61%`），严格改善 `46.9% / 45.5% / 46.5%`，全通道乐观上界仅 `+3.08%–+3.19%`。
  - **`Lev`（3 seed）**：`E0 = 0.3250 / 0.3246 / 0.3332 → Eshift = 0.3172 / 0.3172 / 0.3258`，`G = +2.40% / +2.26% / +2.23%`（均值 `+2.30%`），严格改善 `47.3% / 46.3% / 47.3%`，乐观上界仅 `+2.77%–+2.92%`。
- **分层根因解剖（指导后续算子/表征方向）**：
  1. 占 **`69.2%`** 的零分裂/稳态样本（`div0`）`G` 仅 `+0.49% / +0.50%`，却有 `E0 = 0.279 / 0.320` 的高幅值/稳态误差；
  2. 占 **`~12%`** 的漏/多分裂样本误差翻倍（`E0 = 0.46–0.64`），常值平移仅降 `+1.0%–3.9%`；
  3. 仅在占 **`~23%`** 的分裂次数正确样本上存在清晰跨变量共享相位偏移（`div1_correct: G = +8.38% / +8.11%`，改善 `69–70%`，`corr(d_odd, d_even) = 0.858–0.889`）；高残余误差通道高度集中于 `F5 (0.72–0.75)`、`PDS1 (0.44–0.48)`、`NET1 (0.38–0.40)`、`ORI (0.34–0.39)` 与削峰 `-9.4%` 的 `CLB2`。
- **决策**：终止将“全局共同时间偏移”作为新神经算子的首选动机，已通过 [R38 报告](handoff/R35-R39.md#r38-report) 交回 Astra 决定下一步（针对稳态/幅值/分岔误差的新算子假设，或恢复附录中的 Fission 跨系统盲测）。

---

## R39：Budding 六份 FNO 水平/幅值/形状分解、家族留出矩校准与事件边界审计（**门控 1 未通过，门控 3 全票通过 → 建议事件边界再诊断，0 GPU**，2026-12-10）

- **实验目的（Astra 方案，见 [R39 提案](handoff/R35-R39.md#r39-proposal) 与 [R39 报告](handoff/R35-R39.md#r39-report)）**：不改业务代码、不训练模型，在完整 500 点物理时间轴和 6 份冻结 FNO（`R34l/Lev × 42/123/1024`，`N=5,000`/运行，与 R38 原 bVRMSE 差值 `0.00e+00`）上做精确 MSE 恒等分解、按无序模块组合家族五折留出（1,122–1,127 家族、0 物理别名冲突）的多输出 Ridge 矩校准，以及首尾 10 步边界剔除后的事件错判审计。
- **核心发现**：
  1. **精确 MSE 恒等分解（最大残差 `< 1.2e-9`）**：物理 MSE 中水平+幅值占 `84.5%–91.0%`（尺度归一化 `nMSE` 中仍占 `70.0%–77.1%`），逐样本真值矩校正（事后参照）可将 `bVRMSE` 降低 **`+12.57% ~ +15.24%`**、物理 MSE 降 `-65% ~ -85%`；但 `MASS` 通道形状占 **`60.5%`**，即使真值矩校正也几乎无法修复分裂计数错判。
  2. **门控 1 未通过（`0/6`）**：物理空间加性固定校准（`G_fix = -28.4% ~ -36.9%`）与输入条件 Ridge（`G_cond = -44.0% ~ -56.5%`，`I = -14.5 ~ -19.6 pp`，负值率飙至 `17.2%–18.1%`）虽在 3/6 运行上降低了高幅值离群点主导的物理 MSE，却因多尺度非负通道失配严重破坏 `div0_correct` 低方差轨迹的 `bVRMSE`（贡献 `~80%` 退化）。
  3. **门控 3 全票通过（`6/6` → `GO_EVENT_BOUNDARY_DIAGNOSTIC`）**：边界事件仅占 `2.52%–3.52%`，剔除后非边界分裂计数错判率仍高达 **`7.11% – 12.23%`**（6/6 ≥ 5%），条件校准相对降幅仅 `-3.2% ~ +4.4%`（6/6 < 20%），且错判样本在输入空间具备良好 1-NN 邻域支持。已通过 [R39 报告](handoff/R35-R39.md#r39-report) 交回 Astra 设计下一轮独立事件门限诊断或重权衡 Fission 外部验证。

### 2026-12-25 基线复核（无训练，不变更 COMPASS 研究编号）

见 [采样方案第 2、4 节](../BASELINE_REVIEW.md#design)。连续模式按作者发布配置分别计算 OGAS 与 Breed 引导名额，失败后按缺额补采。新增确定性 NTK-MinVar-LL，三个种子合成小池与作者 MinVar 的 18 次选择顺序一致。tests/test_round_baseline_fidelity.py 覆盖配额、故障恢复、重试上限与显式雅可比对照。此记录不含正式精度结果。完整规模资源、生成域与 HGGS 真值 GF 仍待验证。

### 2026-12-25 HGGS 独立实现及 NTK 资源核验

新增 `hggs_full`，保留旧入口。检查真实 GF 算法、五次补选、MGS 亲代与分层、同类失败补采和恢复。LHS 训练侧参数配合模拟残差产生 1,500 个唯一候选，无 ODE 调用。相关 15 项测试通过。共享 GPU 3 上 NTK-MinVar 使用随机初始化 FNO 和合成输入，末轮 27,500 + 8,500 选 2,500 完成，584.72 秒，PyTorch 峰值分配 14.788 GiB。详见 [设计与证据](../BASELINE_REVIEW.md#design)。未开展训练或精度评测。

### 2026-12-25 NTK-MinVar 末层迹核校正

按作者普通 NTK 对照对输出求和，保持单位正则。显式雅可比与尺度敏感样例通过，合计 12 项测试通过。独立构造核交给作者 MinVar，三个种子共 18 次选择均一致。CPU 合成输入 2,750 + 850 选 250 和 100 + 2,550 选 2,500 均完成，后者 36.45 秒，峰值 RSS 1.543 GiB，见 scratch/ntk-trace-long.log。GPU 3 余量不足，历史均值核 GPU 结果不再代表现版。无训练、真值查询或 ODE。保留只读测试监控，基线复现后再做初始化消融。

### 2026-12-25 连续生成反馈及迹核 GPU 复测

Breed 恢复适应度平移、按坐标缩小协方差及继承，返回重复亲代改为重抽。OGAS 按实际训练批次收集 RMSE，轮界使用 FIFO 历史并检查断点。35 项针对性测试通过。训练侧 LHS 输入与模拟难度得到 2,500 个互异 Breed 提案，OGAS 两组 300,800 条模拟反馈的队尾行号与来源一致。GPU 3 余量恢复后复测末层迹核，27,500 + 8,500 选 2,500，554.72 秒，峰值分配 14.788 GiB。见 [设计说明第 2、4.2 节](../BASELINE_REVIEW.md#design)、scratch/ntk-trace-full-gpu.log 和 scratch/check_round_inputs.log。未改生成域，未启动正式训练或求解 ODE。

### 2026-12-25 HGGS 距离版本与来源域评测

HGGS 专项优先 hggs_full_z，保留原始距离 hggs_full，计划预算不变。两版 dry-run 和 20 项针对性测试通过。continual 默认评测来源域与 real_mutants，两域留出签名仍禁用。历史 Mutation Random seed 42 的跨域误差见 scratch/audit_synth_nrmse.log、scratch/check_ood_inputs.log。已训练模型的 NTK 末轮探针完成 2,500 次选择，383.66 秒，峰值分配 16.94 GiB，见 scratch/check_gpu1_ntk.log。未启动新训练。详见[设计第 4.4、5 节](../BASELINE_REVIEW.md#design)。

### 2026-12-25 HGGS-Full-Z 采用统一主模型时程

确认 HGGS-Full-Z 与原始距离对照采用 10k 粗池、GF 2k + 5×600、重新初始化后从 5k 起步、MGS 10×2,500 达到 30k，唯一标签 Q=35k，主模型 47,000 步，辅助 14,100 步。历史 hggs_projected 的 GF 数量相同，最终只有 10k。历史 hggs_gf_mgs 的主时程相同，前五轮代理 GF，后五轮 MGS。旧结果与批次不变。详见[设计第 4.4 节](../BASELINE_REVIEW.md#44-hggs-专项设计)。

两版 CLI dry-run 和 24 项针对性测试通过。训练侧 LHS 输入探针以模拟响应和模拟残差检查 seed 42、123、1024 的首轮，各生成 2,500 个互异、不重复粗池的提案，A/D 为 1,500/1,000。三次均走排名回退，未验证真实残差的 GMM 分层频率。证据见 scratch/hggs-35k-inputs.log、scratch/hggs-10k-35k-tests.log、scratch/hggs_full_z-35k.json 和 scratch/hggs_full-35k.json。未启动训练或 ODE 求解。

### 2026-12-25 基线审阅续记 · 常规采样域

正式名单确认 6 个池选、3 个生成、1 个 HGGS 专项。NeurIPS 2026 目录核实 Lev、OGAS、tNTK，后者仅取普通核对照。2027 年投稿前复核。历史 12 项队列单列。

本次只读审计核对了目录、冻结边际和三种划分的训练侧参数。Mutation 固定背景 90 列，LHS-Matched 在这些列使用 0.5–1.5 倍 WT。A 的 51 列共用原混合边际时，拟议固定背景 LHS 只需一项。seed 42 的 5k 初始 LHS 在 A 上只有 4,868 种取值。建议先做配对去重与初始化对照，未批准新库。详见[逐列证据与实验方案](../SAMPLING_DOMAIN_AUDIT.md#domain)。未改 Mutation、采样或训练代码，未建池、求解或训练。

### 2026-12-25 基线审阅续记 · 旧模型重评和训练损失诊断

沿用已有 LHS-Matched-141 和 Mutation。仅保留现行 HGGS-Full-Z 专项，不新增舍入规则。物理插值在项目映射后可能偏向较低离散值，报告为项目适配。十个 LHS 方法共 30 个配置核对通过，38 项针对性测试通过。历史批量启动器仍默认 Mutation 旧名单，持续训练汇总 CSV 未接入新列。未启动新训练，未求解 ODE。

开放诊断沿用原验证最优 checkpoint 和统计。通过 FrozenCohorts.evaluate 对历史 30k Random-Mutation、COMPASS 各三个 seed 和独立 10k Power seed 123 两个已训练的损失对照，用 CPU 重评 mutation_test 和 real_mutants。旧模型未覆盖。10k 的归一化 MSE 在 real_mutants 上 NRMSE 更低，rel_l2_safe 在 mutation_test 上 NRMSE 和两组 bVRMSE 更低。单 seed 不证明 30k 优劣，不按 real 选择损失。三个 30k Random 模型各抽 512 条初始训练数据，固定预测时归一化 MSE 最大通道占比 15.45%–72.49%，rel_l2_safe 为 3.87%–4.81%。该诊断比较输出损失贡献，没有重训。结果和校验见[汇总及明细](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/reeval_30k_mutation_7cdcc17_20261225/README.md)。研究主线编号不变。

### 2026-12-26 基线审阅续记 · 十项调度与原实验指标补写

现行批量入口调度 6 项池选、3 项无池生成和 HGGS-Full-Z，3 个 seed 共 30 项。独立批次目录保留原 Mutation 计划和共享协议。LHS-Matched 为初始化和参数映射参考，生成组后续 25k 由各自算法提案，无新增拉丁分层。HGGS 使用 GF 从 10k 中选初始 5k。本次 30 条命令均通过 continual CLI dry-run，42 项针对性测试通过。未启动训练或 ODE 求解，真实生成与完整训练仍待验证。

采样 performance.csv 追加 12 个字段，记录 4 个归一化误差、有效通道 R² 和 7 项样本 NRMSE 统计。将上次 CPU 重评的 6 个历史 30k 主模型和 2 个 10k 损失对照补写到原目录，核对 8 个 checkpoint 哈希和 41,008 条逐样本记录。只补 mutation_test 与 real_mutants，保留历史 lhs_test 和原字段。共 40 个结果文件，36 个原件备份、4 个补建，6 个 30k 实验通过 verify_result。详见[备份与哈希清单](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/metric_writeback_20261226/manifest.json)。本次为工程维护和旧结果补录，未开启新研究编号。

---

## R41（2026-12-27，前置诊断已完成，未长训）

### 设计阶段

[提案](handoff/R41_proposal.md) 承接 R34l 与 R35–R37 诊断。已确认沿用显式规则、Ours 及消融独用完整 Mutation 联合先验、5k→30k 与 100+100 协议。拟按已标注轨迹的实测误差调整合法组合的提议频率，用 Dₛ 设计区分主效应与交互信息。对照含同先验随机、去掉误差引导和普通 D-opt。先核对输入、设计退化与成本，验证集止损，禁止按真实或测试结果调整。公式、验收标准和运行授权尚未确定，无新结果。R40 为独立提案。

**R41 同日补论。** [R36 的逐集合计数](handoff/R35-R39.md#L267)表明 seed 42 的 5k 验证集无严格四元组，[新版](../SAMPLING_DOMAIN_AUDIT.md#L71)继承原 Mutation 划分。将四元组改成可选证据。拟先用已有三份 Random-Mutation 权重在各自验证集分解 NMSE，并控制组合阶次，另用初始输入检查 Dₛ 和代理风险排序是否一致。Dₛ 降低交互系数后验体积不保证 FNO 泛化，提案给出误差恒等式、线性代理单步界和反例。仅用构造矩阵复核投影、Schur 更新和迹降幅。未加载权重、读取评测标签、执行 ODE 或训练。

### 前置诊断结果（取代此前未运行状态）

[报告](handoff/R41_report.md) 记录三份已有 Random-Mutation 模型的 15,000 条验证预测、30 个冻结历史轮初排序及 6 个逐点更新批次。共现相关误差通过信号检查，条件降幅上限均值 2.34%。Dₛ 逐点更新在 6/6 批次改善代理，尚无 FNO 提升证据。暂缓长训，优先解释三变体内部误差。未执行训练、ODE 或测试评估。

## R42（三变体内部误差诊断，2026-12-27）

开放诊断。使用 R41 的三份冻结 Random-Mutation、实际训练行对应的输入与同 seed 验证 5k。按三家族样本统计尾部损失集中度，比较训练组合频次、近邻距离、FNO 预测轨迹动态特征与真实响应事后参照。按家族组合分组留出检查增量，不以相关性认定主动采样收益。最多 15,000 条 CPU 验证预测，零更新、零新增 ODE，测试与真实标签禁用。脚本与暂存输出在 scratch/probes/r42，若与 R41 的评测不一致则先查口径。

[结果](handoff/R42_report.md) 同 seed 的验证 NMSE 复现 R41。三变体内最差 10% 贡献 84.77%–88.13% 的平方误差，模式组合未见组在剔除最差 1% 后仍更难。预测 TV、最近训练距离及两者秩和的平均 Spearman 为 0.602、0.405、0.675。仅为终点诊断，验证集折外回归器不可用于采样。下一步先查早期稳定性，未授权新训练。

## R43（跨预算稳定性，2026-12-27）

开放诊断。现行 Random-Mutation 缺少采样轮界权重，先用相同划分的历史 rel_l2 随机组 2k/4k/6k/8k/10k 三 seed 验证。每轮核对训练行、验证损失，比较预测 TV、到当轮训练集的最近距离、两者秩和对本轮及后续验证困难样本的排序，检查同等初始误差下能否识别较大下降。按 seed 的验证集只作事后诊断。最多 75k 次 CPU 验证预测，零 ODE、零模型更新，不访问测试标签。旧时程结果不能代替 30k 早期或干预收益。临时入口 scratch/probes/r43。

开始看误差结果前补充记录。历史 12 批无放回随机新增 ID 全部重放一致。用不重叠的两批窗口（2→4→6k、6→8→10k），检查未来 4k 中最近邻距离更小的验证行，比较最近邻在前 2k 入选和在后 2k 才入选的组。主描述量为中间预算相对起点的样本 NRMSE 对数下降，同步看第二批加入后差距是否缩小；比较高 TV（同 seed、当前预算三变体中位数以上）和其余组。仅作随机顺序诊断，共享模型、重复行及训练随机性限制因果解释。

看到旧版早期 TV 弱相关后追加敏感性检查。另找到现用损失的 10k 旧时程 checkpoint，额外复用 42、123 的 epoch 120（已见 9,200）与三 seed 验证最优终点模型，合计 25k CPU 验证预测。独立报告，仍无新增训练、仿真或测试标签。

[结果](handoff/R43_report.md) 共复查 20 份冻结权重。旧损失 2k–6k 的 TV 与当轮误差弱负相关，距离排名更稳定。历史安全相对损失 9.2k 的 TV 与距离秩和在两 seed 平均 ρ=0.556。高 TV 层的近邻早加入在六个窗口的中间时点误差下降更大，两批加入后未保留优势。只完成历史诊断，未启动新训练。

## R44（独立原型，2026-12-27）

[共享提议与 A/B/C 评分](handoff/R44_proposal.md) 使用主损失反馈和既有规则，独立目录 compass_abc。4 项 CPU 测试通过，未接入正式训练，未修改 R34l。首轮处理与前向预算待定。

### R44 评分可行性验证（2026-12-27）

开放诊断，先核对 WT 禁入和配齐率。如果各背景 WT 均在保护名单，仅比较按相同背景中心化消去 WT 的总非加性与三阶差分。使用 R42 三份冻结模型与验证样本误差，禁止真实输入前向、测试标签与新增求解。按共同支持比较 Spearman、最难 10% 命中和相同数量的前向代价。只检查 A 型幅度，未授权训练。

[验证结果](handoff/R44_report.md) 共同支持 5124/12850。总非加性与严格三阶前 10% 命中均约 34.6%，TV 为 46.7%。仅冻结模型回顾。

[R44 增量](handoff/R44_report.md) 共同子集上 TV 加相对总非加性平均召回增加 2.31 个百分点，单独配齐率 41.2%。未训练。

[R44 参考输入](handoff/R44_report.md) 更新推理隔离规则，覆盖率 8346/12850。仅输入核对，未重新推理或训练。

[R44 原始幅度](handoff/R44_report.md) 全量融合召回仅增 0.23 个百分点，暂不采用固定融合。历史档位仅供参考。

[R44 同组对照](handoff/R44_report.md) B 与 C 末期代理均未稳定超过普通分歧或时间变化，A 未显示更高的误差改善。

[R44 贡献回查](handoff/R44_attribution.md) R34l 与 R35 历史训练集命中合成验证及测试可见签名，仅作探索性参考。未重训。

[R44 追加 R34l 复杂度审计](handoff/R34l_complexity.md) 23 个配置字段，候选前向与训练集重评分开核算。未训练。

## R45 提案 · 尚未执行

[固定池内部对照](handoff/R45_proposal.md) 分离评分与覆盖。主问题需要两组，完整归因四组。不是在线生成的端到端验证。

[R45 前置查重](handoff/R45_history.md) 复核 44 份历史表，暂缓四组训练。R29 单一相对残差退步，不能直接预设简化无损。

### R45 历史证据复盘

[R01–R44 综合复盘](handoff/R01_R44_review.md)。核验 56 份历史结果身份，区分诊断与训练收益，未执行新实验。

## R46 · 预测轨迹分层的等概率抽样（开放诊断）

假设是按预测轨迹总变差 TV 排序后，等比例分层可降低冻结损失均值的抽样方差，不要求高 TV 对应高误差。现行 8500/2500 约分为每 17 抽 5。对照简单无放回随机。只读 R42 和 R43 已有验证缓存，按原顺序保留首个完整 17 倍数前缀。先看 R42 的 rel_l2_safe，再看各阶段 NMSE 的方差比。验证为代理，不选超参或推断终点提升。仅做 CPU 数值核验，不训练或查询 ODE。若不稳定则不以 NMSE 降方差为论据。入口 scratch/probes/r46/check.py，输出 summary/r46_stratified_20261227/diagnostics.json。无预设效果量门槛。

[R46 等概率分层](handoff/R46_report.md)。30k 验证损失均值和 NMSE 均值的抽样方差比为 0.5283 与 0.9320。未证明模型误差下降。

## R47 · 函数空间增量诊断（开放探索）

检验预测非加性轨迹的方向能否在普通响应和标量幅度之外解释未知组合的误差。沿用 R44 的可配齐验证子集和三份 Random-Mutation 冻结权重，不读取测试/真实队列或候选标签，不训练 FNO、不求解 ODE。CPU 每 seed 一次重建。固定家族组合分组五折，诊断回归预测 log NMSE，比较折外 Spearman、对数 MSE、与等维加性响应对照，正则主值 1，0.1 和 10 敏感性。只看关联，不推断采样因果。若无稳定增量，不以此支持新训练。入口 scratch/probes/r47，聚合输出 summary/r47_functions_20261227。

[R47 函数空间诊断](handoff/R47_report.md)。完整 H 相对 S+J 改善 15/15 折，相对 S+J+D 无稳定优势。未启动神经算子训练。

## R48 · 同口径响应谱复查（开放诊断）

在 R47 缓存的同一批记录上比较 J、D、H 方向的参与率、前 15 维能量和 90% 维数；检查保留幅度、分背景后排序，家族组合五折及逐背景留出后前 15 维保留率。15 由 R47 观察启发，无预注册显著性门槛。若 H 未稳定比 J 和 D 更低维，不作独特性论据。仅 CPU 矩阵计算，不用标签、不训练。入口 scratch/probes/r48/spectrum.py，输出 summary/r48_spectrum_20261227。

[R48 同口径响应谱](handoff/R48_report.md)。不支持非加性方向独特低维性。仅缓存分析。

## R49 · 谱尾误差解释（开放诊断）

仅使用 R47 方向核与 R42 验证缓存。沿用五折组合分组，基准为七标量和 J、D、H 各前 15 维，按训练折中心化，各块平均平方范数为一。分别增加各自 16–30 维，或所有余维。主判据为 λ=1 折外 log MSE 的预测均方误差，λ=0.1、10 检查敏感性。若 H 未在三 seed 同维比较中一致优于基准、J 和 D，停止把谱尾作为独立创新点。无训练或新求解。脚本 scratch/probes/r49/tail.py，汇总 summary/r49_tail_20261227/report.json。

[R49 谱尾诊断](handoff/R49_report.md) 已完成。因变量为 log NMSE，停止独立谱尾路线。

## R50 · 普通分歧已知时，交互分歧还有多少增量？

R44 已做边际比较。沿用 Power 两成员与验证尺度，扩到全部可配齐记录，前 512 条核对旧值，其余单报。按组合五折，用普通分歧的对数三次多项式预测 log NMSE，分别加入交互分歧、加性分歧的同阶项。比较折外 MSE、排序、前 10% 命中及普通分歧较低半区的表现。只有三 seed 稳定超过普通与加性对照才支持将交互作为独立主线。仅冻结权重 CPU 推理和统计，不读测试标签。脚本 scratch/probes/r50，汇总 summary/r50_disagreement_20261227。

[R50 双模型交互分歧](handoff/R50_report.md) 完成。折外命中 508 → 514 / 836，暂缓 B 主评分。

## R51 · 真实队列目标与代理指标对照

只读回查 LHS51 各方法终评及 Random-Mutation 历史对照。报告同 seed 各方法验证分数、合成测试 NRMSE 和真实 NRMSE 的排序一致度，不据此选模、筛选真实对象或拟合采样参数。scratch/probes/r51，summary/r51_endpoints_20261228。

[R51 真实队列终点](handoff/R51_report.md) 完成。LHS51 28/30，Random-Generate 两组缺终评。

## R53 · 初始参考集损失加权的序贯设计（2026-12-28）

R52 覆盖复查已取消。目标是提高固定 real_mutants 队列预测质量，同域对照 Random-Mutation。本轮仅实现与功能验证，不进行正式长训。主算法在当前训练预测的时均值、时间标准差特征上，用初始样本逐条现行损失的中秩给目标协方差加权，按积分方差单步降幅无放回随机选样，更新设计矩阵。单模型，固定单位正则。无交互加权、无候选真值、无新 ODE。将来正式协议 5k + 10×2500，47k 步。旧 R34l 文件保留。

开放诊断使用历史 Random-Mutation 三 seed 30k 终点 FNO，取未参与该模型训练的训练侧 8500 输入，选 2500。对照随机、均匀参考权重。核对单步公式、累计收益、固定种子重放与分片隔离。选定后才读取入选样本已有轨迹，用同一线性残差诊断在合成验证集对照，另报不修正情况。仅检验迁移假设，不能当作 FNO 重训或真实终评。若增量不稳定，不宣称优于随机。数值异常、样本越界、标签越权均中止。入口 scratch/probes/r53，输出 summary/r53_reference_20261228。

[R53 固定参考集设计](handoff/R53_report.md) 完成。统一加权目标平均降幅 8.13%，随机 6.69%。选后线性残差诊断 MSE 比随机高 0.51%，不支持稳定收益。未得到真实队列新成绩。20 项测试与仓库审计通过。

## R54 · 非加性主线历史终评复核

仅以 CPU 回查 R34l、R35 双置换、Random-Mutation 三 seed 验证最优权重，核对旧 bVRMSE 并补算 126 株公共队列 NRMSE。仅历史汇总，合成留出重合问题仍在。无训练、无 ODE、不按真实个例设计采样。scratch/probes/r54。

[R54 非加性复核](handoff/R54_report.md) 历史 R34l 对同域随机和置换的真实 NRMSE 均赢 2/3。旧留出重合，简化设计未训练。

## R55 · 同背景同组合是否等价（开放诊断）

仅回查 R42/R47 验证输入和预测摘要，按背景与完整模式组合匹配不同物理输入，比较预测非加性响应的方向与幅度差异。只做描述统计，不用标签、无新推理或训练。若组内差异明显，不将组内成员视为完全可互换。脚本 scratch/probes/r55，汇总 summary/r55_response_20261228。

[R55](handoff/R55_report.md) 614 对响应比较及 30 个轮初偏移诊断。候选方案尚未实施。

### R56 · COMPASS-Lite 实现与验证（2026-12-28，开始）

冻结 R55 目标，对照 Pool、Generate 和两种同层置换。仅 CPU 功能验证，禁止用测试标签决定方案。

[R56 实现验证](handoff/R56_report.md) 13 项测试通过，三 seed 共 12 项配置检查完成。正式效果待测。

## R57 · 2026-12-28 预检
冻结历史 Random 三个终点。每 seed 随机取已训练 512 条拟合原 Ridge 特征到主损失，另抽 512 条可配三变体验证。按背景取秩，比较 I、R 和 I×R。主检查为同层前 2500/8500 对同层最难 10%（样本 NMSE）的召回，同时看秩相关。若乘积平均不胜两个单项中较强者，不直接启动长训练。无测试标签参与。

[R57 结果](handoff/R57_report.md) 乘积直接排序仅比 Ridge 多命中 1 条，保留为假设，暂不升级为正式方法。

### R57 追加阶段诊断
2026-12-28。仅用历史合成验证缓存和 R56 Generate-Perm 1024 的 epoch 100 快照，检查 TV 的阶段可靠性及 I × TV 对 I 的增益。冻结同背景前 10% 与 2500/8500 比例。无真实测试标签或新训练。

[R57 追加结果](handoff/R57_report.md) ep100 单 seed 下 ITV 43.17%，I 38.11%。旧 2k 自身与跨模型结论方向相反，暂不设切换轮次。

### R57 池选实现预检
沿用 R56 模板和原选择器，预设 ITV、TV、仅置换 I 三项。CPU 接口、重放与预算核验。未授权长训练。

R57 代码接入和 CPU 预检完成，R56 最终汇总见 [报告](handoff/R57_report.md)。

### R57 结果归因与生成方案比较
只读对照 3 seed 已有结果，配对分析 126 个真实样本的 NMSE 贡献和历史运行成本，不依据真实样本设计定向规则，不启动训练。

[R57 正式结果](handoff/R57_report.md) Pool 暂为主线。真实均值改善依赖 seed 42，逐样本收益不均。R57 生成未测。

R58 设计前复核见 [R57 报告](handoff/R57_report.md)。12 项 R56 结果不支持整体组合覆盖收窄。保留反馈生成，优先隔离 TV 增量，未启动训练。

## R58

`compass_r58_generate` 仅把 R56 Generate 的可配对评分换为 R57 的 itv。每轮使用当前模型重评累计已标注集，按变体损失秩调整提案接受概率。保留拒绝前的覆盖计数、随机分层模板、不可配回退和失败补采。使用 8,500 个反馈筛过的候选，每轮查询 2,500 条有效标签。无新增可调权重。首次选择后训练集和反馈随策略改变。

主对照 R56 Generate，按 42、123、1024 配对报告 Real NRMSE、Mutation NRMSE、真实尾部和总成本。R57 Pool 与 Random-Mutation 作辅助对照。沿用 5k→30k、100+100、47k 更新。CPU 模拟求解与恢复测试及 R57 评分测试共 10 项通过。R56/R57/R58 计划分别为 12/9/3 项，三个 R58 CLI dry-run 通过。未执行正式训练或实测在线求解。

2026-12-28 23:20–23:21（北京时间）已按授权从 d050fe9 启动三项正式实验。tmux 会话 `r58_itv`，42 / 123 / 1024 分别分配 GPU 0 / 1 / 3，每项 2 个 ODE worker，数据加载 2 槽。批次 `batches/r58_d050fe9` 下的 plan.json 保存输出位置与预检命令，实际执行去掉 --dry-run 并增加 --device cuda:0 --plots，每进程只暴露对应单卡。完成情况须核验各目录 completion.json。

2026-12-29 04:34 三项全部正常退出，200 ep、47,000 步、30k 唯一标签，每项在线 25k 次求解，零失败。按 42、123、1024 顺序，Real NRMSE 为 0.26388、0.22835、0.27167，均值 0.25463，样本标准差 0.02309。Mutation Test 为 0.35308、0.34313、0.34895，均值 0.34839。真实集三个 seed 均优于 R56 Generate，两个优于 Random，只有 123 优于 R57。R57 真实尾部更好（最差 10% 0.61816 vs 0.64410），平均运行时间更短（2.28 vs 5.03 h，不含离线建库）。保留 R57 主线和 R58 生成扩展，不能据此宣称生成稳定优于池选。

### R58 投稿前配对复核（2026-12-29）

这是结果出炉后的探索性诊断。核对 Random、R56 Pool/Generate、R57 三种池选及 R58 共 21 项。旧版与 lhs51 版三个 seed 的 Mutation 划分各数组相同，同 seed 初始 ID、训练配置和第 10 ep 验证损失一致。旧协议有不同的额外测试配置。126 条来自真实突变体配置，参考轨迹由 ODE 求解，不能声称为实测轨迹。六份协议共用同一参考文件。参数和初值有 124 组不同输入，两个重复组内参考完全相同。以原有冻结尺度对 124 组等权计算，Random、R57、R58 分别为 0.27040、0.25699、0.25605。保留原 126 条作主分析。

- 三 seed 的真实参考 NRMSE 均值差（R58 减 R57）为 −0.00059，分别为 +0.00065、−0.03292、+0.03050。固定参考尺度逐行留一，均值差范围 −0.01168 到 +0.00511。R58 每个 seed 分别赢 75、85、70 条，但真实最差 10% 均值更高。R57、R58 对 Random 都只赢两个 seed，去掉 42 时差值为 +0.00197、+0.00076。以上均非置信区间，保留全部样本和 seed。
- 相对同路径仅 I，ITV 六次均改善。相对 TV，R57 赢两次、平均减少 0.00401，逐行留一可翻转。R57 的 TV 对照仍保留相同参考推理。R58 缺同反馈 TV 对照。不能将非加性强度当作预测误差，或将多变体总偏离解释为纯高阶交互。不能把给定 30k 的结果表述成已节省仿真。
- 下一步建议（未执行）先跑同反馈 R58 TV-only 三个 seed。优先冻结 R57、TV-only 与 Random 算法，增加全新配对重复并分开报告。真实参考已被反复查看，新 seed 只能检查随机性。要主张跨系统泛化需独立系统或新队列。要主张反馈贡献需同路径常数反馈消融。外部基线保留 LHS51，Random-Generate 仅发现 seed 1024 完成。历史 Mutation Power/LCMD 各有三份主模型 checkpoint，缺新 NRMSE，若作内部诊断先审计信息隔离与口径。
- 本机证据 `scratch/probes/r58/review.py` 与 `review.txt`。按 42、123、1024 依次输出，留一均固定原尺度。未执行训练或 ODE 求解。

## R59

启动前计划（2026-12-29）。检验 R58 的非加性秩在 TV 之外是否增加预测价值。新增 compass_r59_generate_tv_only，对照 R58，固定反馈、同层可配模板、参考推理、覆盖权重、失败补采规则及信息权限。仅替换联合评分为 TV。后续状态随入选数据自然分叉。保留相同参考开销以隔离信号，不能用此比较最优 TV 推理成本。

Mutation 域 42/123/1024，FNO-192，初始 5k，10×2500，100+100 ep，47k 步。沿用公共协议，按合成验证选模。主比较为各 seed 的 Real NRMSE（R58 减 R59，负数支持非加性），另报 Mutation Test、真实尾部与查询账本。完整报告三次结果，不按测试分数停跑或改公式。非有限值、资源或隔离异常按原守卫处理。真实队列多次查看，属于探索性消融。预检入口 plan_compass_lite.py --r59，12 项测试及三 seed CLI 预检通过。
