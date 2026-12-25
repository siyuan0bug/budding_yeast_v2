# 10 个采样基线复核与运行决策

2026-12-26。范围为当前 LHS-Matched-141 批次的 10 个入口、3 个 seed 和生成/池选公共路径。本文复核选样机制，未启动主模型训练、GPU 满载测试或真实 ODE。文中“保留”指适合比较标注清楚的迁移版本。没有验证最终性能。

**建议**　保留 10 项。Breed 已切换为实际训练批次反馈，正式队列已增加跨文件验收。OGAS 已按公开 MLP 版本适配。HGGS-Full-Z 继续单列。主模型当前用 rel_l2_safe。Breed 和 OGAS 同步使用它的逐轨迹值，作者的 nRMSE 仅用于对照。没有证据表明换反馈会提升所有测试集成绩。

## 1. 证据及公共实验路径

下文 S 代表仓库内 `utils/sampling/`，R 代表项目父目录下 `baselines/sampling/`。作者快照为 al4pde c183431、bmdal_reg 08c28e1、LevDataDiversity 1aca946、transport_ntk fcd580d、ogas dfc8f38（melissa 子模块 be91967d）、HGGS abf9387。OGAS 本地 PDF 为 v1，另核对 [v2 正文式 (4) 和附录 B](https://arxiv.org/pdf/2606.09949v2)。其他方法以表中标出的公开执行路径为依据。运行库继续独立实现。

- [队列](../../scripts/launch/run_common_rounds_gpu03.py#L39)指定方法和 LHS，实际时程由 [SCHEDULE](../../scripts/launch/common_rounds_30k.py#L19) 传入 [continual CLI](../../utils/sampling/continual/cli.py#L26)。直接省略 schedule 的 CLI 默认采用 60% 采集期、persistent 和 projected，不能代替本批。
- [runner.py](../../utils/sampling/continual/runner.py#L492) 的 run_continual 从 90k 训练候选中取初始 5k，剩余按冻结顺序分成 10 × 8,500。每轮末加 2,500。训练前向用 235 × 128 个槽位/ep，主模型共 47,000 步。GrowingDataset.__getitems__ 按行号取模后按槽位抽取，余数由队首承担。每个样本的曝光次数可能相差一次，追加顺序会影响曝光。见 S/generation/hggs_stages.py:48–60。
- [验证及留出](../../utils/sampling/generation/cohorts.py#L35) 读取验证与测试响应，用于评估及用户保留的监控。两域留出输入签名都受保护。主表池选入口在 S/continual/runner.py:675–695 传入无轨迹的 pool，S/registry.py:199–213 拒绝 A 类读取候选真值。S/query.py:36–49 在查询时校验权限、记录唯一 ID。没有发现候选真值进入这六个池选器。HGGS 的粗池允许查真值，成本单列。
- [阶段训练](../../utils/sampling/continual/runner.py#L201) 每段创建 Lightning 实例并从上一段完整 checkpoint 恢复。S/continual/runner.py:150–163,620–671,753–807 使用轮末权重采样，最终只用 ep 101–200 的来源域验证最优模型，主结果取成员 0。Top-K、Power 各有第二个成员，合计 94,000 FNO 更新，集成结果另存。测试集不参与选模。运行日志里的 47k 只代表主模型。
- [生成](../../utils/sampling/continual/generation.py#L408) 先写请求再调用求解，成功后入库、保存轮内状态，按成功数补足配额。S/generation/async_queries.py:67–79 区分输入请求与求解器尝试，start/finish 不配对时 solver_attempts_exact 为假。池选用已有成功轨迹，生成另付失败成本。不能称为相同总求解次数或相同计算量。

## 2. 逐项核查

| 方法 | 作者依据 | 项目实际路径与判断 |
|---|---|---|
| Random-Pool | R/al4pde/al4pde/acquisition/uncertainty_based.py:19–22 random、random.py:Random.get_next_params | S/baseline/offline.py:21–22 以 NumPy 在本轮分片均匀无放回抽取。作者另有直接生成参数的 Random，池选只作为同分片随机对照。 |
| Top-K | R/al4pde/al4pde/prob_models/ensemble.py:118–135 unc_independent_rollout、acquisition/uncertainty_based.py:9–10,46–55 | utils/evaluation/checkpoints.py:172–195 与 S/baseline/offline.py:23–36。取双成员对均值的平均损失，降序取前 k。损失适配到本项目 safe relative L2，完整轨迹一次预测。保留。 |
| Power | 同上，power_sampling:13–16 及 config/acquisition/power.yaml | S/baseline/uncertainty.py:18–44，正式入口 S/baseline/offline.py:27–30。β=1，无放回多项式。正分数不足时补零分候选，属于退化保护。保留。 |
| LCMD-LL | R/al4pde/config/experiment/sub_exp/ll.yaml，al4pde/acquisition/distance_pool_based.py:61–68,116–117，R/bmdal_reg/bmdal_reg/bmdal/selection.py:484–533 | utils/evaluation/checkpoints.py:196–210、S/baseline/geometry.py:22–65。每轮同一 512 维投影作用于训练及候选末层特征，按簇内最近中心距离平方和选最大簇，再取最远点。作者有 LL 配置。项目每轮更换投影种子，作者缓存投影，属于适配。 |
| Lev-LL | R/LevDataDiversity/Lev.py:27–70 hunger_select、select_file_gpu.py:15–31,93–100,201–210 | S/baseline/offline.py:55–68、authors.py:48–100。块长 1,024，步长 2，正则 1e-5，维护 Gram 并用 Cholesky 求分数。尾块保留、按比例分配整数名额。原来用固定语料嵌入，当前每轮重新提取并单位化 FNO 投影。保留为轮式杠杆分数迁移，不能称原始一次性实验。 |
| NTK-MinVar-LL | R/transport_ntk/train/ntk.py:155–175 的普通 NTK 对照及 selection.py:92–132,263–271 | S/baseline/ntk_minvar.py:28–95。共享末层迹核 C × (T + 隐特征内积)，包含偏置，float64，正则 1，目标含训练与当前分片，逐点最大化总方差降低。保留。没有拟合条件分布或 transport map，不以完整 tNTK 名义报告。 |
| Random-Generate | R/ogas/melissa/melissa/server/deep_learning/active_sampling/breeder/base.py:130–149 | S/continual/generation.py:329–336、continuous_domain.py:109–160。均匀潜变量经边际逆变换及耦合，作为同生成域随机对照。物理量非独立均匀，新增样本没有 LHS 分层。 |
| Breed-Round | R/ogas/scripts/configs/active_sampling.py:33–46,70–78,144–161，melissa 子模块 active_sampling/breed_utils.py:214–223,262–320 和 breeder/default_breeder.py:119–124,186–233,329–409 | S/baseline/breed.py 的 update_fitness、S/continual/ogas_feedback.py 的 BreedFeedback、S/continual/generation.py 的 refresh 和 _mixed_chunk。扣最小适应度、单位域对角方差 0.1、仅越界坐标乘 0.3、重抽、继承方差。两次失败后换亲代，避免原实现返回重复亲代。反馈仍受分批与亲代窗口影响，见第 3 节。 |
| OGAS-Loss-Round | R/ogas/README.md:148–150，scripts/configs/active_sampling.py:164–216，melissa 子模块 active_sampling/breeder/ogas_breeder.py:307–459,475–681 | S/continual/ogas_feedback.py 的 OnlineOGASFeedback、generation.py 的 ContinuousPolicy.refresh、S/baseline/ogas.py 的 MelissaDenoiser 和 ConditionalOGAS._updates。训练批次反馈、近期缓冲、条件扩散、密度比和混合配额存在。论文及代码版本有实质差别，见第 3 节。 |
| HGGS-Full-Z | R/HGGS/src/yu/tasks/OnlineSamplingTools 下 dataloader.py:114–169、Online_Sampling/Ada_Gradient_init.py:11–42,102–126、Genetic_Sampling.py:12–30,76–94、Sampling_Algorithm/genetic_T3.py:26–52,77–105 | S/baseline/hggs_full.py:15–116、S/continual/hggs_full.py:33–94,121–160。10k 粗池，Z-score 近邻和距离分母，五邻居响应差商求和，保留 2k 后按残差补 5 × 600。辅助模型训练 14,100 步，重启主模型。MGS 每轮 A 1,500、D 1,000，GMM 退化时按排名分层。35k 标签、61,100 总 FNO 更新。原作者原始距离、时程与物理插值有差异。 |

AL4PDE 的 PoolBased.prepare_data/generate（R/al4pde/al4pde/acquisition/pool_based.py:46–96）仅移除选中者。本批每轮 6,000 个落选者不会再出现。所有池选器共享这个限制，因此可用于比较统一分片条件下的策略，不能外推到完整持久池。生成方法与池选方法的对照用于比较相同主模型时程下的最终预测，同时给出各自相对随机基准的变化。

## 3. 影响结论的差异

### 反馈指标与生成策略

**统一训练损失是本项目的适配。** 作者 R/ogas/ogas/core/ogas_torch_server.py:262–269、ogas_server.py:50–55,88–135 将单样本误差 RMS 除以目标 RMS（下限 1e-6）。论文式 (4) 写末步缩放 MSE。目前 [训练回调](../../utils/sampling/continual/ogas_feedback.py#L47) 在主模型训练前向时读取同一损失对象的 `per_sample`，取样本加权和批次聚合之前的值。当前 [rel_l2_safe](../../utils/training/losses.py#L159) 在训练归一化空间按通道稳定化后平均。改动可改变难度排序、亲代概率和提案分布。测试集 NRMSE 不进入训练反馈。

[runner](../../utils/sampling/continual/runner.py#L609) 将同一 `cfg.loss` 传给反馈回调和主模型。每轮记录 `feedback_loss`，Breed 记录 `training_batch_delta_loss`，OGAS 记录 `training_batch_loss`。恢复时检查阶段反馈标识和损失名，[结果验收](../../scripts/launch/round_evidence.py#L142) 再对照协议。新增损失需提供有限非负的逐样本标量，缺失时中止。训练、验证选模和测试指标各有独立职责。

**Breed 版本溯源更正。** [SC24 原文第 8 页脚注 3](https://arxiv.org/pdf/2410.05860#page=8) 给出[作者实验仓库](https://gitlab.inria.fr/melissa/ai4s-sc2024-heatpde)，本地 R/ai4s-sc2024-heatpde 为 32188219。flake.nix:35–36 锁定 Melissa 5c06ee9a，可在 R/ogas/melissa 的 Git 历史中查看。旧版本与当前基线都按 ID 聚合批内正向偏差并平移适应度，配置与变异实现不同。

| 机制 | SC24 官方热方程示例 | 本项目 Breed-Round |
|---|---|---|
| 反馈 | ac_heatpde_dl_server.py:107–121,147–161 逐样本 MSE，旧 breed_utils.py:43–94 用 torch.std | 训练逐轨迹主损失，总体标准差 |
| 引导 | default_config_mpi.json:28–38 示例 0.5 到 0.9，断点 5，每个子代按概率决定 | 0、0.35、0.7 后保持，按成功配额 |
| 窗口 | 示例 200，另有 configs/change_window 等扫参目录 | 30k 预算下取 450 |
| 变异 | 旧 active_sampling/parameters.py:138–145,174–196,219–230,304–338 使用 scale_tril，越界上限 5 | 新版 default_breeder.py 用协方差对角量，越界上限 2 |

正式表保留一行 Breed-Round（Melissa 变异配置，主训练损失反馈），同时引用 SC24 的算法来源与 OGAS 的配置来源。此前对照数值仅覆盖新版 Melissa，不能据此声称复现了 SC24 全部设置。

**Breed 已改用训练反馈。** 旧实现在轮末按入库顺序重评，正偏差计算依赖相邻样本。现在由 [BreedFeedback](../../utils/sampling/continual/ogas_feedback.py#L150) 在真实训练批次采集逐轨迹主损失的正向标准化偏差，再由 [update_fitness](../../utils/sampling/baseline/breed.py) 对稳定行号累计跨轮均值，保留最近访问的不同 ID。阶段增量与策略状态独立保存，恢复已准备的轮次不会重复合并。作者 melissa 子模块 breed_utils.py:23–50,102–106,214–259,262–320 按模拟和时间步聚合。本任务每次前向预测完整轨迹，因此每次曝光只记一个整轨迹分数。

作者 R/ogas/snakemake_setup/config.yaml:53–60 的原配置是 10,000 个仿真、1.5% 缓冲。scripts/configs/melissa.py:37–51 扣除通信开销，再经 scripts/configs/active_sampling.py:19,70–78 折算窗口。本项目 30,000 × 1.5% 取 450 个不同亲代 ID，省略 ZMQ 开销。每 10 ep 生成一次，连续提案保留实际分位坐标，失败返回重复亲代时改为重抽。上述适配需在论文中说明。

**OGAS 已固定公开代码版本。** M 代表 R/ogas/melissa/melissa/server/deep_learning/active_sampling。正式入口为连续模式，旧投影路径保持独立。

| 对象 | 核查结果与执行口径 |
|---|---|
| 去噪网络 | [v2 附录 B](https://arxiv.org/pdf/2606.09949v2#page=17) 描述 FiLM。正式版本使用 M/models/ddpm.py:37–94,119–163 的加法嵌入和可学习空条件。 |
| 扩散输入 | M/data/history_manager.py:183–185、M/models/ddpm.py:220–240。直接在单位区间扩散并约束预测的干净样本，外部保留 LHS-Matched 映射。 |
| 反馈 | 使用作者配置新批权重 0.3、历史权重 0.7，最近 6,000 次曝光进入 FIFO。 |
| 比率校正 | M/breeder/ogas_breeder.py:380–439 每批新抽独立均匀参考，缓冲样本为正类，取负 logit 计算权重。判别器 dropout 为 0，CFG 条件丢弃率为 0.1。 |
| 生成配额 | S/continual/generation.py:253–311,460–515。Breed 前三轮引导 0、875、1,750，OGAS 前四轮 0、583、1,166、1,750，此后保持 1,750。作者事件映射为项目轮界。失败补采后按成功数维持比例。 |

**同步预算适配。** 只运行 OGAS-Loss-Round。每轮第 k 次辅助更新放在第 ceil(2350 k / 100) 个训练批之后，k 从 1 到 100。DDPM 和比率网络每次各一步，使用当时可见的 FIFO。每 10 ep 冻结一次生成策略。作者异步实现的 50 步是两次收集之间的上限。每轮各 100 步是本项目的预算。记录 update_batches，阶段反馈保存行号、主损失和批次边界。阶段已训完但生成策略尚未提交时按顺序重放辅助更新，已提交策略直接恢复，避免重复推进。

相同权重、输入与随机噪声的 CPU 缩小模型对照使用 Melissa be91967 的 DDPM 类，宽度 16、输入 3 维、8 个样本。去噪前向和 100 步反向采样最大绝对差均为 0。对照源码权重公式最大绝对差约 2.38 × 10⁻⁷。该检查不覆盖异步训练吞吐或全规模显存。

### HGGS、存储与恢复

- HGGS 在物理空间插值后，经 S/continual/hggs_full.py:134–140 和 continuous_domain.py:89–121 编解码。用 seed 1024 的 LHS 训练侧顺序前 10k 行、合成随机残差、随机种子 42 生成 2,500 个 D 类探针。2,498 行至少一个坐标变化（rtol 1e-8、atol 1e-9），BUB2_active 双亲不同的 645 行全映射为 0。探针只测试映射，不代表实际 A/D 构成或精度。按现有决策不改，单列该限制。归一化使用共享初始 5k，GF 距离统计使用粗池 10k，主训练从保留的 5k 开始，三者需区分。
- S/generation/storage.py:51–65 和 data/systems/budding/offline_pool.py:164–173 沿用通用写盘器。块级字段可显示 mutant_aware、lhs_mixed 和 complete_candidate_pool。真实生成路径使用 continuous_domain.py:162–209 的 overrides 与候选元数据。分析时依据方法、逐行来源和总 manifest，避免把全部新增样本误读成 Mutation 或 LHS 设计点。建议后续单独标明生成块来源。
- [verify_result](../../scripts/launch/common_rounds_30k.py) 和 [round_evidence.py](../../scripts/launch/round_evidence.py) 对正式 LHS 批次检查版本、配置、唯一有效输入、每轮分片与实际入库配额。生成账本逐块配对 start/finish，与元数据、请求参数、入库行及求解尝试合计核对。历史 Mutation 验收保持兼容。
- S/continual/generation.py:408–419 中 Random-Generate 恢复后按剩余缺口重新计算重试上限，其他三个生成方法继承已提交提案数。中断发生在日志写入和状态提交之间时，先对账再声明真实仿真预算。模拟补采和恢复测试无法排除所有中断窗口。

### 审稿判断

- 六个池选入口共用无标签分片。未发现 LCMD 退化成按 loss 排序，也未发现 Breed 高斯变异被突变规则替代或 OGAS 额外按突变类型筛选。所有生成方法都受公共边际、耦合约束和留出保护影响。LHS-Matched 引用了 Mutation 的边际信息，不宜声称完全不含先验。
- Lev-LL 的特征刷新和 NTK-MinVar-LL 的末层近似限制了原论文结论的适用范围。保留方法限定名，分别报告为轮式迁移及普通 NTK 的 MinVar 对照。
- HGGS-Full-Z 的编解码可能直接改变子代。保留既定实现，单列 35k 标签与辅助开销，避免宣称原始物理空间插值无损或全方法等查询成本。

## 4. 本轮验证范围

- [训练反馈测试](../../tests/test_round_baseline_fidelity.py)覆盖 rel_l2_safe、mse_only、rel_l2、hybrid_mse_rel。核对同次 FNO 前向、逐样本损失和两种反馈变换，覆盖缺失接口、恢复错配和账本错配。CPU 定向回归共 150 项通过。

- 三份真实协议的 artifacts 摘要与 LHS 划分检查通过。30 条 dry-run 输出与已有 plan.json 相同。未调用正式训练或真实 ODE。
- CPU 小样本经 RoundSelector.choose，三个种子各 47 个候选、5 个锚点、选 12。Random 对照相同 NumPy 抽样，Top-K、Power 与作者排序和抽样函数同输入，LCMD 使用作者 bmdal_reg，Lev 使用作者单块循环并把设备和起始随机种子对齐。五条路径所选序列均一致。这里固定分数或特征，不等价于全流程复现。
- 额外运行已有 scratch/check_ntk_reference.py，以 FNO 前向得到共享末层迹核，对照作者 JAX select_batch_minvar。3 seed × 6 个选择全部相同，所选增益最大相对误差低于 1e-8。没有重做全规模 GPU 压测。
- 同一输入和随机状态，Random-Generate 与 Breed 纯随机分支的 128 个提案签名集合一致。OGAS 复用同一接口，实际反馈更新消耗不同随机数。探针见本机 scratch/probes/audit10_1226.py。测试不能替代真实求解通过率和训练精度验收。

- 本次增量复核使用作者快照中的 LastN 和 calculate_delta_loss。模拟末轮 27,500 行、2,350 批、300,800 次曝光，450 个亲代 ID 和顺序完全一致，累计均值最大绝对差为 8.65 × 10⁻⁸ 以内。三个 seed 各按冻结分片取前 2,500 行，加初始集后均得到 30,000 个不同输入签名。该检查使用训练侧输入和模拟反馈。
- [账本测试](../../tests/test_round_evidence.py) 构造 25,000 条生成记录，覆盖 10 轮、200 个块和 14,875 条引导成功记录。另测了求解失败、重试、缺失事件、错误分片、错配引导标志和错误标签数。未进行真实求解与整轮训练。
