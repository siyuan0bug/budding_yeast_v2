# 采样基线设计与复核

[方法清单与论文](BASELINES.md) · [现行运行协议](GUIDE.md) · [LHS51 划分审计](SAMPLING_DOMAIN_AUDIT.md)

这里保留 2026-12-25 至 26 日的设计依据和复核证据。两部分涉及当时的 LHS-Matched-141 批次。“未启动”等表述仅描述当时的核查范围。当前 LHS51 的数据划分和运行参数见上方链接。

- [实验设计](#design)说明预算、比较条件、候选方法取舍和 HGGS 专项。
- [逐方法审计](#audit)记录作者实现差异、训练反馈和验收边界。设计与后续实现有差异时，按审计理解当时的改动。

<a id="design"></a>

## 芽殖酵母 ODE 神经算子采样实验设计建议

2026-12-26 · 本批执行方案 · 对照版本 `7cdcc17`

本文区分下一轮实验设计与已实现改动。已更正连续轮次的生成配额和补采，并注册 NTK-MinVar 和独立的 hggs_full_z 与 hggs_full。已做合成输入及训练侧参数检查，未启动训练。现行启动配置仍见 [GUIDE.md](GUIDE.md)，本轮十项对照与年份见 [BASELINES.md](BASELINES.md)，参数分布与范围见[采样域审计](SAMPLING_DOMAIN_AUDIT.md#domain)。本文不授权启动实验，也不预设 COMPASS 的算法结构。

### 1. 当前决定

**只保留一条持续训练轨迹。** 沿用 `protocol_5k_30k_100plus100`。前 100 ep 每 10 ep 增加 2,500 条，后 100 ep 停止采样。batch 128，每 ep 固定 235 步，主模型总计 47,000 步。沿用 WSD、初始训练统计冻结及优化器状态，关闭 `retrain_final`。不增加第二条重训支路。

**主要问题是给定数据和主模型更新预算后的最终预测性能。** 主表只含同进度渐进方法。本批只使用既有 LHS-Matched-141 参考库，Mutation 随机对照复用已有结果。初始设计与后续提案分开记录。结果包含采样顺序和训练历史影响。辅助模型、候选打分、预热与仿真开销另报。

**已确认 9 项主表和 1 项专项。** 池选 Random、Top-K、Power、LCMD、Lev-LL、NTK-MinVar，生成 Random-Generate、Breed、OGAS。两个随机对照均计入，HGGS 另设专项。NTK-MinVar 新核已通过 CPU 数值核验，末轮 GPU 合成输入资源复测通过。PICore 和 LUNO 见第 7 节。时程保留现行实现，30 项调度计划及生成来源见[运行指南](GUIDE.md)。

仓库路径以下用 `R/` 表示工作区的 `baselines/sampling/`，用 `S/` 表示本项目的 `utils/sampling/`。导师依据见工作区 `meeting/2026.12.22会议纪要.txt` 第一部分第 3 节及 18:15、22:52、27:29 的讨论。

### 2. 最终对照与准入条件

选用有作者实现或明确领域基准实现的方法。经典空间设计使用公开标准实现。表中“作者实现”仅说明来源可查，迁移到本项目后仍须核对算法行为。

| 对照 | 原生信息及采样机制 | 本项目安排 | 核查入口 |
|---|---|---|---|
| Uniform | 合法坐标独立随机提案 | 可选，本批不运行 | R/ogas/melissa/melissa/server/parameters.py:283–306 |
| LHS | 拉丁超立方分层 | 沿用现有 LHS-Matched 池取初始 5k | 同文件 LatinHypercubeSamplerMixIn:388–392 |
| Sobol | 扰乱低差异序列 | 可选，本批不运行 | 同文件 SobolSamplerMixIn:396–401 |
| Random | 分片内随机抽样 | 与其他池选共用分片和入训时刻 | S/baseline/offline.py:21–24 |
| Top-K | 两成员预测分歧，取最高分 | 公共池选 | R/al4pde/al4pde/acquisition/uncertainty_based.py:9–11 |
| Power | 同一分歧，幂次无放回抽样 | 公共池选，β=1 | 同文件 power_sampling:13–17，prob_models/ensemble.py:118–134 |
| LCMD-LL | 最大加权簇内最远点 | 公共池选，单模型末层特征 | R/bmdal_reg/bmdal_reg/bmdal/selection.py:484，R/al4pde/config/experiment/sub_exp/ll.yaml |
| Lev-LL | 分块杠杆选择 | 保留当前逐轮版，固定表示版另见第 3 节 | R/LevDataDiversity/Lev.py:21–66，S/baseline/offline.py:55–77 |
| NTK-MinVar-LL（普通 NTK 对照的 FNO 适配） | 输出参数梯度核，贪心最小化总体后验方差 | 已注册 ntk_minvar_ll，单模型 | R/transport_ntk/train/selection.py:92–132,263–305 |
| Random-Generate | 从与生成器探索分支相同的先验直接抽样 | 逐轮生成 2,500 | S/continual/generation.py:318–321 |
| Breed | 亲代适应度、变异、越界重采样 | 统一轮界生成（Round 版） | R/ogas/melissa/melissa/server/deep_learning/active_sampling/breeder/default_breeder.py:310–410 |
| OGAS-Loss | 在线难度历史、条件扩散和密度比修正 | 统一轮界生成（Round 版），单模型反馈 | 同目录 ogas_breeder.py:307–459,470–681 |
| HGGS-Full-Z（hggs_full_z） | 真响应 GF、残差分层和 MGS | 等训练量专项，另列查询成本 | R/HGGS/src/yu/tasks/BioSysConfig/BioSysConfig.py:88–102，OnlineSamplingTools/dataloader.py:146–172 |

[AL4PDE](https://github.com/dmusekamp/al4pde) 是 Top-K、Power、LCMD 的神经 PDE 实验依据，算法出处须另引。[BMDAL](https://github.com/dholzmueller/bmdal_reg) 提供回归几何实现。[OGAS 作者仓库](https://github.com/melissa-sa/ogas) README:143–154 同列 Uniform、Sobol、Breed、SBAL、Top-K、OGAS-Loss 和 OGAS-Unc。OGAS 两种反馈只计一篇论文。

#### 近期论文的迁移边界

- [OGAS，NeurIPS 2026](https://arxiv.org/abs/2606.09949) 是直接面向在线 PDE 代理训练的竞争方法。保留新反馈到达、生成器更新和随机探索。连续模式按训练批次采集 OGAS 和 Breed 难度，Breed 按 ID 累计适应度。两者沿用同步轮界，标注 OGAS-Loss-Round 和 Breed-Round。详见第 4.2 节。
- [tNTK 论文 §5、附录 D.2](https://arxiv.org/pdf/2610.35652#page=31) 将均值网络的普通 NTK 单列为对照，与传输核共用式 (18)。本项目复用确定性 FNO，未训练 Transport Map，不计作完整 tNTK。作者 train/ntk.py:get_ntk_matrix 对输出求和，train/selection.py:select_batch_minvar 默认正则为 1。项目沿用当前分片和已查询输入作为目标集合。
- **核尺度。** 对 models/baselines/fno.py 的共享点卷积末层，含偏置的雅可比迹核为 $K_{ij}=C(T+\sum_t h_i(t)^\top h_j(t))$。通道数取模型配置，时间长度取隐藏特征。S/baseline/ntk_minvar.py 使用双精度分块乘法和秩一更新。旧版除以 CT 而保持单位正则，可能改变排序。
- **CPU 复核。** tests/test_round_baseline_fidelity.py 对照显式 autograd 雅可比、直接条件化与可区分核尺度的选点例。另用独立展平特征公式构造核交给作者选择器，随机初始化 FNO 192/24/4，39 通道、500 点，seed 42/123/1024，各 5 个已知、11 选 6，18 次顺序一致。最大增益绝对误差 8.89e-8，相对误差 9.50e-9 以内。合成输入 2,750 + 850 选 250 完成，耗时 29.25 秒，峰值 RSS 1.812 GiB。日志 scratch/ntk-trace-{ref,cpu}.log。未训练或访问真实标签。
- [POLAR，NeurIPS 2026](https://arxiv.org/abs/2606.25197) 的 [官方实现](https://github.com/huangdaolang/POLAR) src/polar/tasks/al.py:14–38、trainers/al_policy.py:182–373 使用上下文、候选和目标集，默认回归反馈为标量。暂不以轨迹 loss 替代原任务。另需预训练权重及策略，任何额外酵母标签必须计费。未确认满足原生接口前不计入主表。
- [GGFPS，MLST 2026](https://iopscience.iop.org/article/10.1088/2632-2153/ae68b8) 的 [作者实现](https://github.com/mosstrestman/GGFPS) src/ggfps_paper/ggfps_sampling.py:93–140 要求每个候选的梯度范数。不能免费提供全池真响应梯度。仅作为额外信息专项储备。
- 投稿前复核 2027 论文的录用记录、代码和标签要求。当前未核实符合全部条件的 2027 方法。

#### NTK-MinVar 末层迹核的末轮资源复测

2026-12-25，共享 GPU 3（RTX A6000），随机初始化 FNO 192/24/4，seed 42，合成归一化输入，39 个状态、141 个参数、500 个时间点，batch 128。27,500 条已知输入与 8,500 个候选均执行前向，双精度后验及贪心更新完成。2,500 个选中索引均互异且在分片内。未启动优化器、未读真实标签。

| 阶段 | 本段秒数 | 累计秒数 |
|---|---:|---:|
| 初始化及特征提取 | 16.17 | 16.17 |
| 核矩阵构造、分解及后验计算 | 490.54 | 506.71 |
| MinVar 增益初始化及 2,500 次贪心选择 | 48.01 | 554.72 |

PyTorch 峰值分配 14.788 GiB，峰值预留 17.762 GiB，主进程峰值 RSS 9.760 GiB。生成的索引顺序 SHA-256 为 `1b17506e928d33af72ac989e48215f783ec6808a98bc3e1aecba4916074af0b5`。原始日志在本机 scratch/ntk-trace-full-gpu.log，复测工具见 [profile_ntk_minvar.py](../../scripts/analysis/profile_ntk_minvar.py)。本次耗时包含共享卡竞争，实际训练常驻状态与训练后核条件数仍会影响显存和数值表现。结论只覆盖最后一轮分片选择，不能外推到 persistent 全池或给出十轮训练耗时。

### 3. Lev-LL 保留，另外四项暂不参加主表

| 方法 | 实际依赖和改变 | 去留决定与证据 |
|---|---|---|
| PEAKS | 原版用真实类别、预测误差和对应类别 logit。回归版读取每个被打分候选的真实轨迹，改用 loss × 隐藏原型相似度。被拒绝的样本也已花费标签 | 仅在全监督数据压缩附录考虑。R/PEAKS/Source/acquisition.py:482–497、trainer.py:73–135，S/baseline/peaks.py:23–49 |
| ERACS | 监督梯度估计及 OMP 重选需要访问被比较训练样本的标签。作者实现有动态阈值与连续触发，当前统一轮次分支只调用 OMP | 单列已标注训练集压缩。R/ERACS/eracs/utils/data/dataloader/SL/adaptive/adaptivedataloader.py:163–195，S/continual/selectors.py:85–87。另有 S/dynamic/callback.py:144–215 |
| Lev-LL | **保留**。当前 lev_ll 每轮在新分片用当轮 FNO 提取隐藏特征，块内更新 Gram。表中标为 Lev-LL-Round | 如需固定表示对照，先用共享 5k 训练至第 10 ep，冻结一次特征，在剩余 85k 中一次选定 25k，再随机等分为十批按相同轮界释放。主模型继续训练，首批即在第 10 ep 结束时加入。该备选有全池前瞻权限，须单列。R/LevDataDiversity/Lev.py:21–66，S/baseline/offline.py:55–77、authors.py:48–93 |
| DiSF | 在块内贪心降低标准化特征相关矩阵非对角项的平方和。迁移时必须指定嵌入、坐标和分块顺序，特征去相关与轨迹误差之间缺少直接依据 | 可以无标签运行，但与现有几何对照研究问题相近。若要专门检验去相关，固定输入表示后放附录。R/DiSF/DISF/select_disf.py:34–79 |
| DSIR | 用目标语料与来源语料的特征概率比做重采样。原版使用哈希 n-gram。酵母任务需要另定义特征及独立目标样本 | 禁用 real 或测试输入估计目标分布。使用 Mutation 作为目标又会额外赋予先验。仅适合另设目标域已知实验。R/dsir/data_selection/hashed_ngram_dsir.py:116–120,205–220 |

[ERACS 官方补充包](https://proceedings.neurips.cc/paper_files/paper/2025/file/92a035beb61e68f7a688467e5103a17c-Supplemental-Conference.zip) 已核实含作者代码。Clustering SS、Low-Rank、OED、Physics-PRE 和 PaPQS 暂未核实可取得且对应目标论文的完整官方实现，暂不参加。CP-PRE 相关组件不足以确认 PRE 论文全流程。白盒扩展优先考虑 [PICore](https://github.com/Asatheesh6561/PICore)，保持物理预训练、梯度核心集和冷启动。其 pi_losses.py:370–379 会计算零权重项，移植前须阻断候选真值读取及输出统计拟合。

### 4. 为什么同类统一、跨类分组

[AL4PDE 论文](https://arxiv.org/abs/2408.01536) 第 7 页采用倍增和每轮重训。R/al4pde/scripts/run_active_learning.py:86–97、al4pde/models/wrapper.py:50–60 重新创建模型、优化器和调度器。R/al4pde/al4pde/acquisition/pool_based.py:46–94 保留落选候选。BMDAL 在其回归基准内统一 16 轮，见 R/bmdal_reg/bmdal_reg/run_experiments.py:408–437、train.py:98–106,151。

[OGAS 论文](https://arxiv.org/abs/2606.09949) 第 8 页及附录 B 锁定代理模型更新和仿真供给速度。R/ogas/ogas/sbal/sbal_torch_server.py:80–105 同时检查更新步、已完成仿真数和间隔。作者把 SBAL 适配到在线环境，仍保留独立触发逻辑。

#### 4.1 同一时钟与数据可见性

启动配置见 scripts/launch/common_rounds_30k.py:17–22，执行见 S/continual/runner.py:114–127,383–405,566–681。主表同来源方法从配对的 5k 初始集出发。每轮先训练 2,350 步，再在轮界采样。OGAS 使用本轮累计的训练反馈，依赖轮末模型的策略使用最后权重。第 r 轮训练期间仅有 5,000 + 2,500 × (r−1) 条，新增轨迹在下一轮首步才可见。初始每 ep 平均曝光 235 × 128 / 5,000 = 6.016 次，保留此设置。

| 组别 | 采样安排 | 训练安排 |
|---|---|---|
| 初始设计 | 池选复用现有 LHS-Matched 池的 5k，同一 seed 用相同 ID。原生另有初始化分布的方法保留来源 | 统一数量和成员 0 初始化种子。同分布组配对输入，跨分布单列来源 |
| B 池选 Random、Top-K、Power、LCMD、Lev-LL、NTK-MinVar | 当前 100k 库去掉 5k 验证、5k 测试、5k 初始，剩余 85k 分十个不相交的 8,500 分片，每轮选 2,500 | 同池同分片，Random 无放回。分片属于控制变量适配 |
| C 连续域生成 Random-Generate、OGAS-Round、Breed-Round | 和 B 同时新增、同时入训。各自直接提出参数，无固定候选分片 | 同一主模型训练进度，内部反馈和生成规则各自保留，详见 4.2 |
| HGGS | 真实 GF 和 MGS 单列，见第 4.4 节 | 旧 hggs_gf_mgs 连续模式仍是五轮代理 GF 加五轮 MGS |

第 100 ep 结束时完成第十批入库，首次用满 30k 的更新是第 23,501 步。第 101–200 ep 只训练，所有常规方法计划在相同窗口用公共合成验证集选 best 并报 last。统一 FNO 192/24/4、AdamW、rel_l2_safe。前 10 ep 热身，随后稳定至 100 ep，后 100 ep 余弦退火。每个模型独立计步，双成员只以成员 0 参加主排名。COMPASS 的渐进版也遵守轮界，若使用自有先验另配匹配的随机对照。

#### 4.2 C 类具体执行顺序

2026-12-26 复核使用本地作者仓库 OGAS dfc8f38、transport_ntk fcd580d 和 HGGS abf9387。OGAS README.md:148–150 指定 mixed_nrmse 和 ddpm_conf_ratio_proportional_normalized。作者 scripts/configs/active_sampling.py:33–36,161–170,210–216 与 ogas/core/ogas_server.py:50–55,88–95,118–135 共同决定反馈。两者使用 ogas/core/ogas_torch_server.py:262–269 的逐样本相对量。Breed 另按 melissa/melissa/server/deep_learning/active_sampling/breed_utils.py:214–223,301–320 处理。项目以 S/continual/ogas_feedback.py 的 _BatchFeedback._capture 同步主损失，作者 nRMSE 仅留作对照。测试集冻结通道尺度的 NRMSE 只用于评测。OGAS 采用公开 MLP 实现的加法嵌入和单位区间扩散。Breed 沿用 OGAS 发布的 mixed_nrmse 变异设置，和 SC24 官方实验的差异见[版本审计](#audit)。

1. **OGAS 反馈。** 前 100 ep 的每个训练批次由 [OnlineOGASFeedback](../../utils/sampling/continual/ogas_feedback.py) 读取成员 0 已有前向结果。在冻结训练归一化空间中从同一损失对象读取逐轨迹损失，保留重复曝光。两种生成器均跟随主实验配置，当前为 rel_l2_safe。只在训练批次挂接损失输入，验证和测试均不参与。每轮 2,350 批、300,800 条记录，按批更新均值与总体标准差（初始 0、1，新批权重 0.3），标准化后仅上截至 5。保留最近 20 批的条件范围，以及最近 6,000 条记录的先进先出队列。来源按实际训练行号映射。阶段文件先原子保存再写入成员状态摘要，恢复校验哈希和预算。已冻结的目标轮次不重复应用历史。每 10 ep 内分散更新条件扩散模型和密度比判别器各 100 步，在第 ceil(2350 k / 100) 批后执行第 k 步，不再对累计训练集额外前向。作者依据为 R/ogas/scripts/configs/active_sampling.py:_get_OGASBreeder_config、ogas/core/ogas_torch_server.py:263–302、melissa/melissa/server/deep_learning/active_sampling/data/history_manager.py:68–112,128–182 和 breeder/ogas_breeder.py:225–235。原作者的异步收集与本项目的每批统计、整轨迹反馈和轮内定额更新仍有差异。
2. **Breed 反馈与变异。** 前 100 ep 直接使用训练前向结果。每个训练批次将逐轨迹主损失减去批均值，除以总体标准差，负数截为零，零方差批次全置零。以稳定的训练行号为 ID，重复曝光分别记数，跨轮累计均值。轮界取最近访问的 450 个不同 ID，重复访问刷新顺序，离开窗口仍保留累计统计。作者分时间步记录，本项目一次响应覆盖完整轨迹。窗口按 R/ogas/snakemake_setup/config.yaml:53–60 的 1.5% 乘 30k 计算，同步实现没有 ZMQ 通信占用。生成子代沿用实际提案的潜变量，避免再次编码离散原子。按 [BreedController](../../utils/sampling/baseline/breed.py) 的 parent_probabilities 扣除最小适应度再归一化，全等时均匀。按作者 default_breeder.py:119–124,186–233,329–409 的单位域定义，初始对角方差为 0.1。越界时仅缩小越界坐标的方差至原值的 0.3 倍，重抽完整向量。同一亲代两次都失败时作者返回原亲代，本项目为避免重复改为重抽亲代，有界重试。方差设机器精度平方下限。保留每个亲代的方差并让成功入库的引导子代继承，随机子代使用初始值。亲代抽取、越界次数、重抽次数与 ODE 尝试分开记录。
3. **冻结本轮策略。** 在各自生成域直接提出参数，按共享合法性、去重和求解失败政策分块求解。凑齐 2,500 条有效新轨迹。块内不更新 FNO，不用刚得到的真值指导同轮后续提案，不把生成点投影到池。记录提案、拒绝、回退、失败和成功数量。见 S/continual/generation.py:215–300,390–492,584–616。
4. **统一入训。** 整批完成才恢复主模型。等待时间计入端到端成本，不额外走优化步。下一轮训练才使用新增数据。最后一批入库即停止生成和生成器更新。

**探索分支。** 原作者 melissa/melissa/server/deep_learning/active_sampling/main.py:73–84 默认 RANDOM_UNIFORM。active_sampling_server.py:301–304 解析 non_breed_sampling_strategy，breeder/base.py:28–32,132–148 分派抽样器，server/parameters.py:343–353,388–392 使用 SciPy 的 LatinHypercube（scramble=False），每次调用生成一批分层点后按边界缩放。切换探索抽样器可以复用同一套 OGAS。现有项目的 lhs 表示匹配边际与耦合映射，在线随机分支未实施逐批拉丁分层。此次保留现有生成域。

**历史无求解验证（旧亲代窗口）。** seed 42 训练侧 LHS 参数搭配合成难度，10k 输入下测试一次 70% 引导配额，得到 1,750 个引导与 750 个探索提案，2,500 个有效输入签名互异。共有 55,515 次亲代抽取，53,765 次双尝试失败后重抽。OGAS 两次分别回放 300,800 条模拟反馈并恢复，末尾 6,000 行输入与来源标志均匹配。见 scratch/check_round_inputs.log。未确认真实 ODE 成功率或训练精度。

**更正引导比例。** 采用 [OGAS 作者发布的对照配置](https://github.com/melissa-sa/ogas/blob/dfc8f38153b3d162083e6cc5315290f1307e56de/README.md#L148-L150)，将一次作者 resampling 事件映射到一个项目轮界，初始 5k 不消耗事件。每轮按 2,500 个名额算一次。表中两列均为“引导 / 随机”的计划数。

| 轮次 | 轮末 ep | OGAS-Loss-Round | Breed-Round | 入库后累计 |
|---|---:|---:|---:|---:|
| 1 | 10 | 0 / 2,500 | 0 / 2,500 | 7,500 |
| 2 | 20 | 583 / 1,917 | 875 / 1,625 | 10,000 |
| 3 | 30 | 1,166 / 1,334 | 1,750 / 750 | 12,500 |
| 4–10 每轮 | 40–100 | 1,750 / 750 | 1,750 / 750 | 15,000–30,000 |
| 新增合计 | | 13,999 / 11,001 | 14,875 / 10,125 | 30,000 |

- R/ogas（dfc8f38）下 scripts/configs/active_sampling.py 的 _get_OGASBreeder_config:164–206,246–256 为 ddpm_conf_ratio_proportional_normalized 设 0→0.7、4 点。melissa（be91967）下 melissa/server/deep_learning/active_sampling/breeder/ogas_breeder.py:179–185,470–506,682–710 用 linspace、int 截断，生成不足时随机补齐，提交后推进索引。这里遵循 [OGAS 附录 B.3](https://arxiv.org/pdf/2606.09949) 与可执行配置。
- 同一配置文件 _get_standard_config:28–46,70–78,144–161 给 mixed_nrmse 设 0→0.7、3 点、σ=0.1 和 use_true_mixing=True。同目录 breeder/default_breeder.py:110–125,235–278,329–358,442–461 用 linspace、round 取整及打乱掩码。[Breed 初版论文](https://conferences.computer.org/sc-wpub/pdfs/SC-W2024-6oZmigAQfgJ1GhPL0yE3pS/555400a032/555400a032.pdf) 研究了多组线性后恒定的比例。此处特指 OGAS 论文中的 Breed 对照配置。
- **已更正连续模式。** S/baseline/breed.py 的 BreedConfig 与 guided_fraction 使用两个增量。S/continual/generation.py 的 ContinuousPolicy._mixed_chunk 根据本轮已成功入库的来源和累计目标计算差额。_acquire_continuous 仅追加成功样本，按来源补采，断点保留累计提案和已成功来源。分块日志包含引导与探索各自的成功和失败数。有效样本配额是本项目约定，作者用提案数计算比例。连续域无法获得足够合法引导点时有界报错，避免把随机回退伪装为引导。旧 projected 路径未改。
- **论文和发布代码存在差异。** [OGAS §5.2](https://arxiv.org/pdf/2606.09949) 将两者描述为相同更新周期和混合率。实际发布的两套配置在过渡期不同。本项目按配置执行。作者异步事件与项目轮界仅按序号对应。

#### 4.3 有池与无池的公平性

**同表分组，比较给定有效标签与主模型更新预算下的端到端效果。** [OGAS 附录 B.4–B.5](https://arxiv.org/pdf/2606.09949) 同场比较直接生成和从有限池筛选。只有在任务允许查询新参数时才适用。若任务只允许访问封闭数据集，直接生成应单列。

1. **候选机制随论文。** R/bmdal_reg/bmdal_reg/data.py:272–310 与 train.py:43–49,98–100 使用切分后的数据池，LCMD 未指定 LHS。R/al4pde/al4pde/acquisition/pool_based.py:26–43,71–84 调用任务参数与初值生成器并保留落选项。本项目可复用既有 LHS-Matched 池，十个分片替代持久池需披露。若方法明确要求 LHS 或 Sobol，则按其原设计生成。不得把基线强制限定在 Mutation 域。
2. **直接生成。** OGAS 使用连续参数上的学习提案和均匀探索，Breed 使用亲代扰动和均匀探索。见 OGAS §5.2 及 R/ogas/melissa/melissa/server/parameters.py:283–303。均匀随机坐标经过混合边际逆变换后，物理参数通常不均匀。当前 S/continual/continuous_domain.py:27–75,109–160 的 lhs 选项属于匹配边际的任务适配，mutation 选项受经验范围约束。严格原生 Uniform 需另有经确认的物理范围与合法映射。本轮未改域、初值、ODE 或池。不能把现有生成路径称为原生物理 Uniform。
3. **候选输入和标签。** S/continual/runner.py:644–663 把 input_view 交给选择器。S/benchmark/runner.py:46–49 只组装 ID、参数、初值和可选元数据。S/registry.py 的 Method 与 select 对 Track A 禁止 label_reader，S/baseline/offline.py:37–47 的 LCMD 使用模型特征。S/query.py:36–59 记录揭示标签。每轮可评分 8,500，新增标签 2,500。若任何方法读取落选真值，按实际揭示计费。池的离线建库另报。
4. **保留两个随机对照。** Random-Pool 在相同分片无放回抽取，Random-Generate 从生成方法的探索分布直接抽取。各自比较逐 seed 配对误差差值。两组若使用不同基础分布，跨组差值包含候选来源效应。COMPASS 若只共享相同输入，不能推定享有额外先验。仅在独享突变规则时，固定起点和预算，增加同先验随机以及关闭先验的主动版本，分离先验收益与选择收益。
5. **池规模。** 已核对共享协议三个 seed 的 lhs 和 mutation 共六份 split，均为 90k/5k/5k 且初始集等于 random_order 前 5k。输入缓存只有参数、初值和标识信息。100k 总量和每轮 8,500 的可见量分别报告。3.4 倍候选意味着选取约 29.4%。OGAS 的 SBAL 为 5,000 选 1,000，不能据此断言当前池小。暂不扩库，仅在主张与候选倍率无关时追加敏感性验证。

**计算开销先例。** [OGAS §5.3、§6、附录 D.2–D.3](https://arxiv.org/pdf/2606.09949) 主实验均用两个独立初始化的成员，共享批次，损失型方法用成员平均损失。10k 仿真，限速 1.8 次更新/仿真，每成员 18k 步，两张 A100。OGAS 另用一张 A100 异步训练生成器，报告约 23 秒额外墙钟时间，Breed 约 70 秒，SBAL 约 17.6 分钟。额外 GPU 小时仍须计算。本项目继续按方法使用单成员或双成员并统一报告成员 0，记录所有成员更新、候选评分、生成器更新、CPU/GPU 小时、仿真与等待时间。同步实现不得沿用论文的异步开销数字。

#### 4.4 HGGS 专项设计

根据 meeting/2026.12.22会议纪要.txt:14–15,56–58，优先匹配最终训练量。以下粗池规模和步数是本项目预算适配，保留作者阶段结构。以唯一输入、无额外求解损耗为例。

**原生规模与项目预算。** [论文 §5、附录 A 与表 A2](https://arxiv.org/pdf/2409.12816v2) 的四个系统以 10k 为训练目标，另有 5k 验证样本。Cell Cycle 的测试集为 45k，边界子集不重复计数。作者 HSECC 任务用 6 个输入和 3 个响应训练 MLP，论文报告五次独立实验，发布脚本指定 seed 53。下面按无早停、无重复的计划值计算，Q 不含验证和测试。

| 阶段 | 作者 HSECC | 项目 HGGS-Full-Z（已确认） |
|---|---:|---:|
| 粗池全部查真值 | 10,000 | 10,000 |
| GF 边界 20%，K=5 | 2,000 | 2,000 |
| GF 高残差补选 | 5 × 600 | 5 × 600 |
| 新主模型起步 | 5,000 | 5,000 |
| MGS 轮数 × 单轮增量 | 20 × 250 | 10 × 2,500 |
| 每轮 A / D | 150 / 100 | 1,500 / 1,000 |
| 最终 N / 查询 Q | 10k / 15k | 30k / 35k |

作者源码相对 R/HGGS/src/yu/tasks，见 train_code/HSECC/HGGS.sh:2、BioSysConfig/BioSysConfig.py:35–102、OnlineSamplingTools/train.py:333–372。batch_size=40960 覆盖整个训练集。OnlineSamplingTools/Online_Sampling 下 Ada_Gradient_init.py:75–126 与 Genetic_Sampling.py:38–110 分别执行 GF 和 MGS。两阶段首次训练各上限 2,000 ep，每次扩充后上限 3,000 ep，支持早停。作者 5k 起步源于保留粗池一半。本项目保留作者的 GF 规模和内部比例，将 GF 在最终训练集的占比从 1/2 调整到 1/6，以统一主模型的数据可用进度。

**独立入口已实现。** [hggs_full 采样算法](../../utils/sampling/baseline/hggs_full.py) 和 [分阶段执行](../../utils/sampling/continual/hggs_full.py) 对照 R/HGGS（abf9387）下 src/yu/tasks/BioSysConfig/BioSysConfig.py:85–102 与 OnlineSamplingTools 下列源码。旧方法保留。

1. **粗池与边界。** 共享初始 5k 加同一 LHS 训练侧另外 5k 构成 10k 粗池。冻结 FNO 归一化统计只用共享初始 5k。GF 保留的 5k 为主模型起点，ID 可与共享初始集不同。专项首选 hggs_full_z，仅以训练侧 10k 粗池逐列均值和总体标准差做 Z-score，常数列尺度取 1。原始距离对照 hggs_full 沿用 dataloader.py:104–172 的物理参数。两版都在各自距离空间找五个最近邻，累加响应距离与参数距离之比，保留前 2k。分母与近邻使用相同尺度，MGS 仍在物理坐标生成。以归一化完整轨迹替代作者振荡响应，无随机投影。所有粗池输入均禁止 MGS 重查。
2. **辅助 GF。** Online_Sampling/Ada_Gradient_init.py:11–41,80–127 按当前模型的 ‖2(预测−真值)‖₂ 对剩余粗池排序。先用边界集训练，随后每次增加 600，连续五次。每段 10 ep，6×10×235 共 14,100 次辅助更新，独立计费。沿用 HGGSStages 的单优化器、当前权重反馈和阶段恢复逻辑。
3. **遗传生成。** train.py:347–372 切换到新模型和优化器。Online_Sampling/Genetic_Sampling.py:12–30,75–99 每轮在当前训练集重新计算残差。Sampling_Algorithm/genetic_T3.py:26–54,78–108,121–126 先归一化残差总和，再用三分量 GMM 分层。高组不足两行或中组为空时使用 init_algorithm.py 中的排名回退，高低各 10%。先按高高、再按高中两类亲代的物理参数逐坐标均匀内插。通过现有 LHS 编解码处理离散原子、耦合参数和合法性，记录亲代索引。求解失败在相同类别补采，失败、拒绝与已用粗池真值均有独立账本。
4. **统一时程的适配。** 原生配置 20 轮且支持早停。此处保留整套 GF 与 MGS 机制，按既定 FNO 固定更新协议执行 10 轮，暂不启用作者的分段和跨轮早停。主模型前 100 ep 每 10 ep 采一次，后 100 ep 完整训练，累计 47,000 主更新，加上 GF 为 61,100 次。粗池 10k（已含共享 5k）与生成 25k 共计 35k 个唯一标签。可比较相同主模型训练量下的性能，单列额外 5k 标签和辅助训练成本，排除在严格 30k 查询排名之外。
5. **验证边界。** tests/test_hggs_full.py 用合成数据、替身模型和模拟求解检查 GF 选择、恢复、分层、A/D 亲代及失败补采。用 42、123、1024 三个 seed 的 LHS 训练侧输入、模拟响应和模拟残差检查首轮提案，每组均生成 1,500 + 1,000 个互异参数且与粗池不重叠。三组均触发按排名分层回退，正常 GMM 路径由独立构造的分层单测覆盖。尚未执行真实训练和 ODE 求解。验收入口见 [运行指南第 4 节](GUIDE.md)。

**与旧实验的区别。** 已核查历史 Mutation 的 42、123、1024 三个 seed。旧实验目录以 `mydata/budding_yeast/experiments/budding_sampling/` 为根。

- 更早的 `fno/{lhs,mutation}/hggs_legacy/*/seed_42/_state/hggs_gf.json` 记录 10k 粗池、8 个近邻、1k 边界加 1k 残差，GF 共保留 2k。
- `fno/mutation/hggs/*/seed_*/_state/{hggs_gf,completion}.json` 对应 `hggs_projected`。同样 10k 真值粗池、2k 边界、五次各补 600。GF 每段 20 ep，MGS 每 12 ep 加 500，共十轮，末尾 80 ep，最终 N=10k、Q=15k。旧版用参数和初值联合计算距离，响应作 64 维投影，MGS 提案投影到合法候选。见 [旧 GF](../../utils/sampling/generation/hggs_initial.py#L56) 与 [旧 MGS 投影](../../utils/sampling/generation/policies.py#L116)。
- `protocol_5k_30k_100plus100/fno/mutation/hggs_gf_mgs_continual_rounds/*/seed_*/completion.json` 的数据进度相同。但前五轮从分片用预测响应做代理 GF，后五轮才用 MGS，Q=30k。见 [RoundGF](../../utils/sampling/continual/hggs.py#L79)。另一个入口 `hggs_mgs` 跳过 GF。
- 本轮 `hggs_full_z` 在 LHS 粗池先执行真值 GF，重置后主模型十轮全部执行连续 MGS。距离对照 `hggs_full` 同步使用相同预算。两者与历史结果分开运行，不能复用旧断点。

### 5. 预算、参数域与防泄漏

- **两本核心账。** 记录所有曾用于筛选或训练的唯一真实轨迹 Q，以及最终唯一训练输入 N。再记录抽样槽位、失败及重试、实际求解尝试、候选评分量、各模型更新、CPU/GPU 小时和墙钟。预生成池按逻辑揭示标签计 Q，建池成本另列。公共验证和测试为冻结的独立开销。Q≤30k 不等于实际求解尝试≤30k。
- **失败与重试。** 主表目标 N=Q=30k。固定成功标签预算下允许按同来源补采。data/systems/budding/simulation.py:110–130 已有两档容差求解，仍失败则替换输入。S/generation/async_queries.py 的 query_costs 按实际求解次数计费。若另行要求固定求解调用次数，达到上限即停止并接受 N 不足，两种口径不能混用。
- **初始化消融。** 现有 lhs_matched_100000_seed42/lhs_specification.json:8 的 affected_weight_law 来自随机突变拒绝前的边际。data/systems/budding/lhs.py:80–90 通过分层、耦合坐标与逆 CDF 构造。保留现有库，scripts/launch/common_rounds_30k.py:33–47 取随机顺序前 5k，表述为 LHS 池子集。独立 5k 拉丁分层需重新设计。Uniform、Sobol 只作可选初始化消融，固定后续 25k 和模型初始权重。5k 不是 2 的幂，披露 Sobol 截断。
- **LHS vs Mutation。** 本批用 Random-LHS 与已有 Random-Mutation 在相同 real_mutants 与同 seed 的两组合成测试集上分别比较完整采样流程。两者后续 25k、90 列背景变动和归一化统计均可能不同，无法仅归因于初始化或联合突变规则。无需新建 51 列库。
- **评测范围。** continual 和正式调度默认 test_scope=both。real_mutants 固定 126 株，mutation_test 与 lhs_test 各按实验 seed 取 5,000 条。两域留出签名都禁入生成。连续生成和混合数据以声明的 pool 为参考域，不能假定生成分布与之相同。跨域方法只在相同测试集上直接比较，将 real_mutants 与 mutation_test 用作主要任务评测，lhs_test 作为辅助评测。每域使用各自测试真值的通道尺度，分别汇总，不设总分。历史 Mutation Random seed 42 的同域 NRMSE 为 0.3641，跨域 LHS 为 6.903×10⁷。初始统计有 90 个近常数坐标，跨域标准化可能放大偏移。该案例仅作外推诊断。
- **NTK-MinVar 失败处理。** 分解或增益检查抛错会中断当前方法与 seed 的运行。资源恢复后以相同源码、配置和目录重启，可复用已落盘的阶段状态，未完成的贪心选择从头执行。无自动随机回退。修改正则等配置应另开运行。
- **只读监控。** 保留 S/generation/cohorts.py:63–73、utils/training/monitoring.py:79–108 的逐 epoch 测试日志，仅作观察。测试指标不得用于选样、调参、早停或挑选模型。以合成验证损失选择 checkpoint。real_mutants、lhs_test、mutation_test 各自冻结通道尺度。预先指定 real_mutants 全通道 NRMSE 为主要终点，另报 NMSE、NMAE、NMaxE、p90、最差 10% 平均 NRMSE、valid_channel_r2、bVRMSE 和 Corr。每个域单列。
- **随机性。** 起步用 42、123、1024 三个配对种子。固定验证测试划分，独立派生候选、选择、临时模型和最终模型随机流。报告逐 seed 结果、均值、标准差及配对差。候选库若固定为 seed 42，结论仅覆盖该库条件下的波动。三次运行不支持强显著性结论。

### 6. 后续执行顺序

1. 以现有 30 项计划开展基线验收，按方法记录初始集来源和后续提案。生成组的 25k 不进行 LHS 分层。
2. 保持现行十轮、固定步数和单轨迹设置。检查每轮累计量、首次可见步、反馈来源、求解成本和终点选模。scripts/launch/common_rounds_30k.py 的 verify_result 已为 hggs_full_z 和 hggs_full 单列核验。PICore 仍需独立验收。
3. 暂不增加重训分支或第二套在线实验。确需频率消融时固定前 23,500 步和新增 25k，总轮数改为 5/10/20，再单列重评分成本。

### 7. PICore 与 LUNO 专项复核（2026-12-25）

**名单调整建议**　保留上文 9 项主表计划。PICore-CRAIG 和 LUNO-LA + Power 列为候补，本批不调度。二者均发表于 2025 年。前者有原生选样流程，后者的采集函数由本项目指定。若正文空间有限，优先展示 PICore，LUNO 放附录。以下为静态审计与待验证设计。

#### 7.1 PICore-CRAIG 一次性物理梯度核心集

[论文 Algorithm 1](https://arxiv.org/abs/2507.17151) 与 [作者实现](https://github.com/Asatheesh6561/PICore)（R/PICore，42950c9，作者标注 TMLR 2025）均以完整输入为选择单位。与迭代 PRE 的区别包括预热、信号、覆盖目标和采样时机，不能直接把两者差值归因为梯度的贡献。

| 阶段 | 作者实现 | 酵母任务约定 |
|---|---|---|
| 物理预热 | configs/config.yaml:10–20、utils.py:211–244。默认 CRAIG，25 个预热 epoch，方程、初值、监督权重分别为 0.01、0.99、0 | 使用公开说明来源的候选全集，不先送 5k 标签。输入统计只依赖可见输入。预热输出尺度须预先由物理单位确定，不能由候选真轨迹拟合 |
| 梯度和覆盖 | utils.py:94–159 逐样本加载，coreset.py:32–49,128–163 反传、裁剪、取倒数第二个参数张量的梯度，按负欧氏距离构建相似度 | 明确对齐 FNO 输出头权重，不能仅按参数序号猜测。保留每条完整轨迹一个梯度向量。以训练侧先验定义物理量纲，在物理空间计算连续段导数及初值误差 |
| 选择 | utils.py:271–313 的 stocastic_greedy_selection 与 get_gamma。每次从未选集合抽取候选，贪心提升覆盖，按最近代表点计数赋权 | 一次性从 100k 输入选 30k，选择比例 30% 属预算适配。选定后才允许查询。保存代表点、权重和随机序列，检查权重之和及零权重 |
| 监督训练 | main.py:65–73 重新建模，train.py:58–90 按批内权重和归一 | 新初始化、统一 47k 更新，保留 CRAIG 权重。另报同一子集去权重消融，明确主表比较的是数据及其原生权重 |

**准入检查**

1. 论文允许无标签选择，但 utils.py:225–235 和 coreset.py:35–43 实际读取 y，pi_losses.py:370–379 会先求值再乘零权重。移植时让预热及打分接口只接收输入，跳过监督项及依赖输出统计的预处理。禁用未知来源预热缓存。以移除候选 y 后仍能完成选择、首次揭示标签前访问账本为零作为验收条件。
2. 可参考 S/baseline/physics_pre.py:10–79 的预测事件邻域屏蔽。另写可反传的等价物理损失前必须核查梯度链，不能直接使用已经转 NumPy 或脱离计算图的分数。检查跨跳变差分、有效模板数、屏蔽比例、首时刻初值一致性和非有限梯度。屏蔽连续段之外的误差不能证明重置规律正确。
3. 100k × 100k 相似度仅一个 float32 矩阵就约 40 GB。默认每次候选子集为总体 10%，30k 次选择还涉及约 3×10¹³ 个相似度条目访问。先以小池验证等价分块、首步并列及权重，再决定能否放大。作者最大相似度初值为负无穷，首步增益会并列为正无穷，需记录复现处理。若改变随机候选数或分片，明确标记近似并提供同池随机对照。
4. 验证残差值与梯度贡献时，加一行共享同一物理预热模型、无标签池和事件掩码的单次残差 Power。将其标为项目消融。若要隔离梯度表示，再固定 CRAIG 与赋权，改变表示。现有 physics_pre_power 使用监督模型和通道 RMS 校准，不能充当严格单因素对照。

#### 7.2 LUNO-LA + Power 单模型不确定性消融

[Magnani 等，ICML 2025 正式论文](https://proceedings.mlr.press/v267/magnani25a.html) 讨论主动学习作为下游用途。第 1 页及作者公开实验没有规定从函数协方差到整条轨迹选择的统一采集规则。论文方法是线性化不确定性量化。本文建议的 Power 组合须明确归为项目设计。

- [核心库](https://github.com/MethodsOfMachineLearning/luno) R/luno（cf729c8）src/luno/_fno_last_layer.py:18–84、jacobians/fno/_last_fno_block_weight_jacobian.py:18–40,163–206。线性化最后一个 Fourier block 的谱权重、局部权重及适用的偏置，传播经过输出投影。仅对最终 1×1 输出卷积做贝叶斯回归不能直接称为该实现。
- [作者实验仓库](https://github.com/2bys/luno-experiments) R/luno-experiments（a38941a）固定 deps/luno 为 9315c5c。复核以固定版本为准。README.md:26–41 展示小数据和分布外实验。luno_experiments/uncertainty/methods/_laplace.py:35–57 的 LUNO_LA 要求低秩曲率项和校准，_luno.py:27–73 构造后验并输出边际标准差。LUNO 也支持各向同性先验分支，不能将整个方法等同于 Laplace。
- 项目 models/baselines/fno.py:29–56 使用 PyTorch、时序 padding 和裁剪。作者库使用 JAX。移植前须对齐实数 FFT、复权重、最后块激活和投影、裁剪及多通道输出顺序。先在小网格对照显式雅可比和传播方差。未经数值核验不声称直接兼容。

**拟议采集规则**　每轮仅用已揭示训练数据拟合一个 FNO 及参数后验，校准数据从同一已揭示集合内预留并计费。对每个候选，取当前训练归一化空间中全部 39×T 个输出位置的边际方差均值作为分数。即对 JΣJᵀ 取迹并除以 39T，J 为最后 Fourier block 的参数雅可比，Σ 为参数后验协方差。只计算所需对角线，去掉与输入无关的观测噪声。不得使用测试域冻结标准差、候选真值或解析 RHS。按 β=1 无放回 Power 抽样，共用 5k 起步、十轮各加 2.5k 的持续训练时程。该方法只需要一个 FNO，仍要求访问模型权重与导数。

**公平对照**　保留原有双成员 criterion 分歧 Power 作为基准。另用相同空间、相同通道和时间聚合的双成员预测方差 Power 对照 LUNO-LA + Power，隔离不确定性来源。报告每轮拟合、低秩曲率估计、校准、全池评分耗时和峰值显存。单成员减少了第二个 FNO 的训练，不能据此宣称总成本减半。核查与 tNTK 的差异时记录 LUNO 的单点边际方差和 MinVar 的全池方差缩减这两个不同目标。

---

<a id="audit"></a>

## 10 个采样基线复核与运行决策

2026-12-26。范围为当前 LHS-Matched-141 批次的 10 个入口、3 个 seed 和生成/池选公共路径。本文复核选样机制，未启动主模型训练、GPU 满载测试或真实 ODE。文中“保留”指适合比较标注清楚的迁移版本。没有验证最终性能。

**建议**　保留 10 项。Breed 已切换为实际训练批次反馈，正式队列已增加跨文件验收。OGAS 已按公开 MLP 版本适配。HGGS-Full-Z 继续单列。主模型当前用 rel_l2_safe。Breed 和 OGAS 同步使用它的逐轨迹值，作者的 nRMSE 仅用于对照。没有证据表明换反馈会提升所有测试集成绩。

### 1. 证据及公共实验路径

下文 S 代表仓库内 `utils/sampling/`，R 代表项目父目录下 `baselines/sampling/`。作者快照为 al4pde c183431、bmdal_reg 08c28e1、LevDataDiversity 1aca946、transport_ntk fcd580d、ogas dfc8f38（melissa 子模块 be91967d）、HGGS abf9387。OGAS 本地 PDF 为 v1，另核对 [v2 正文式 (4) 和附录 B](https://arxiv.org/pdf/2606.09949v2)。其他方法以表中标出的公开执行路径为依据。运行库继续独立实现。

- [队列](../../scripts/launch/run_common_rounds_gpu03.py#L39)指定方法和 LHS，实际时程由 [SCHEDULE](../../scripts/launch/common_rounds_30k.py#L19) 传入 [continual CLI](../../utils/sampling/continual/cli.py#L26)。直接省略 schedule 的 CLI 默认采用 60% 采集期、persistent 和 projected，不能代替本批。
- [runner.py](../../utils/sampling/continual/runner.py#L492) 的 run_continual 从 90k 训练候选中取初始 5k，剩余按冻结顺序分成 10 × 8,500。每轮末加 2,500。训练前向用 235 × 128 个槽位/ep，主模型共 47,000 步。GrowingDataset.__getitems__ 按行号取模后按槽位抽取，余数由队首承担。每个样本的曝光次数可能相差一次，追加顺序会影响曝光。见 S/generation/hggs_stages.py:48–60。
- [验证及留出](../../utils/sampling/generation/cohorts.py#L35) 读取验证与测试响应，用于评估及用户保留的监控。两域留出输入签名都受保护。主表池选入口在 S/continual/runner.py:675–695 传入无轨迹的 pool，S/registry.py:199–213 拒绝 A 类读取候选真值。S/query.py:36–49 在查询时校验权限、记录唯一 ID。没有发现候选真值进入这六个池选器。HGGS 的粗池允许查真值，成本单列。
- [阶段训练](../../utils/sampling/continual/runner.py#L201) 每段创建 Lightning 实例并从上一段完整 checkpoint 恢复。S/continual/runner.py:150–163,620–671,753–807 使用轮末权重采样，最终只用 ep 101–200 的来源域验证最优模型，主结果取成员 0。Top-K、Power 各有第二个成员，合计 94,000 FNO 更新，集成结果另存。测试集不参与选模。运行日志里的 47k 只代表主模型。
- [生成](../../utils/sampling/continual/generation.py#L408) 先写请求再调用求解，成功后入库、保存轮内状态，按成功数补足配额。S/generation/async_queries.py:67–79 区分输入请求与求解器尝试，start/finish 不配对时 solver_attempts_exact 为假。池选用已有成功轨迹，生成另付失败成本。不能称为相同总求解次数或相同计算量。

### 2. 逐项核查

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

### 3. 影响结论的差异

#### 反馈指标与生成策略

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

#### HGGS、存储与恢复

- HGGS 在物理空间插值后，经 S/continual/hggs_full.py:134–140 和 continuous_domain.py:89–121 编解码。用 seed 1024 的 LHS 训练侧顺序前 10k 行、合成随机残差、随机种子 42 生成 2,500 个 D 类探针。2,498 行至少一个坐标变化（rtol 1e-8、atol 1e-9），BUB2_active 双亲不同的 645 行全映射为 0。探针只测试映射，不代表实际 A/D 构成或精度。按现有决策不改，单列该限制。归一化使用共享初始 5k，GF 距离统计使用粗池 10k，主训练从保留的 5k 开始，三者需区分。
- S/generation/storage.py:51–65 和 data/systems/budding/offline_pool.py:164–173 沿用通用写盘器。块级字段可显示 mutant_aware、lhs_mixed 和 complete_candidate_pool。真实生成路径使用 continuous_domain.py:162–209 的 overrides 与候选元数据。分析时依据方法、逐行来源和总 manifest，避免把全部新增样本误读成 Mutation 或 LHS 设计点。建议后续单独标明生成块来源。
- [verify_result](../../scripts/launch/common_rounds_30k.py) 和 [round_evidence.py](../../scripts/launch/round_evidence.py) 对正式 LHS 批次检查版本、配置、唯一有效输入、每轮分片与实际入库配额。生成账本逐块配对 start/finish，与元数据、请求参数、入库行及求解尝试合计核对。历史 Mutation 验收保持兼容。
- S/continual/generation.py:408–419 中 Random-Generate 恢复后按剩余缺口重新计算重试上限，其他三个生成方法继承已提交提案数。中断发生在日志写入和状态提交之间时，先对账再声明真实仿真预算。模拟补采和恢复测试无法排除所有中断窗口。

#### 审稿判断

- 六个池选入口共用无标签分片。未发现 LCMD 退化成按 loss 排序，也未发现 Breed 高斯变异被突变规则替代或 OGAS 额外按突变类型筛选。所有生成方法都受公共边际、耦合约束和留出保护影响。LHS-Matched 引用了 Mutation 的边际信息，不宜声称完全不含先验。
- Lev-LL 的特征刷新和 NTK-MinVar-LL 的末层近似限制了原论文结论的适用范围。保留方法限定名，分别报告为轮式迁移及普通 NTK 的 MinVar 对照。
- HGGS-Full-Z 的编解码可能直接改变子代。保留既定实现，单列 35k 标签与辅助开销，避免宣称原始物理空间插值无损或全方法等查询成本。

### 4. 本轮验证范围

- [训练反馈测试](../../tests/test_round_baseline_fidelity.py)覆盖 rel_l2_safe、mse_only、rel_l2、hybrid_mse_rel。核对同次 FNO 前向、逐样本损失和两种反馈变换，覆盖缺失接口、恢复错配和账本错配。CPU 定向回归共 150 项通过。

- 三份真实协议的 artifacts 摘要与 LHS 划分检查通过。30 条 dry-run 输出与已有 plan.json 相同。未调用正式训练或真实 ODE。
- CPU 小样本经 RoundSelector.choose，三个种子各 47 个候选、5 个锚点、选 12。Random 对照相同 NumPy 抽样，Top-K、Power 与作者排序和抽样函数同输入，LCMD 使用作者 bmdal_reg，Lev 使用作者单块循环并把设备和起始随机种子对齐。五条路径所选序列均一致。这里固定分数或特征，不等价于全流程复现。
- 额外运行已有 scratch/check_ntk_reference.py，以 FNO 前向得到共享末层迹核，对照作者 JAX select_batch_minvar。3 seed × 6 个选择全部相同，所选增益最大相对误差低于 1e-8。没有重做全规模 GPU 压测。
- 同一输入和随机状态，Random-Generate 与 Breed 纯随机分支的 128 个提案签名集合一致。OGAS 复用同一接口，实际反馈更新消耗不同随机数。探针见本机 scratch/probes/audit10_1226.py。测试不能替代真实求解通过率和训练精度验收。

- 本次增量复核使用作者快照中的 LastN 和 calculate_delta_loss。模拟末轮 27,500 行、2,350 批、300,800 次曝光，450 个亲代 ID 和顺序完全一致，累计均值最大绝对差为 8.65 × 10⁻⁸ 以内。三个 seed 各按冻结分片取前 2,500 行，加初始集后均得到 30,000 个不同输入签名。该检查使用训练侧输入和模拟反馈。
- [账本测试](../../tests/test_round_evidence.py) 构造 25,000 条生成记录，覆盖 10 轮、200 个块和 14,875 条引导成功记录。另测了求解失败、重试、缺失事件、错误分片、错配引导标志和错误标签数。未进行真实求解与整轮训练。
