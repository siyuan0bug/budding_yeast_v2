# 采样基线清单与发表依据

## 本轮采用的 10 个对照

[逐方法源码与数值复核](BASELINE_AUDIT_2026-12-26.md)记录了 Breed 训练批次反馈、OGAS 论文与仓库差异、HGGS 编码及[正式验收](../../scripts/launch/round_evidence.py)。

2026-12-25 确认 **6 个池选 + 3 个连续生成 + 1 个 HGGS 专项**。COMPASS 另列。两个随机对照分别控制候选池和在线生成的影响。详见[训练与预算协议](BASELINE_DESIGN_2026-12-25.md)、[采样域审计](SAMPLING_DOMAIN_AUDIT_2026-12-25.md)和[运行指南](GUIDE.md)。

| 分组 | 论文表名 | CLI 方法 | 来源与发表时间 | 本项目的比较对象 |
|---|---|---|---|---|
| B1 | Random-Pool | `random` | 经典随机对照 | 同分片无放回抽样 |
| B2 | Top-K | `topk` | 经典分歧排序，领域实现见 [AL4PDE，ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/60960ad78868fce5c165295fbd895060-Paper-Conference.pdf) | 两成员 FNO 分歧最高的样本 |
| B3 | Power | `power` | Kirsch 等，[TMLR 2023](https://openreview.net/pdf/abd7cf88617c72ff4ec92264fb8a7919ef9ffee3.pdf) | 同一分歧，按幂次无放回抽样，β=1 |
| B4 | LCMD-LL | `lcmd_ll` | Holzmüller 等，[JMLR 2023](https://www.jmlr.org/papers/volume24/22-0937/22-0937.pdf) | FNO 末层投影特征，最大簇内最远点 |
| B5 | Lev-LL-Round | `lev_ll` | Ma 等，[NeurIPS 2026](https://neurips.cc/virtual/2026/poster/150922) · [论文](https://arxiv.org/abs/2609.32484) | 将固定文本嵌入换为每轮更新的 FNO 末层特征，保留分块杠杆选择 |
| B6 | NTK-MinVar-LL | `ntk_minvar_ll` | Ryu 等，[NeurIPS 2026](https://neurips.cc/virtual/2026/poster/151935) · [论文](https://arxiv.org/abs/2610.35652) | 普通 NTK 对照的末层迹核适配，未训练传输模型 |
| C1 | Random-Generate | `random_generate` | 经典随机对照 | 按生成器探索分支的参考分布直接提案 |
| C2 | Breed-Round | `breed` | Dymchenko 等，[SC Workshops 2024](https://sc24.supercomputing.org/proceedings/workshops/workshop_pages/ws_ai4s107.html) | [SC24 作者仓库](https://gitlab.inria.fr/melissa/ai4s-sc2024-heatpde) 提供原版实验，本批沿用 OGAS 的 Melissa 变异配置，难度取主训练损失 |
| C3 | OGAS-Loss-Round | `ogas_round` | Cesar 等，[NeurIPS 2026](https://neurips.cc/virtual/2026/poster/151676) · [作者代码](https://github.com/melissa-sa/ogas) | 逐批收集难度，轮内分散训练生成器，轮界生成 |
| D1 | HGGS-Full-Z | `hggs_full_z` | Rao 等，[AAAI 2025](https://ojs.aaai.org/index.php/AAAI/article/view/34920) | 训练侧粗池 Z-score 距离、真值 GF 和连续 MGS |

**年份口径。** [NeurIPS 2026 官方目录](https://neurips.cc/Downloads/2026) 收录 Lev、OGAS、tNTK 三篇来源论文。Lev 和 OGAS 迁移论文的核心方法，NTK-MinVar-LL 只迁移第三篇中的对照。不能声称完整复现了三个新算法。Top-K 的 2025 年指 PDE 领域应用。投稿前再核实 2027 年录用、作者代码和标签需求，保留当前清单直至有明确替换决定。

**预算与适配。** 主模型从 5k 起步，前 100 ep 每 10 ep 增加 2,500 条，后 100 ep 训练完整 30k，主模型共 47,000 步。B、C 组各用 30k 唯一成功标签。D1 的 10k 粗池含共享 5k，GF 保留 5k，再生成 25k，合计 35k 个唯一标签。另计 GF 的 14,100 步。Top-K 和 Power 的第二成员、生成器、候选评分、建池及求解失败成本另报。严禁使用测试标签选样、选模或拟合训练统计。

**当前状态。** 十个入口已通过 dry-run，正式端到端验收仍待完成。[池选实现](../../utils/sampling/baseline/offline.py#L21)、[核选择](../../utils/sampling/baseline/ntk_minvar.py)、[生成分派](../../utils/sampling/continual/generation.py#L520)、[专项验收](../../scripts/launch/common_rounds_30k.py#L124)。原始距离 `hggs_full` 仅为可选消融。PICore、LUNO 仍是候补。[批量入口](../../scripts/launch/run_common_rounds_gpu03.py) 已切换到十项 × 三种子，历史 Mutation 队列独立保留。

---

**来源说明。** 本批 lhs 是参考库标识。六个池选方法从 LHS-Matched 分片选样。Random-Generate、Breed、OGAS 共用池中初始 5k，后续自行生成。HGGS 从 10k 粗池筛选 5k 后按 MGS 生成。四者继续使用相同的边际映射或约束，后续 25k 均无拉丁分层。见[运行指南](GUIDE.md)。

## 历史清单与附录

以下保留上一批 Mutation 12 项基线和 COMPASS-Clean 的方法出处，便于解读历史产物。与本轮重合的入口以文首表格和现行源码为准。历史方法不自动纳入本轮排名。

## 1. Track 1：候选池主动学习基线（8 项，每轮 8,500 不相交分片）

在 `candidate_window='disjoint_shard'` 协议下，每轮仅扫描当前 8,500 条无标签候选分片并选出 2,500 条；累计揭示的唯一训练标签不超过 30,000，离线建库成本另报。

| 方法 ID | 论文与作者 | 年份 / 会议 | 核心机制 | 项目源码与适配边界 |
| :--- | :--- | :--- | :--- | :--- |
| `random` | Uniform Random Sampling | Baseline | 在每轮分片内均匀随机抽取 | `baseline/random.py`；同协议零信息基线 |
| `power` | Kirsch et al., *Stochastic Batch Acquisition: A Simple Baseline for Deep Active Learning* | **TMLR 2023** | 集成认知分歧加幂次/Gumbel 随机批采（AL4PDE 评测框架 ICLR 2025 亦采用） | `baseline/uncertainty.py`；2 成员 FNO 集成预测方差，主评测仅评成员 0 |
| `lcmd_ll` | Holzmüller et al., *A Framework and Benchmark for Deep Batch Active Learning for Regression*（BMDAL） | **JMLR 2023** | 末层特征空间中最大簇最小距离（LCMD）贪心覆盖 | `baseline/diversity.py`；使用主 FNO 末层隐藏特征 512 维随机高斯投影 |
| `vessal_penultimate` | Saran et al., *Streaming Active Learning with Deep Neural Networks*（VeSSAL） | **ICML 2023** | 末层特征在线行列式点过程/体积采样流式多样性选样 | `continual/selectors.py`；使用主 FNO 倒数第二层隐藏特征投影 |
| `clustering_sensitivity` | Axiotis et al., *Data-Efficient Learning via Clustering-Based Sensitivity Sampling: Foundation Models and Beyond* | **ICML 2024** | 特征聚类代表点损失 + 簇内距离构造敏感度并按逆概率权重有放回抽样 | `baseline/clustering_sensitivity.py`；每轮 500 代表点（20%）直接编入训练集 + 2,000 有放回抽样，零浪费 ODE |
| `low_rank` | Cohen-Addad et al., *Active Learning with Low-Rank Structure for Data Selection* | **ICML 2026** | 主 FNO 隐藏特征杠杆选地标，RBF 核岭回归估计轨迹损失并按低秩敏感度带权抽样 | `baseline/low_rank.py`；每轮 500 地标（20%）编入训练集 + 2,000 带权抽样；任务适配版，非原抽象基方向查询 |
| `lev_ll` | Ma et al., *Towards Scalable Data Diversification for Language Model Pretraining via Leverage Score Sampling*（Lev） | **NeurIPS 2026** | 累计正则化 Gram 矩阵求逆的杠杆分数 $q(x)=\phi(x)^\top (G+\lambda I)^{-1}\phi(x)$ 分块增量选样 | `baseline/diversity.py` + `continual/selectors.py`；将原文文本嵌入迁移为主 FNO 末层隐藏特征（输入特征版为 `lev_input`） |
| `physics_pre_power` | Polanska et al., *Data-Efficient Neural Operator Training via Physics-Based Active Learning*（Physics-PRE） | **ICLR 2026 Workshop** | 预测轨迹的解析 ODE 物理残差归一化评分 + Power 概率批采 | `baseline/physics_pre.py`；**白盒方法**（需读取解析 ODE 右端项）；在事件跳变邻域屏蔽差分，非完整事件重置残差 |

---

本轮新增池选方法 `ntk_minvar_ll` 采用 tNTK 论文的普通 NTK 对照，按 FNO 末层输出求和。已完成 CPU 小池核验，迹核已通过末轮规模合成输入 GPU 复测。历史冻结清单不变。详见 [设计说明](BASELINE_DESIGN_2026-12-25.md)。

## 2. Track 2：无候选池主动查询合成基线（4 项 + 本方法）

不访问固定离线候选池，每轮在连续/混合合法参数域中在线合成 2,500 个新参数并现场调用 ODE 求解器获取真值轨迹。主表预算为 30,000 个唯一成功标签，失败和数值重试计入实际求解次数，允许同来源补采。

| 方法 ID | 论文与作者 | 年份 / 会议 | 核心机制 | 项目源码与适配边界 |
| :--- | :--- | :--- | :--- | :--- |
| `breed` | Dymchenko et al., *MelissaDL × Breed*（OGAS App. B.5 高误差变异基线） | **SC-W 2024** | 按相对难度抽取亲代并做高斯变异 | `baseline/breed.py` + `continual/generation.py`；连续模式按发布配置 mixed_nrmse 使用 0%、35%、70% 后恒定，按轮 round 取整。训练批内计算逐轨迹主损失的正向标准化偏差，按训练行跨轮求均值，取最近访问的 450 个不同 ID，适应度减最小值，越界按坐标缩小方差后重采 |
| `hggs_gf_mgs` | Rao et al., *Hierarchical Gradient-Based Genetic Sampling for Accurate Prediction of Biological Oscillations*（HGGS） | **AAAI 2025**（2024 预印本） | 前 5 轮代理梯度边界过滤（GF）+ 后 5 轮无池遗传多网格进化（MGS） | `baseline/hggs.py` + `continual/hggs.py`；项目代理 GF 适配，区别于作者真值 GF，将标量振荡频率扩展为 39 维完整轨迹 |
| `oed_temporal` | Xu et al., *Data Generation with Optimal Experimental Design for Operator Learning*（OED） | **CMAME 2026** | 线性高斯后验更新与递减探索 UCB，每轮 8,500 零成本搜索后取 Top-2,500 解 ODE | `baseline/oed.py` + `continual/generation.py`；使用统一初始集与多通道时序信息量特征字典适配 |
| `ogas_round` | Cesar et al., *Learning Where to Simulate: Generative Active Sampling for Online PDE Surrogate Training*（OGAS） | **NeurIPS 2026** | 条件扩散模型（DDPM，width=1024）+ 难度判别器密度比修正 + 历史缓冲生成新仿真参数 | `baseline/ogas.py` + `continual/generation.py`；同步至 10 轮共同轮界，连续模式仅使用训练批次逐样本主损失历史，见 continual/ogas_feedback.py，连续模式引导比例按 0 到 70% 四点线性递增后恒定，按轮向下取整 |
| **`ours_compass`**（**COMPASS-Clean 8.5k**） | 本项目方法（2026） | **Ours** | 零先验因果组合流形发现 + 全量 0-ODE 二元/度限 $C_3$ 三角上位性挖掘 + 50/50 无权/风险双空间分层设施选址 | `utils/sampling/ours/compass/`；**100% 纯黑箱**（零 ODE 方程、零悬崖启发式、零 `lev_ll`、单模型 $M=1$）、每轮平均前向 `7,855 < 8,500` |

---

### 本轮替换说明 · HGGS 专项首选 `hggs_full_z`

GF 的近邻和距离分母统一使用训练粗池的 Z-score 坐标。保留 `hggs_full` 作为作者原始物理距离对照。

保留旧 `hggs_gf_mgs` 和 `hggs_mgs`。新入口使用 10k LHS 粗池真值做五邻居边界筛选（2k）和五次高残差补选（每次 600）。新初始化的 FNO 从 GF 保留的 5k 起步，进行 10 轮 GMM 分层遗传生成，每轮 2,500。最终训练 30k，需 35k 个唯一成功标签。与 30k 查询主表分开统计。详见 [实验设计第 4.4 节](BASELINE_DESIGN_2026-12-25.md) 和 [运行指南](GUIDE.md)。

## 3. 历史批次的补充与附录方法

- **离线监督数据选择（需读取未选候选真轨迹，不与严格 30k-ODE 主动学习混排）**：
  - `peaks_regression`（Gurbuz et al., **ICML 2025**，`baseline/peaks.py`）：回归任务梯度核锚定流式选样；
  - `eracs_regression`（Cheng et al., **NeurIPS 2025**，`baseline/eracs.py`）：训练期梯度 SNR 触发 + 非负 OMP 动态核心集。
- **其他经典池选基线（代码保留供扩展消融）**：
  - `bait_ll`（Ash et al., **NeurIPS 2021**，`baseline/bait.py`）、`topk`（QBC / Seung et al. **COLT 1992** + AL4PDE **ICLR 2025**，`baseline/uncertainty.py`）、`coreset_ll` / `max_dist_pred`（`baseline/diversity.py`）。

---

## 4. 历史批次的披露范围

1. **禁止混淆框架年份与算法年份**：AL4PDE（ICLR 2025）是评测框架，其收录的 `Power (TMLR 2023)`、`LCMD (JMLR 2023)`、`QBC/Top-K (COLT 1992)` 均按各自原论文年份标注。
2. **白盒与黑箱区分**：`physics_pre_power` 需要解析 ODE 右端项（白盒）；`COMPASS-Clean 8.5k` 及其他 11 个正式基线均为纯黑箱或仅依赖模型特征/轨迹预测。
3. **跨任务迁移边界**：`lev_ll`、`clustering_sensitivity`、`low_rank` 原论文并非针对生物事件 ODE 代理模型，本项目将其特征/损失适配到 FNO 末层隐藏特征与 39 维轨迹回归；`hggs_gf_mgs`、`ogas_round`、`oed_temporal`、`breed` 均在统一合法参数域内按相同 30k ODE 预算对比。
