# 采样基线来源、年份与任务适配权威清单

本文件汇总当前冻结 `5k → 30k` 双轨统一协议（`protocol_5k_30k_100plus100`）下全部 **12 个正式基线**（8 个 Track 1 候选池方法 + 4 个 Track 2 无池连续生成方法）、附录保留基线以及本方法 **`COMPASS-Clean 8.5k`** 的准确论文出处、发表年份/会议、项目源码位置与任务适配边界，供论文撰写与审稿核查直接引用。

所有基线均在 `budding_yeast_v2/utils/sampling/` 内独立实现，运行时不导入外部参考仓库；所有方法在选样与训练阶段严禁接触 `real_mutants` 或 `synth_test` 标签。

---

## 1. Track 1：候选池主动学习基线（8 项，每轮 8,500 不相交分片）

在 `candidate_window='disjoint_shard'` 协议下，每轮仅扫描当前 8,500 条无标签候选分片并选出 2,500 条；累计真值/ODE 访问严格 `<= 30,000`。

| 方法 ID | 论文与作者 | 年份 / 会议 | 核心机制 | 项目源码与适配边界 |
| :--- | :--- | :--- | :--- | :--- |
| `random` | Uniform Random Sampling | Baseline | 在每轮分片内均匀随机抽取 | `baseline/random.py`；同协议零信息基线 |
| `power` | Kirsch et al., *Stochastic Batch Acquisition: A Simple Baseline for Deep Active Learning* | **TMLR 2023** | 集成认知分歧加幂次/Gumbel 随机批采（AL4PDE 评测框架 ICLR 2025 亦采用） | `baseline/uncertainty.py`；2 成员 FNO 集成预测方差，主评测仅评成员 0 |
| `lcmd_ll` | Holzmüller et al., *A Framework and Benchmark for Deep Batch Active Learning for Regression*（BMDAL） | **JMLR 2023** | 末层特征空间中最大簇最小距离（LCMD）贪心覆盖 | `baseline/diversity.py`；使用主 FNO 末层隐藏特征 512 维随机高斯投影 |
| `vessal_penultimate` | Saran et al., *Streaming Active Learning with Deep Neural Networks*（VeSSAL） | **ICML 2023** | 末层特征在线行列式点过程/体积采样流式多样性选样 | `continual/selectors.py`；使用主 FNO 倒数第二层隐藏特征投影 |
| `clustering_sensitivity` | Axiotis et al., *Data-Efficient Learning via Clustering-Based Sensitivity Sampling: Foundation Models and Beyond* | **ICML 2024** | 特征聚类代表点损失 + 簇内距离构造敏感度并按逆概率权重有放回抽样 | `baseline/clustering_sensitivity.py`；每轮 500 代表点（20%）直接编入训练集 + 2,000 有放回抽样，零浪费 ODE |
| `low_rank` | Cohen-Addad et al., *Active Learning with Low-Rank Structure for Data Selection* | **ICML 2026** | 主 FNO 隐藏特征杠杆选地标，RBF 核岭回归估计轨迹损失并按低秩敏感度带权抽样 | `baseline/low_rank.py`；每轮 500 地标（20%）编入训练集 + 2,000 带权抽样；任务适配版，非原抽象基方向查询 |
| `lev_ll` | Ma et al., *Towards Scalable Data Diversification for Language Model Pretraining via Leverage Score Sampling*（Lev） | **arXiv 2026** | 累计正则化 Gram 矩阵求逆的杠杆分数 $q(x)=\phi(x)^\top (G+\lambda I)^{-1}\phi(x)$ 分块增量选样 | `baseline/diversity.py` + `continual/selectors.py`；将原文文本嵌入迁移为主 FNO 末层隐藏特征（输入特征版为 `lev_input`） |
| `physics_pre_power` | Polanska et al., *Data-Efficient Neural Operator Training via Physics-Based Active Learning*（Physics-PRE） | **ICLR 2026 Workshop** | 预测轨迹的解析 ODE 物理残差归一化评分 + Power 概率批采 | `baseline/physics_pre.py`；**白盒方法**（需读取解析 ODE 右端项）；在事件跳变邻域屏蔽差分，非完整事件重置残差 |

---

## 2. Track 2：无候选池主动查询合成基线（4 项 + 本方法）

不访问固定离线候选池，每轮在连续/混合合法参数域中在线合成 2,500 个新参数并现场调用 ODE 求解器获取真值轨迹（严格 `<= 30,000` 次总 ODE）。

| 方法 ID | 论文与作者 | 年份 / 会议 | 核心机制 | 项目源码与适配边界 |
| :--- | :--- | :--- | :--- | :--- |
| `breed` | Dymchenko et al., *MelissaDL × Breed*（OGAS App. B.5 高误差变异基线） | **SC-W 2024** | 高残差样本的高斯混合变异与自适应多重要性采样 | `baseline/breed.py` + `continual/generation.py`；在连续盒域生成合法参数并解 ODE |
| `hggs_gf_mgs` | Rao et al., *Hierarchical Gradient-Based Genetic Sampling for Accurate Prediction of Biological Oscillations*（HGGS） | **AAAI 2025**（2024 预印本） | 前 5 轮代理梯度边界过滤（GF）+ 后 5 轮无池遗传多网格进化（MGS） | `baseline/hggs.py` + `continual/hggs.py`；严格遵循原论文 50/50 阶段划分，将标量振荡频率扩展为 39 维完整轨迹 |
| `oed_temporal` | Xu et al., *Data Generation with Optimal Experimental Design for Operator Learning*（OED） | **CMAME 2026** | 线性高斯后验更新与递减探索 UCB，每轮 8,500 零成本搜索后取 Top-2,500 解 ODE | `baseline/oed.py` + `continual/generation.py`；使用统一初始集与多通道时序信息量特征字典适配 |
| `ogas_round` | Cesar et al., *Learning Where to Simulate: Generative Active Sampling for Online PDE Surrogate Training*（OGAS） | **NeurIPS 2026** | 条件扩散模型（DDPM，width=1024）+ 难度判别器密度比修正 + 历史缓冲生成新仿真参数 | `baseline/ogas.py` + `continual/generation.py`；同步至 10 轮共同轮界，仅使用 Loss 信号分支并在连续域解码合法参数 |
| **`ours_compass`**（**COMPASS-Clean 8.5k**） | 本项目方法（2026） | **Ours** | 零先验因果组合流形发现 + 全量 0-ODE 二元/度限 $C_3$ 三角上位性挖掘 + 50/50 无权/风险双空间分层设施选址 | `utils/sampling/ours/compass/`；**100% 纯黑箱**（零 ODE 方程、零悬崖启发式、零 `lev_ll`、单模型 $M=1$）、每轮平均前向 `7,855 < 8,500` |

---

## 3. 代码库保留但移出主表的补充/附录基线

- **离线监督数据选择（需读取未选候选真轨迹，不与严格 30k-ODE 主动学习混排）**：
  - `peaks_regression`（Gurbuz et al., **ICML 2025**，`baseline/peaks.py`）：回归任务梯度核锚定流式选样；
  - `eracs_regression`（Cheng et al., **NeurIPS 2025**，`baseline/eracs.py`）：训练期梯度 SNR 触发 + 非负 OMP 动态核心集。
- **其他经典池选基线（代码保留供扩展消融）**：
  - `bait_ll`（Ash et al., **NeurIPS 2021**，`baseline/bait.py`）、`topk`（QBC / Seung et al. **COLT 1992** + AL4PDE **ICLR 2025**，`baseline/uncertainty.py`）、`coreset_ll` / `max_dist_pred`（`baseline/diversity.py`）。

---

## 4. 公平对比与披露声明

1. **禁止混淆框架年份与算法年份**：AL4PDE（ICLR 2025）是评测框架，其收录的 `Power (TMLR 2023)`、`LCMD (JMLR 2023)`、`QBC/Top-K (COLT 1992)` 均按各自原论文年份标注。
2. **白盒与黑箱区分**：`physics_pre_power` 需要解析 ODE 右端项（白盒）；`COMPASS-Clean 8.5k` 及其他 11 个正式基线均为纯黑箱或仅依赖模型特征/轨迹预测。
3. **跨任务迁移边界**：`lev_ll`、`clustering_sensitivity`、`low_rank` 原论文并非针对生物事件 ODE 代理模型，本项目将其特征/损失适配到 FNO 末层隐藏特征与 39 维轨迹回归；`hggs_gf_mgs`、`ogas_round`、`oed_temporal`、`breed` 均在统一合法参数域内按相同 30k ODE 预算对比。
