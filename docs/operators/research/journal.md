# 神经算子科研主记录（Track B: Neural Operators，`M01+`）

> 本记录追踪**路线二：神经算子架构创新**的假设、历史设计演化、坏例机制剖析、负结果归因与正式实验决策链。  
> 路线一（采样算法 COMPASS，`R01–R34l`）独立维护于 [采样研究主记录](../../sampling/research/journal.md)。

---

## 首页快照（2026-12-27）

| 项目 | 当前事实 |
| :--- | :--- |
| **最新完成阶段** | M04 九项基线复现、精度整改和合成输入验证 |
| **当前状态** | 正式多种子对照尚未启动。数据与运行资源待冻结。 |
| **在役标准基线** | 共 26 个注册入口，M04 使用[九类十配置](../PAPER_V1.md)。原十项清单保留为历史候选。 |
| **在役原创算子库** | `models/ours/` 保留 30+ 前期生物/图/多尺度/事件算子源码（`BioRefiner` 谱系、`HANO`、`BioMassActionRefiner`、`biom_refiner_marker_closure`、异构图算子族等）及统一源码图契约 |
| **活跃训练任务** | 无（`active_research = null`） |
| **下一步起点（`M04` 候选）** | 在统一新协议（`offline_pools/` + `rel_l2_safe` + 三种子 `42/123/1024` + 双测试集 `bVRMSE/MSE/MAE/Corr`）下重建可信多架构基线对照，并验证新算子核心假设 |

### 研究索引

| 编号 | 日期 | 主题 | 状态 | 核心文档 / 证据 |
| :--- | :--- | :--- | :--- | :--- |
| **M01** | 2026-09 ~ 10-18 | 第一代生物/图/多尺度神经算子谱系、IC/WT 契约修复与源码图统一 | 已归档（设计保留） | [模型全景快照](../notes/GUIDE_SNAPSHOT_1_ARCHITECTURE_AND_MODELS.md)、[酵母图来源契约](../notes/YEAST_GRAPH_SOURCE_CONTRACT_2026-10-18.md) |
| **M02** | 2026-10-19 ~ 10-21 | 六关系/27 模块图修复、18 标准基线重构与 Fission 接口对齐 | 已完成并验证（`371 passed`） | [关系图修复](../notes/GRAPH_RELATION_MODULE_FIX_2026-10-19.md)、[基线选型审计](../notes/BASELINE_SELECTION_AUDIT.md)、[OperatorFree 基线](../notes/BASELINE_SELECTION_AUDIT.md#operatorfree) |
| **M03** | 2026-10-30 | 54 配置跨模型审计、20 坏例机制剖析、`marker_closure` 消融与 ICHFO 架构设计 | 诊断与消融代码完成；**未正式重训** | [坏例与 ICHFO 完整设计](../notes/OPERATOR_DESIGN_AND_BADCASES_2026-10-30.md)、[证据清单](evidence_manifest.json) |
| **M04** | 2026-12-26 ~ 12-27 | 九项算子基线复现与精度整改 | 合成检查通过，未正式重训 | [配置与验收](../PAPER_V1.md) |

---

## M01：第一代原创生物算子谱系、契约审计与源码图统一（2026-09 ~ 2026-10-18）

### 1.1 历史原创架构脉络（代码完整保留在 `models/ours/`）
前期针对出芽酵母细胞周期 ODE 的刚性（stiff）、多时间尺度、双稳态分岔与离散事件跳跃，研发并验证了四大原创算子族（完整说明见 [模型全景快照](../notes/GUIDE_SNAPSHOT_1_ARCHITECTURE_AND_MODELS.md)）：
1. **`BioRefiner` 进化谱系**（`bio_refiner.py`、`bio_refiner_plus.py`、`bio_refiner_attractor*.py`、`bio_refiner_causal*.py`、`bio_refiner_dynamic*.py`、`bio_refiner_latch_causal.py`、`bio_event_hybrid_operator.py`、`bio_event_refiner.py`）：
   - `BioRefinerPlus`（`biom_refiner_plus`）：Stage 1 `BioMechPathwayOnly` 全时域粗预测 + Stage 2 `ModularStiffRefiner`（差分/曲率特征、时间金字塔、`StoichiometricGraphAttention`）残差细化。
   - `BioRefinerAttractor / AttractorPlus`：引入参数门控稳态吸引子投影 $\hat{y}(t) = (1-\alpha(P))\hat{y}_{\text{osc}}(t) + \alpha(P)\mathbf{y}_\infty(P)$，试图抑制阻滞突变体伪振荡。
   - `BioRefinerCausalReach / Causal`：尝试以因果扩张卷积限制时间方向信息流。
2. **`HANO` 多尺度分层自适应算子**（`hano.py`）：解耦宏观质量增长、周期素主振荡与检验点高频跃迁，附带 `hano_no_event` / `hano_no_flux` / `hano_no_graph` / `hano_refine` 消融变体。
3. **物理通量与质量作用算子**（`bio_mass_action_refiner.py`、`bio_flux_operator.py`、`dynamic_reaction_flux_operator.py`、`physics_constrained_biochemical_operator.py`）：在隐层构造化学计量矩阵与通量特征。
4. **生物异构图与谱图算子族**（`hetero_graph_*`、`gated_graph_resnet_film.py`、`multiscale_diffgraph.py`、`dualpath_spectralgraph.py`、`channel_hyper_fno.py`、`cross_fno.py`、`wno_cross.py`、`lno_cross.py`）。

### 1.2 关键审计发现与修复（重要历史教训）
- **2026-10-18 Checkpoint 核验**：发现历史主力 `BioRefinerPlus` checkpoint 中的 `graph_bias` 实际退化为单位矩阵（默认图路径相对路径解析失败静默回退），证明早期高分来自稠密跨变量注意力与粗细化结构，而非预期中的 218 条生物图边；同期修复了 Attractor/CausalReach 的 IC 切片布局和 WT 表示空间缺陷。
- **源码图来源统一契约**（详见 [YEAST_GRAPH_SOURCE_CONTRACT_2026-10-18.md](../notes/YEAST_GRAPH_SOURCE_CONTRACT_2026-10-18.md)）：确立 `data/yeast_graph.py:build_yeast_graph()` 为唯一权威图生成器（从 ODE/事件源码直接解析：连续非自环边 **218 条**、事件新增 **8 条**、并集 **226 条**），支持 `current` / `checkpoint` 两种显式加载策略与来源指纹，杜绝静默回退。

---

## M02：六关系/27 模块图修复、18 标准基线重构与 Fission 扩展（2026-10-19 ~ 2026-10-21）

- **图关系与模块方向修复**（详见 [GRAPH_RELATION_MODULE_FIX_2026-10-19.md](../notes/GRAPH_RELATION_MODULE_FIX_2026-10-19.md)）：六关系消费者切换至同源 ODE 反应覆盖层 + untyped 补充，总支持与源码图严格一致（218/226 边），修正了 `DynamicPlus` 27 模块图邻接与符号方向，并统一运行链路参数显式映射（消除 `**kwargs` 吞参问题）。
- **18 个标准基线严格清理与对齐**（详见 [BASELINE_SELECTION_AUDIT.md](../notes/BASELINE_SELECTION_AUDIT.md) 与 [算子无关模型适配](../notes/BASELINE_SELECTION_AUDIT.md#operatorfree)）：
  - `models/baselines/` 清理删除所有魔改调制版、时序预测冗余模型与重复别名，保留 **18 个标准骨干实现**（`mlp, resnet, unet, kan, transformer, mamba, deeponet, fno, wno, mwt, gnot, transolver, lno, neural_ode, sc_fno, bregman_fno, lamo, konode`），上游源码 SHA256 记录于 [BASELINE_SELECTION_AUDIT.json](../notes/BASELINE_SELECTION_AUDIT.json)。
  - `models/ours/` 中原图/跨注意力版改名 `cross_wno` / `cross_lno`，与标准基线彻底解耦。
  - `sc_fno` 严格绑定独立求解器 Jacobian sidecar 及其预处理指纹，禁止在无灵敏度监督时静默退化为普通 FNO。
  - 完整回归 **`371 passed`**，覆盖 18 模型输入输出契约、梯度、严格权重重载、Fission 16 变量/58 参数扩展与上游数值对照。
- **可比性红线**：重构前的历史单种子模型成绩不得改名归属于当前 18 标准基线。

---

## M03：跨模型坏例机制剖析、`biom_refiner_marker_closure` 消融与 ICHFO 设计（2026-10-30）

完整证据与数学推导见 [OPERATOR_DESIGN_AND_BADCASES_2026-10-30.md](../notes/OPERATOR_DESIGN_AND_BADCASES_2026-10-30.md)，原始分析产物位于 `/home/users/zsy/mydata/budding_yeast/analysis/operator_design_2026-10-30/`。

### 3.1 历史 54 配置横向剖析的核心结论（单种子历史归档，非新协议）
1. **中位数 vs 尾部脱耦**：历史 `BioRefinerPlus + hybrid_mse_rel` 中位数远优于旧 `FNO1d`（`0.03357 vs 0.05806`，逐例胜 `119/126`），但最差 20 条均值更脆弱（`0.68618 vs 0.51125`）导致平均 RelL2 反超失败。**新架构必须直面尾部坏例，而非只看中位数。**
2. **多尺度局部表示有潜力**：旧 `Bregman-WNO` 尾部误差（`0.42158`）明显优于同类 `hybrid_mse_rel` 模型，小波/多尺度局部核值得在新协议中保留为强基线。
3. **损失函数存在混杂**：`triple_dynamic` 使 `BioRefinerPlus` 在 `86~91/126` 条上改善（`#15` RelL2 `7.536 → 0.704`），后续公平架构对比必须隔离损失变量。
4. **复杂机制已有明确负例**：同用 `triple_dynamic` 的 `EventHybrid` 总体劣于 `BioRefinerPlus`；`CausalReach` 与 `AttractorPlus` 在极端坏例上出现严重退化（`#15 RelL2=9.307`、`#124 MSE=876.06`）。

### 3.2 20 个代表坏例的四大根因诊断
- **`#15`（条件参数响应失效）**：`cln3Δ bck2Δ + MC-CLN2` 中 `ksn2pp` 效应受上游 `SBF` 门控，扁平 MLP 将参数增大错误编码为无条件激活导致假 START；证明需要**反应局部的乘性/条件交互表示**，而非扁平参数拼接。
- **`#124`（上游周期素驱动瓶颈）**：2×2 驱动/事件日程替换诊断表明，保持预测驱动只修事件日程几乎无效（ORI MSE `21614.9 → 20687.0`），替换真实上游 CLB2/CLB5 驱动后 ORI MSE 骤降至 `0.035`。**优先修复上游连续流，而不是只靠末端读出修补。**
- **`#42`（四模块组合 OOD 与开关时程）**：超出合成 `L≤3` 范围且主误差在 `Vi20`（37.66%），提示需单列组合 OOD 与离散开关记忆评估。
- **`#104`（输入决定性缺口）**：原生 ODE 对照发现 `is_mutant_104` 的 180 分钟后定时合成标志未进入 141 维 `P`（同 `P` 同 `y0` 产生不同轨迹，最大绝对差 `0.2721`），需显式版本化外源干预程序输入 `u(t)`。

### 3.3 现有 `models/ours/` 的 6 项结构限制（已确认）
1. 事件历史为全程 `cummax` 锁存，无法在多周期分裂后复位；
2. 物理 guard 建在标准化变量求和上，未严格保持物理阈值 `CLB2=0.3` / `CLB2+CLB5=0.2`；
3. 硬编码 `E3→E4→E1→E2` 单一顺序，缩小了异常突变体可表达范围；
4. 图注意力仅是软偏置（`+0.5*graph_bias`），未强制源底物×速率的反应条件乘积；
5. 差分特征按索引步长而非物理 $\Delta t$，缺乏分辨率不变性；
6. `coarse → refine` 若粗轨迹落入错误拓扑分支，小残差无法纠正假启动。

### 3.4 已实现消融：`biom_refiner_marker_closure`（冻结实测 + 回归通过，未重训）
- 文件：[bio_refiner_marker_closure.py](../../../models/ours/bio_refiner_marker_closure.py)，参数量与原 Plus 完全一致（`9,321,111`），以并行 $O(\log T)$ affine scan 精确解析积分 `ORI/BUD/SPN` 线性驱动并按方向性物理交叉重置；15 项回归 + 2 步 bf16 真实数据冒烟通过。
- **冻结替换实测（126 株）**：`MAE 0.087015 → 0.078941 (-9.28%, 95/126 胜)`、`MSE 5.183655 → 4.722494 (-8.90%, 86/126 胜)`，但**历史 `RelL2 0.142708 → 0.148833 (+4.29% 退化)`**，且 BUD/SPN 均值 MSE 反升——再次印证“解析读出不能替代上游流修复”。

### 3.5 候选新架构设计蓝图：**ICHFO（Intervention-Conditioned Hybrid Flow Operator）**
- **状态**：完整设计与最小闭环已定稿，**尚未实现完整代码或开展正式训练**。
- **四核心要素**：
  1. 显式版本化输入（含外源干预程序 `u(t)`）与反应局部二部/条件乘积表示；
  2. 段内局部连续流映射 $\mathcal{F}_\theta(y_k, p, q_k, u_k, s) \mapsto \tilde{y}_k(s)$（显式满足 $s=0$ 恒等初值，可插拔 FNO/小波/GNOT 骨干）；
  3. 物理四事件并发首个方向交叉调度与精确状态重置闭环（配合 solver 精确 `event_type/event_time/y_minus/y_plus` 与右删失无事件监督）；
  4. 合成域同背景干预对损失 $L_{\text{pair}}$ 直接约束条件响应方向 + 可选解析读出消融；理论侧探索 saltation 敏感度与跨跳跃时间错位误差界。
- **重要边界提醒（结合近期采样线审稿反思）**：设计新算子时需同样警惕**白盒方程泄露风险**——若目标定位是通用神经算子而非特定方程求解器包装，应严格区分“纯黑箱通用结构（无 ODE 方程硬编码）”与“已知机理物理先验消融”，并对照推理延迟，防止“把求解器塞进网络却失去代理加速价值”。

---

## M04 九项架构复现整改（2026-12-26）

用户确认九项规模后，增加 [paper_v1 固定配置和验收说明](../PAPER_V1.md)。FEDONet 注册，DeepONet、hpFNOx、Laplace NO、SAOT、CoEvol-NO 按所选版本适配，MLP、FNO、Transolver 沿用核心。历史检查点默认 legacy。21 份来源哈希与作者数值核对通过，19 项严格验收测试包含在 140 项定向回归中。人工数据 CPU 单步用于功能检查。尚无正式训练、多种子排名或 GPU 可行性结论。

### M04 精度整改与验收（2026-12-27）

同输入同目标复查发现，旧版 Laplace NO 的三组 CPU BF16 输出相对差为 1.29–1.55。正式协议改用统一 FP32 和正学习率预热，保留作者 PR 行为，Laplace 整网额外关闭 autocast。新增原始 CoEvol 读出、初始化和首谱层耦合对照。27 项专项测试及作者数值核查通过。GPU 2 获准仅验证合成输入，单进程限显存，九项 batch 32 均完成前向反向。三种子 Laplace 输出相对差均为 0。详见[协议、验收边界与显存记录](../PAPER_V1.md)。未修改原创架构或发起正式实验。

## M04 2026-12-27 LHS51 训练预算对齐

采用 `paper_v1_lhs51_wsd_amp`，九类十配置，FNO-192 主对照和 FNO-48 容量对照，GPU BF16 mixed，Laplace NO 整网 FP32。固定 30k 每轮随机补 80 个抽取位置，batch 128，200 轮 47000 次更新。与四份 LHS51 日志逐轮核对 WSD，最大绝对差 0。WSD 与 cosine 的性能差异未测试。GPU 2 限额 16 GiB，十配置各完成两次合成 AdamW 更新，hpFNOx 分配峰值最高 9473.7 MiB。151 项回归和作者对照通过。30 个任务仅预览。详见[当前协议](../PAPER_V1.md)，检查记录在 scratch/m04_lhs51/。未启动正式训练。

## M04 2026-12-27 跨架构采样暂缓

当前优先开展采样算法创新。独立训练基线已完成合成验收，[跨架构接口审计和 P0–P2 待办](../GUIDE.md#sampling)留待后续处理。本次仅记录，不启动整改或实验。

## M04 容量比较待决

[容量匹配提案](../PAPER_V1.md#容量匹配提案)记录了 Laplace NO 增宽与两种 FNO 的比较用途。尚未变更实验配置，采样线继续使用 FNO-192。

## M04 后续实验待确认

1. **对齐两条路线的公共基准**：路线一已冻结 `offline_pools/`（`mutation` / `lhs` 100k）、`rel_l2_safe` 损失、`bVRMSE / MSE / MAE / Corr` 指标体系，并拥有高质量 `COMPASS-Clean 8.5k` 30k 训练集。下一步可先明确路线二的**核心科研问题与黑箱/机理定位**（例如：通用刚性/混合动力学黑箱算子 vs 生物机理混合算子 ICHFO）。
2. **重建可信 3 种子基准表（`M04`）**：在统一 `rel_l2_safe` + 固定 30k（或 100k）数据 + 三种子 `42/123/1024` 下，先跑通代表性标准基线（见九项 paper_v1）与 `biom_refiner_plus` / `biom_refiner_marker_closure`，建立无混杂的算子线主榜。
3. **分步消融新算子**：每次只加一个核心模块并对照参数量、双测试集客观指标（含尾部 Worst-20）与推理耗时。
