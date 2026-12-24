# 项目文档导航（双线科研结构）

本项目包含**公共底座**与**两条并行科研创新路线**（路线一：主动采样算法 `COMPASS`；路线二：神经算子架构），两条线拥有各自独立的指南、榜单与科研账本，互不串台。仓库治理规则以根目录 [AGENTS.md](../AGENTS.md) 为准。

---

## 1. 公共底座（`docs/shared/`，两条路线共用）

| 文档 | 内容 |
| :--- | :--- |
| [数据与归一化](shared/DATASETS_AND_NORMALIZATION.md) | `offline_pools/` 离线池、`5k → 30k` 共享划分、seed 隔离与冻结归一化 |
| [损失与评测](shared/LOSSES_AND_PHYSICS_CONSTRAINTS.md) | `rel_l2_safe` 零超参训练损失、物理空间与通道归一化客观指标（`NMSE/NRMSE/NMAE/bVRMSE/R²/MAE/MSE/Corr`）与选模契约 |
| [样本字段契约](shared/DATASET_SAMPLE_CONTRACT.md) | 离线池与数据集的张量/元数据字段规范 |
| [数据生成速查](shared/DATA_GENERATION_QUICKSTART.md) | Budding / Fission 数据生成命令速查 |
| [数据生成代码走读](shared/BUDDING_RANDOM_WALKTHROUGH.md) | `budding_random` 采样与仿真流程走读 |
| [Fission 跨物种扩展](shared/FISSION_EXTENSION.md) | 裂殖酵母 16 变量 / 58 参数跨系统契约与兼容边界 |
| [双 Agent 科研协作规范](shared/DUAL_AGENT_HANDOFF.md) | Codex (Astra) 出方案 × Antigravity 实施回传的省额度交接协议与模板 |

---

## 2. 路线一：采样算法 `COMPASS`（`docs/sampling/`，基本收官）

> 跨会话接手采样任务先读 [采样研究交接入口](sampling/research/README.md)。当前冠军：`COMPASS-Clean 8.5k`（纯黑箱，Real `bVRMSE 0.2444`，Synth `0.2601`）。

| 文档 | 内容 |
| :--- | :--- |
| [采样实验指南](sampling/GUIDE.md) | `5k → 30k` 双轨统一持续采样协议、`COMPASS-Clean 8.5k` 与运行入口 |
| [采样基线权威出处](sampling/BASELINES.md) | 12 个双轨基线（年份/出处/项目适配）与 COMPASS 对比清单 |
| [采样主榜与消融](sampling/LEADERBOARD.md) | `5k → 30k` 三种子双测试集主榜、胜出幅度与单变量精简消融轨迹 |
| [采样科研主记录（R01–R34l）](sampling/research/journal.md) | 全程假设、对照、负结果归因与决策链 |
| [采样当前状态 JSON](sampling/research/current_state.json) · [证据清单](sampling/research/evidence_manifest.json) | 机器可读状态快照与外部报告路径/SHA256 |

---

## 3. 路线二：神经算子架构（`docs/operators/`，持续推进）

> 跨会话接手神经算子任务先读 [神经算子研究交接入口](operators/research/README.md)。当前处于 `M03` 诊断/设计完成、准备启动 `M04` 统一新协议基准的起跑线。

| 文档 | 内容 |
| :--- | :--- |
| [模型与架构指南](operators/GUIDE.md) | `models/baselines/` 与 `models/ours/` 接口契约、注册规范与历史档案索引 |
| [神经算子榜单](operators/LEADERBOARD.md) | 统一 `rel_l2_safe` 新协议主榜框架与 2026-10-30 历史单种子归档对照 |
| [神经算子科研主记录（M01–M03）](operators/research/journal.md) | BioRefiner / HANO / 图算子演化、20 坏例根因、`marker_closure` 消融与 ICHFO 设计 |
| [算子当前状态 JSON](operators/research/current_state.json) · [证据清单](operators/research/evidence_manifest.json) | 机器可读算子线状态、模型清点与已验证分析产物 SHA256 |
| [历史技术档案（`operators/notes/`）](operators/notes/OPERATOR_DESIGN_AND_BADCASES_2026-10-30.md) | 完整保留的 7 份模型全景、坏例诊断、调控图契约与 18 标准基线审计原件 |

---

*早期 10–11 月过程日志与临时快照已从工作区清理，均完整保留在 Git 提交历史中。*
