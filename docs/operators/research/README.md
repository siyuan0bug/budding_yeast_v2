# 神经算子科研接手入口（Track B: Operators）：Codex / Antigravity / 人工

本文件是**路线二（神经算子架构创新）**的跨会话/跨平台接手规则，与 [路线一（采样算法）接手入口](../../sampling/research/README.md) 彼此独立、互不串台。

## 唯一研究记录与当前状态

- [当前状态 JSON](current_state.json)：算子线最新完成编号（`M01+`）、架构清点、当前阶段与下一步建议。
- [神经算子研究记录](journal.md)：从 `M01` 起的历史模型演化（BioRefiner / HANO / 图算子）、坏例归因、负结果、ICHFO 设计与后续实验决策链。
- [证据版本清单](evidence_manifest.json)：已核验分析报告、审计 JSON 与未来实验目录的路径及 SHA256。
- [神经算子榜单](../LEADERBOARD.md)：统一新协议主榜框架与 2026-10-30 历史单种子归档对照。
- [历史技术档案目录](../notes/)：完整保留原始模型全景、坏例诊断、调控图契约与 18 标准基线审计。
- [双 Agent 交接规则](#handoff)

本目录记录是神经算子路线的单一事实来源，禁止在平台私有 memory 中维护第二份互相冲突的“最新状态”。

## 每次接手的最低阅读顺序

1. 读根目录 [AGENTS.md](../../../AGENTS.md)，确认仓库边界、标准基线隔离规则及本轮用户授权的 GPU/资源范围。
2. 读本目录 [current_state.json](current_state.json) 和 [journal.md](journal.md) 首页快照及最新条目，区分**历史旧实现归档观测**、**已实现未正式重训的代码**与**正式多协议新实验结论**。
3. 核查当前 `git status`、是否有活跃训练进程/tmux、以及 [公共数据与损失规范](../../shared/LOSSES_AND_PHYSICS_CONSTRAINTS.md)。
4. 动手修改或启动训练前，明确说明接续哪个研究编号（`M04+`）、固定对比基线与预算、使用的数据与损失协议，不把旧单种子归档或冒烟测试当正式 SOTA。

## 写回与科学纪律

- **独立编号**：神经算子线统一使用 **`M01, M02, M03, ...`**（与采样线 `R01+` 明确区分），顺延记录，不覆盖旧条目，负结果必须如实保留。
- **基线严格隔离**：`models/baselines/` 中的标准基线不得注入原论文没有的图先验或参数调制；原创算子放 `models/ours/` 并通过 `models/yeast_lit_module.py` 注册。
- **损失与数据对齐**：新架构横向对比必须在同数据池、同随机种子（至少 3 种子 `42/123/1024`）、同训练损失（`rel_l2_safe` 或单列损失对照）下进行，禁止只给 ours 换更优损失后宣称架构优势。
- **零测试泄露**：`real_mutants`（126 株）已反复用于架构诊断，属于开发参考基准；严禁按 `real_mutants` 挑 epoch/超参或定向补点后宣称盲测泛化，论文级验证需设计留出组合/强度/跨物种（Fission）泛化测试。
- **物理与计算双透明**：同步报告 `bVRMSE`（含 Median / P90 / Worst-20）、`MSE`、`MAE`、`Corr`、可训练参数量与端到端推理延迟（含事件求根/重置开销）。

## 给另一个平台的启动提示

可直接复制：

> 请在仓库`/home/users/zsy/projects/budding_yeast_cell_cycle/budding_yeast_v2`继续**神经算子（Track B）**科研。先读取 AGENTS.md 和 docs/operators/research/README.md，再读其中的 current_state.json、journal.md 最新条目与 evidence_manifest.json。注意区分历史单种子归档（2026-10-30）与当前 rel_l2_safe 新协议，不修改标准 baseline 的纯粹机制，不使用 real_mutants 调参选模。行动后同步写回 docs/operators/research/ 下的记录与状态文件。

<a id="handoff"></a>

## 双 Agent 交接（M04+）

Astra 在本路线的 `handoff/<ID>_proposal.md` 写提案。Antigravity 在 `handoff/<ID>_report.md` 回传结果，并同步更新 [journal.md](journal.md)、[current_state.json](current_state.json) 和[榜单](../LEADERBOARD.md)。首次交接时如无 `handoff/` 目录，随提案创建。角色分工和模板见[协作规范](../../shared/DUAL_AGENT_HANDOFF.md)。
