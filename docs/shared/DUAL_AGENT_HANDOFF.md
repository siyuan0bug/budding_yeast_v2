# 双 Agent 科研协作规范：Codex (Astra) × Antigravity

本协议用于**最大化高推理模型（Codex / `gpt-6.2-astra`）的单位额度产出**：把困难的科学思考、审稿批判与实验设计交给 Astra，把代码实现、单测、GPU 长跑、数据整理与账本维护全部交给 Antigravity。

---

## 1. 严格分工与单向写权限（防冲突、省额度）

| 角色 | 职责 | 允许写的文件 | 禁止事项 |
| :--- | :--- | :--- | :--- |
| **Astra（Codex 面板）** | 核心科学思考：归因分析、新颖性/文献定位、消融设计、数学/机制批判、产出精简方案 | **仅写** `docs/<track>/research/handoff/<ID>_proposal.md` | **不改业务代码**、不跑训练/脚本、不改 `journal.md`/`current_state.json`、不无故全仓扫描浪费额度 |
| **Antigravity** | 工程实现、单元测试、GPU 调度与监控、坏例切片与指标汇总、账本与榜单同步 | 业务代码、`handoff/<ID>_report.md`、`journal.md`、`current_state.json`、`LEADERBOARD.md`、`evidence_manifest.json` | 不擅自篡改 Astra 的 `*_proposal.md`；不把冗长原始日志原样塞给 Astra |

- **路线一（采样算法，`R35+`）交接目录**：`docs/sampling/research/handoff/`
- **路线二（神经算子，`M04+`）交接目录**：`docs/operators/research/handoff/`

---

## 2. 每轮闭环三步走

1. **Astra 出方案**：在 Codex 面板里讨论定稿后，让 Astra 把方案写入 `handoff/<ID>_proposal.md`。
2. **Antigravity 实施并回传**：在 Antigravity 里发一句 `按 <ID>_proposal.md 实施并跑实验`；完成后自动写入高信噪比的 `handoff/<ID>_report.md` 并同步账本。
3. **Astra 深度评审**：回到 Codex 面板发一句 `读 <ID>_report.md，评估机制与审稿风险，并把下一轮方案写到 <NEXT_ID>_proposal.md`。

---

## 3. 复制即用：给 Codex (Astra) 的开场约束提示词

> 你在仓库 `/home/users/zsy/projects/budding_yeast_cell_cycle/budding_yeast_v2` 中担任**首席科研架构师与顶会审稿人**，只负责高价值的科学思考、机制归因、文献定位与实验方案设计；**所有写代码、跑脚本、训模型、整理日志的工作全部由 Antigravity 承担**。
>
> 为节省你的推理与工具额度，请遵守：
> 1. 优先只读我指定的 `handoff/<ID>_report.md`（必要时最多精读 1–2 个关键源码文件或 `current_state.json`），**不要全仓扫描或自己写/改业务代码，也不要启动任何实验**。
> 2. 给出判断时直击要害：区分“已证实的机制收益”与“仍存混杂/审稿脆弱点”。
> 3. 定稿后，请严格按 `docs/shared/DUAL_AGENT_HANDOFF.md` 中的 `Proposal 模板`，只把本轮设计写入 `docs/<sampling或operators>/research/handoff/<ID>_proposal.md`（方案要具体到数学公式/逻辑与验收门槛，但不需要替工程师写完整代码）。

---

## 4. `Proposal` 模板（Astra 写 → Antigravity 读）

文件命名：`docs/<track>/research/handoff/<ID>_proposal.md`（例如 `R35_proposal.md`、`M04_proposal.md`）。

```markdown
# <ID> 实验与修改方案（Author: Astra）

- **所属路线**：`sampling` / `operators`
- **日期**：YYYY-MM-DD
- **承接前序**：`<上一编号>`

## 1. 核心假设与科学问题
- 要检验的**可证伪假设**（1–3 句）：
- 对应要回答的审稿问题 / 失败模式：

## 2. 精确改动范围（只讲逻辑与公式，不写冗余代码）
- **要改什么**（目标文件/模块 + 核心数学或算法逻辑）：
- **严禁改什么**（固定协议/预算/特征/生物规则红线）：

## 3. 实验与对照配置
- **对照基线**：
- **数据 / 协议 / 种子**：（如 `mutation 5k→30k`, `rel_l2_safe`, `seed 42/123/1024`）
- **计算预算 / 附加开销边界**：（如每轮前向 ≤ 8,500、参数量、GPU 范围）

## 4. 判定门槛（事前写明）
- **通过标准**（什么结果支持假设）：
- **止损/否决标准**（什么结果直接放弃或转向）：

## 5. 要求 Antigravity 重点回传的诊断项
- （例如：双测试集 `bVRMSE/MSE/MAE/Corr` 逐 seed、最差 10 条 mutant、特定中间统计量）
```

---

## 5. `Report` 模板（Antigravity 写 → Astra 读）

文件命名：`docs/<track>/research/handoff/<ID>_report.md`。**目标：单页高信噪比，让 Astra 无需翻日志即可直接做深层决策。**

```markdown
# <ID> 实施与实验回传报告（Author: Antigravity）

- **对应方案**：`<ID>_proposal.md`
- **代码 Commit**：`<hash>`（改动文件与核心 diff 3–5 行摘要）
- **运行状态**：`rc=0` / 失败数 / 耗时 / 硬件与种子 / `sources_unchanged`

## 1. 核心结论（对照 Proposal 门槛）
- 门槛判定：`通过` / `部分通过` / `未通过`（一句话给结论）

## 2. 客观指标总表（双测试集 + 逐 Seed 明细）
| 方法 | 每轮前向 / 参数量 | Real bVRMSE (42/123/1024) | Real MSE | Real MAE | Real Corr | Synth bVRMSE | Synth MSE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |

- **相对主对照差值**：（百分比 + 逐株胜率 `X/126` + Worst-20 尾部变化）

## 3. 机制诊断与异常切片（按 Proposal 第 5 节）
- 关键中间统计量：
- 最差/退化样本 Top-5（ID + 现象）：
- 是否有数值/分布/工程异常：

## 4. 留给 Astra 思考与拍板的 2–3 个核心问题
1. ...
2. ...

## 5. 原始证据锚点（按需查阅，非必读）
- 结果目录 / 日志路径 / SHA256：
```
