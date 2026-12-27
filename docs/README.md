# 项目文档导航

当前优先开展采样算法创新。日常运行先看[采样实验指南](sampling/GUIDE.md)，恢复研究先看[采样接手入口](sampling/research/README.md)。仓库规则见 [AGENTS.md](../AGENTS.md)。

## 按任务查阅

| 任务 | 主文档 | 需要追溯时 |
|---|---|---|
| 主动采样 | [训练协议与运行](sampling/GUIDE.md) · [基线清单](sampling/BASELINES.md) | [LHS51 划分与重叠审计](sampling/SAMPLING_DOMAIN_AUDIT.md) · [历史结果](sampling/LEADERBOARD.md) |
| 神经网络独立训练 | [正式基线与训练协议](operators/PAPER_V1.md) · [模型接口](operators/GUIDE.md) | [结果与历史参考](operators/LEADERBOARD.md) · [容量提案](operators/PAPER_V1.md#容量匹配提案) · [跨架构待办](operators/GUIDE.md#sampling) |
| 研究交接 | [采样路线](sampling/research/README.md) · [神经算子路线](operators/research/README.md) | 各路线入口链接当前状态、研究记录和证据清单 |

<details>
<summary>公共参考与审计资料</summary>

- 共用规则：[数据与归一化](shared/DATASETS_AND_NORMALIZATION.md) · [字段](shared/DATASETS_AND_NORMALIZATION.md#sample) · [损失与评测](shared/LOSSES_AND_PHYSICS_CONSTRAINTS.md)
- 数据生成：[命令](shared/DATA_GENERATION_QUICKSTART.md) · [代码走读](shared/BUDDING_RANDOM_WALKTHROUGH.md) · [Fission 扩展](shared/FISSION_EXTENSION.md)
- 采样审计：[实验设计](sampling/BASELINE_REVIEW.md#design) · [逐方法复核](sampling/BASELINE_REVIEW.md#audit) · [参数域](sampling/SAMPLING_DOMAIN_AUDIT.md#domain)
- 模型历史：[基线选型](operators/notes/BASELINE_SELECTION_AUDIT.md) · [模型与关系图档案索引](operators/GUIDE.md#history)
- 科研协作：[交接规范](shared/DUAL_AGENT_HANDOFF.md) · [采样提案与报告](sampling/research/README.md#handoff) · [算子交接](operators/research/README.md#handoff)

</details>
