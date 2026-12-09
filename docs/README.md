# 项目文档

日常开发只需从以下五份现行指南进入。仓库治理规则以根目录 [AGENTS.md](../AGENTS.md) 为准。

科研跨会话/跨平台接手先读 [研究交接入口](research/README.md)：定位唯一研究记录、当前状态与原始证据，避免依赖聊天历史。

| 指南 | 内容 |
| :--- | :--- |
| [1. 模型与架构](1_ARCHITECTURE_AND_MODELS.md) | 模型入口、输入输出契约、神经算子设计与关系图索引 |
| [2. 采样实验指南](2_ACTIVE_LEARNING_GUIDE.md) | `5k → 30k` 双轨统一协议、`COMPASS-Clean 8.5k` 与基线运行入口 |
| [3. 损失与评测](3_LOSSES_AND_PHYSICS_CONSTRAINTS.md) | `rel_l2_safe` 训练损失、物理空间客观指标与选模契约 |
| [4. 数据与归一化](4_DATASETS_AND_NORMALIZATION.md) | `offline_pools/` 离线池、`5k → 30k` 共享划分、seed 与冻结归一化 |
| [5. 基准榜单与结果](5_BENCHMARK_AND_LEADERBOARD.md) | `5k → 30k` 三种子双测试集最新主榜、消融表与结果目录入口 |

### 子目录职责

- `models/`：神经算子架构设计（ICHFO、模型全景）、酵母关系图契约与模型基线审计。
- `reference/`：现行数据样本契约、数据生成速查、裂殖酵母扩展规范及 [采样基线权威出处清单](reference/SAMPLING_BASELINES_REFERENCE.md)。
- `research/`：跨平台研究主账本（`journal.md`、`current_state.json`、`evidence_manifest.json`）；原始指标、权重、轨迹与图留在外部实验目录。
- 早期 10–11 月过程日志与历史快照已从工作区清理，均完整保留在 Git 提交历史中。
