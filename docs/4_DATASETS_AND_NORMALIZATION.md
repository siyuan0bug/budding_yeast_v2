# 数据、Seed 与归一化

## 1. 当前冻结 100k 离线完整池

- 两个完整离线池各含 100,000 条 ODE 轨迹（生成 seed 固定 `42`），仅在外部保存一份，严禁各实验复制累计轨迹：
  - `/home/users/zsy/mydata/budding_yeast/offline_pools/mutation_100000_seed42_numerical_qc/dataset.json`
  - `/home/users/zsy/mydata/budding_yeast/offline_pools/lhs_matched_100000_seed42_numerical_qc/dataset.json`
- 真实突变体评测真值（126 株）：`/home/users/zsy/mydata/budding_yeast/benchmarks/budding_sampling/references/real_reference_b227aee93901.npz`。
- `mutation` 池按现行合法模块/模式规则生成，`lhs` 按已审核混合边际规则生成；字段契约与生成入口详见 [样本契约](reference/DATASET_SAMPLE_CONTRACT.md)、[数据生成速查](reference/DATA_GENERATION_QUICKSTART.md) 与 [budding_random 流程](reference/BUDDING_RANDOM_WALKTHROUGH.md)。

## 2. 共享划分与随机流

- 当前 `5k → 30k` 主协议共享划分位于 `experiments/budding_sampling/shared/pool100k_5k_30k_100plus100/seed_{42,123,1024}/`（包含 `protocol.json`、`*_split.npz`、`*_inputs.npz`）。
- 每池按 `90,000` 训练侧候选 / `5,000` 合成验证 / `5,000` 合成测试切分；所有同 seed 方法共用 `random_order[:5000]` 作为初始 5,000 条训练集，Track 1 候选池方法将余下 `85,000` 条切为 10 份互不相交的 `8,500` 分片（`disjoint_shard`）。
- 同一有效输入跨池出现时保持角色一致，不得在一池训练而在另一池评测；生成 seed 固定 42，实验主 seed（`42 / 123 / 1024`）派生独立的 split/initial/model/selection 随机流。

## 3. 编码、归一化与存储

- 参数逐维 Z-score，轨迹变量 `log1p` 后逐变量 Z-score，统计量严格仅由合成训练数据拟合（`real_mutants` 和测试集严禁参与）。
- 当前 `5k → 30k` 持续训练协议在初始 5,000 条样本上冻结归一化统计量；加载 checkpoint 必须恢复其保存的统计量。
- 物理参数与实际初值 `y_init` 保存为 `float64`，模型输入编码为 `float32`；`dataset.json` 为来源、哈希和有序行号引用，须通过 `data/dataset_archive.py` 读取。
- Track 2 现场生成轨迹按块写入 `data/chunks/block_*.npz`，每条样本仅写一次。

## 4. 生物与求解约束

- 未获明确授权，不得修改 Budding / Fission 的突变类型与分布、初值、ODE、事件触发与重置、参数顺序及表型标签；`data/` 根目录原始脚本受保护。
- 求解器采用 BDF（`rtol=1e-4, atol=1e-6`, `0–210 min`, `500` 均匀采样点），单样本 5 秒硬超时 / 并行池 35 秒无进度看门狗继续沿用生产政策。
