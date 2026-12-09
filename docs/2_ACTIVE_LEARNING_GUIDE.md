# 采样实验运行指南

## 1. 当前冻结主协议：`5k → 30k` 双轨统一持续采样（`protocol_5k_30k_100plus100`）

- **预算与时程**：`mutation` / `lhs` 分别在 `seed 42 / 123 / 1024` 共享初始 5,000 条样本；第 10 至 100 个 epoch 每 10 epoch 新增 2,500 条（共 10 轮，累计真值/ODE 访问严格 `<= 30,000`），满额后继续训练 100 epoch 至第 200 epoch。
- **优化器与归一化**：单一主 FNO 模型（`width=192, n_blocks=4, modes=24, batch_size=128`）、`rel_l2_safe` 损失、冻结初始 5k 归一化统计量、继承权重与 AdamW；WSD 学习率（10 epoch warmup `5e-5 → 5e-4`、90 epoch 恒定、100 epoch cosine 退火至 `1e-5`）；每 epoch 固定 `235` 步（总计 `47,000` 步）。主评测加载第 `101–200` epoch 合成验证最优 checkpoint。
- **零泄露底线**：选样、归一化与选模严禁接触 `real_mutants` 或 `synth_test` 标签。

### 双轨方法范围（详见 [采样基线权威出处清单](reference/SAMPLING_BASELINES_REFERENCE.md)）

- **Track 1（8 项候选池基线，`candidate_window='disjoint_shard'`，每轮 8,500 不相交分片）**：
  `random`、`power`、`lcmd_ll`、`vessal_penultimate`、`clustering_sensitivity`、`low_rank`、`lev_ll`（及输入版 `lev_input`）、`physics_pre_power`。
- **Track 2（4 项无池生成基线 + 本方法，`generation_mode='continuous'`，现场按需解 ODE）**：
  `breed`、`hggs_gf_mgs`、`oed_temporal`、`ogas_round` 与本方法 **`ours_compass`（COMPASS-Clean 8.5k）**。
- **本方法 `COMPASS-Clean 8.5k`（`utils/sampling/ours/compass/`）**：
  100% 纯黑箱（零解析 ODE 方程、零悬崖启发式、零 `lev_ll`、零生物硬编码、单模型 $M=1$），由三模块组成：① 零先验因果组合流形发现（`manifold.py`）；② 全量 2,891 对 0-ODE 二元与度限 $C_3$ 三角上位性挖掘 + 错题重组（每轮平均总前向 `7,855 < 8,500`）；③ 50% 无权流形骨干 + 50% 统一风险加权双空间分层设施选址（`controller.py` / `scoring.py` / `selection.py`）。

## 2. 启动入口与输出布局

从项目目录使用 `neuralop` 环境运行：

```bash
# 准备/预览/启动 30k 基线批量任务
/home/users/zsy/.conda/envs/neuralop/bin/python scripts/launch/run_common_rounds_gpu03.py --prepare
/home/users/zsy/.conda/envs/neuralop/bin/python scripts/launch/run_common_rounds_gpu03.py --dry-run

# 单项持续采样 CLI（含 ours_compass）
PYTHONPATH=/home/users/zsy/projects/budding_yeast_cell_cycle \
/home/users/zsy/.conda/envs/neuralop/bin/python -m budding_yeast_v2.utils.sampling.benchmark.cli continual \
  --protocol /home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/shared/pool100k_5k_30k_100plus100/seed_42 \
  --pool mutation --method ours_compass \
  --continual-config /home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/common_rounds_5k_30k_100plus100/schedule_compass_clean8500_w16.json \
  --output /home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/protocol_5k_30k_100plus100 \
  --device cuda:0 --plots
```

- **统一结果路径**（`utils/sampling/layout.py`）：
  `/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/protocol_5k_30k_100plus100/fno/<pool>/<method>_continual_rounds/<profile>/seed_<seed>/`
- **批次日志与状态**：`batches/common_rounds_5k_30k_100plus100/`。
- **每种子核心产物**：`config.json`、`completion.json`（含 `sources_unchanged` 与 ODE 计数）、`acquisitions.csv`（25,000 行选样账本）、`history.csv`、`performance.csv`、`loss.png`、`model/`、`eval/global_metrics_denorm.json`、`eval/per_mutant_metrics.csv`、`eval/per_synth_test_metrics.csv`、`data/chunks/`（生成轨迹按块仅写一次）。

## 3. 代码模块与执行守则

- **源码职责**：作者基线在 `utils/sampling/baseline/`，持续轮式运行器与连续域在 `utils/sampling/continual/`，本方法 COMPASS 在 `utils/sampling/ours/compass/`，旧在线工作流与 Fission 在役入口在 `utils/sampling/online/`（`utils/archive/` 已退役禁止导入）。
- **源码哈希保护**：正式训练运行期间严禁修改 `utils/sampling/`、`data/`、`models/`、`train.py`、`eval.py` 下任何 Python 代码；须在 `tmux` 会话中启动长跑，遵守授权 GPU 编号（GPU 4–7 为独占卡禁止多进程共享）与内存/IO 并发守卫（`SAMPLING_IO_CONCURRENCY=2`、`SAMPLING_MIN_AVAILABLE_GIB=120`、`OMP_NUM_THREADS=1`）。
- 历史 10k 协议（R01–R31）与废弃中间方案完整脉络见 [研究主记录](research/journal.md)。
