# 采样实验运行指南

当前优先开展采样算法创新，沿用 LHS51 与 FNO-192。[跨架构采样兼容性审计与待办](../operators/GUIDE.md#sampling)已记录，暂缓实施。

## 1. 当前冻结主协议：`5k → 30k` 双轨统一持续采样（`protocol_5k_30k_100plus100`）

- **预算与时程**：`mutation` / `lhs` 分别在 `seed 42 / 123 / 1024` 共享初始 5,000 条样本；第 10 至 100 个 epoch 每 10 epoch 新增 2,500 条（共 10 轮，主表唯一成功标签数上限为 30,000，实际求解尝试另报），满额后继续训练 100 epoch 至第 200 epoch。
- **优化器与归一化**：单一主 FNO 模型（`width=192, n_blocks=4, modes=24, batch_size=128`）、`rel_l2_safe` 损失、冻结初始 5k 归一化统计量、继承权重与 AdamW；WSD 学习率（10 epoch warmup `5e-5 → 5e-4`、90 epoch 恒定、100 epoch cosine 退火至 `1e-5`）；每 epoch 固定 `235` 步（总计 `47,000` 步）。主评测加载第 `101–200` epoch 合成验证最优 checkpoint。
- **零泄露底线**：选样、归一化与选模严禁接触 `real_mutants` 或 `synth_test` 标签。

- 输入隔离采用 ODE 有效输入与归一化前 float32 参数及初值两种检查。真实参考全局排除，同 seed 两域留出共同保护。合成近重复仅审计。历史 COMPASS 三个 seed 有验证和测试重合，不进入正式对比。详见[审计与处置](SAMPLING_DOMAIN_AUDIT.md#31-加入模型输入判重后的复核)。
- 在仓库根目录、父目录已加入 PYTHONPATH 时，运行 `python scripts/maintenance/audit_sampling_overlap.py` 可从标准输出获取当前 5k 到 30k 协议的逐行 JSON。只读取输入和清单，不启动训练或求解。

### R59 生成式 TV 消融

`PYTHONPATH="$PWD/.." python scripts/launch/plan_compass_lite.py --r59` 输出三个预检命令。对照 R58，仅将组内评分替换为 TV，匹配失败回退、参考前向和反馈生成不变。详见 [R59](research/journal.md#r59)。

### R58 反馈生成

在仓库根目录执行 `PYTHONPATH="$PWD/.." python scripts/launch/plan_compass_lite.py --r58` 检查三个 seed 的冻结协议并输出 dry-run 命令。仅用于 Ours 的 Mutation 域。设计及验收见 [R58 记录](research/journal.md#r58)。

### R57 池选
[实验设计与诊断](research/handoff/R57_report.md)。执行 `PYTHONPATH="$PWD/.." python scripts/launch/plan_compass_lite.py --r57` 检查三个 seed 的九项配置。仅打印计划和 dry-run 命令。省略该选项仍为 R56。

### R56 COMPASS-Lite

[四组实验与验证边界](research/handoff/R56_report.md)。仅用于 Ours 的 Mutation 实验。仓库根目录执行下列命令会检查三组冻结划分并打印 12 项计划及配置检查命令，不启动训练。结果按方法和 seed 分开保存在 `protocol_5k_30k_100plus100_lhs51/fno/mutation/` 下。

```bash
PYTHONPATH="$PWD/.." python scripts/launch/plan_compass_lite.py
```

### R53 固定参考集设计

[方法与验证](research/handoff/R53_report.md)。仅用于 Ours 的 Mutation 同域比较。下列命令只检查 CLI 配置，等权消融将方法名改为 `ours_reference_uniform`。完整训练尚未启动。

```bash
R=/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling
PYTHONPATH="$PWD/.." python -m budding_yeast_v2.utils.sampling.benchmark.cli continual \
  --pool mutation --method ours_reference_design \
  --protocol "$R/shared/pool100k_5k_30k_100plus100_lhs51/seed_42" \
  --continual-config "$R/batches/common_rounds_5k_30k_100plus100_lhs10_lhs51/schedule.json" \
  --output "$R/protocol_5k_30k_100plus100_lhs51" --dry-run
```

### LHS-Matched-51 正式划分与队列

三个 seed 已冻结，目录为 `shared/pool100k_5k_30k_100plus100_lhs51`。在原启动命令前设置 `BUDDING_LHS51=1` 选择独立的新协议、配置、计划和结果目录。未设置时仍指向旧宽域。已完成 prepare，可用 `BUDDING_LHS51=1 python -m budding_yeast_v2.scripts.launch.run_common_rounds_gpu03 --dry-run` 预览。复查输入使用 `python scripts/maintenance/audit_sampling_overlap.py --lhs51`。冻结脚本 `scripts/launch/prepare_lhs51.py` 仅用于首次创建，拒绝覆盖。

### LHS-Matched-51 单库生成

从仓库目录执行 `POOL_WORKERS=10 nice -n 8 bash scripts/launch/prepare_budding_offline_pools.sh lhs51`。该模式只生成新库，使用 seed 42 和原版混合边际配置。主设计 100k，后续备用设计每块 20k。原有双库命令保持不变。已运行时请勿重复启动，若中断可在同一代码和配置下用相同命令续跑。

输出位于 `$DATA_DIR/offline_pools/lhs_matched_51_100000_seed42/`，同级同名 `.log` 记录运行进度。先核对 `completion.json`，再查看 `validation/audit.json` 和 `validation/numerical_qc.json`。审计标记需要复核，脚本不会擅自裁剪或替换轨迹。完成验收前保留旧协议与数据库引用。

### 当前方法范围

- 池选 6 项共用 `disjoint_shard`，每轮从 8,500 个互不重叠的候选中选择 2,500 个。入口为 `random`、`topk`、`power`、`lcmd_ll`、`lev_ll`、`ntk_minvar_ll`。
- 无池生成 3 项使用 `generation_mode=continuous`，入口为 `random_generate`、`breed`、`ogas_round`。
- `hggs_full_z` 单列 35k 查询专项，GF 筛选后 5k 的 ID 可与共享初始集不同。见第 4 节。
- 详见[正式名单与年份](BASELINES.md)及[采样域审计](SAMPLING_DOMAIN_AUDIT.md)。当前队列使用 `BUDDING_LHS51=1` 选择 LHS51。旧宽域队列的 `--pool lhs` 指 141 列 LHS-Matched，详见[历史方案](SAMPLING_DOMAIN_AUDIT.md#domain)。

## 2. 启动入口与输出布局

[批量入口](../../scripts/launch/run_common_rounds_gpu03.py) 读取已有 141 列 LHS-Matched 数据库和三个 seed 的冻结划分，调度上面十个方法，共 30 项。2026-12-26 已生成[批量计划](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/common_rounds_5k_30k_100plus100_lhs10/plan.json)。首批 seed 42 的 Random、NTK-MinVar-LL、OGAS 和 HGGS-Full-Z 已完成，原训练配置留存，补评结果另记来源。

在 budding_yeast_v2 根目录准备和检查计划。以下命令不训练、不调用 ODE。

```bash
PYTHON=/home/users/zsy/.conda/envs/neuralop/bin/python
"$PYTHON" scripts/launch/run_common_rounds_gpu03.py --prepare
"$PYTHON" scripts/launch/run_common_rounds_gpu03.py --dry-run
```

训练时使用同一入口的 `--run`。默认候选卡为 0、1、2、3，授权范围更小时用 `--gpus` 限定物理卡号。仅使用 0 至 3 范围内的共享卡，子进程内部可见设备为 cuda:0。NTK-MinVar 至少需要 24 GiB 空闲显存才能排入，且本队列不会向同卡再分配任务。该门槛是调度余量，不能保证运行峰值。其他任务至少需要 10,000 MiB 空闲显存。结束后用 `--verify` 核对 30 项产物。历史 Mutation 任务通过独立 continual CLI 访问，旧批次计划和日志保留。

**共享输入** 位于 [shared/pool100k_5k_30k_100plus100](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/shared/pool100k_5k_30k_100plus100/)。三个 seed 各有 protocol.json、两域的 *_inputs.npz 与 *_split.npz。协议记录原库引用、指纹和真实测试参考。输入文件含参数、初值、ID 等，部分与旧协议硬链接，请勿原地覆盖。每域 90k 候选包括初始 5k，剩余 85k 分为十片。验证和测试各留出 5k。完整轨迹在 offline_pools，模型和结果分开保存。

**共享服务器调度**

- 本队列硬上限为 12 项，每卡默认最多 3 项，NTK-MinVar 在本队列内单独占卡。四种在线 ODE 任务合计最多 5 项，每项默认 2 个求解进程。两次派发至少间隔 25 秒。准备和运行使用同一把文件锁。若系统支持，子进程降低 CPU 和磁盘调度优先级。
- 运行时可在本批次目录原子替换 `runtime.json`，例如 `{"total":12,"ode":4,"per_gpu":{"0":5,"1":3,"2":3,"3":4}}`。总数上限为 12，在线生成上限为 5，单卡配置只适用于启动命令已授权的卡。每次准备派发时重读，调低限额不终止在跑任务，`total=0` 暂停派发。缺项沿用默认值，非法配置暂停派发并写入等待原因。子进程使用同一组 12 个实验槽，改变队列限额无需改动已有训练进程。
- 候选卡先满足显存与并发限制，再按本队列进程数加 GPU 利用率百分数除以 40 的值从低到高排序，同分优先剩余显存多的卡。派发前检查实验目录锁，已被占用的任务留在队列，释放后核验完成标记。不要再为同一批次建立补充派发队列。
- `queue_status.json` 中 running 统计已启动进程，`phase` 根据训练日志估计加载、等待、训练、采样和评测阶段，可能滞后。批次 `results.csv` 仅为验收通过的任务填写三个公共测试集的 NRMSE，每次状态变化或约 20 秒更新一次。最终应按同一冻结环境和训练配置验收。
- 派发前检查可用内存至少 100 GiB、批次盘剩余至少 20 GiB、一分钟负载除以可见 CPU 数不超过 3.5。调度器取消额外 CPU、内存和 I/O 的 PSI some 门槛。探测异常或余量不足时 queue.log 记录 WAIT。受锁保护的数据加载并发 2，评分并发 3，常用 BLAS 和 OpenMP 各 2 线程。子进程在获取资源槽时保留 I/O full 压力检查。
- [运行守卫](../../utils/experiments/memory_guard.py) 默认每 5 秒记录进程树、可用内存、磁盘及压力到 resources.jsonl。运行时可用内存低于 100 GiB、持续严重 I/O 堵塞或守卫异常可终止本批登记的进程组。I/O 使用 disk_correlated 策略，内存使用 available 策略。仅完成模拟调度，未做 12 项满载压测。恢复前先检查资源和日志，注意[复核报告](BASELINE_REVIEW.md#audit)记录的同目录跳过和恢复计数限制。

- **统一结果路径**（`utils/sampling/layout.py`）：
  `/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/protocol_5k_30k_100plus100/fno/<pool>/<method>_continual_rounds/<profile>/seed_<seed>/`
- **本批日志与状态** 在 `batches/common_rounds_5k_30k_100plus100_lhs10/`。
- **每种子核心产物**：`config.json`、`completion.json`（含 `sources_unchanged` 与 ODE 计数）、`acquisitions.csv`（25,000 行选样账本）、`history.csv`、`performance.csv`、`loss.png`、`model/`、`eval/global_metrics_denorm.json`、`eval/per_mutant_metrics.csv`、`eval/per_synth_test_metrics.csv`、`data/chunks/`（生成轨迹按块仅写一次）。

### 结果读取和旧模型重评

[汇总器](../../utils/sampling/benchmark/reports.py) 按测试队列写入 `performance.csv`。原有列后新增 NMSE、NRMSE、NMAE、NMaxE、valid_channel_r2 和样本 NRMSE 的 mean、median、p90、p95、worst_10pct_mean、max、std。全局 NRMSE 等于全局 NMSE 的平方根。逐样本分位数以各样本 NRMSE 计算。通道尺度来自对应测试集真值，只用于评测。缺失值留空。

2026-12-26 已将[已有重评结果](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/reeval_30k_mutation_7cdcc17_20261225/README.md)补入原实验目录。6 个 30k 主模型更新 performance.csv、eval/ 中的全局 JSON 和两个逐样本 CSV、completion.json 的 stream_metrics 与产物哈希。两个 10k 损失对照另更新 probe_summary.json，并补建缺失的汇总和合成逐样本 CSV。仅补充 mutation_test 和 real_mutants。原有指标、历史跨域行、验证数据、权重与训练日志均保留。新增列来自 CPU 重评，旧列来自原运行，精度差异见重评报告。[写回清单](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/metric_writeback_20261226/manifest.json) 记录相对路径与新旧哈希，原文件在同级 originals/ 按结果根相对路径备份。

## 3. 代码模块与执行守则

- **源码职责**：作者基线在 `utils/sampling/baseline/`，持续轮式运行器与连续域在 `utils/sampling/continual/`，本方法 COMPASS 在 `utils/sampling/ours/compass/`，旧在线工作流与 Fission 在役入口在 `utils/sampling/online/`（`utils/archive/` 已退役禁止导入）。
- **源码哈希保护**：正式训练运行期间严禁修改 `utils/sampling/`、`data/`、`models/`、`train.py`、`eval.py` 下任何 Python 代码；须在 `tmux` 会话中启动长跑，遵守授权 GPU 编号（GPU 4–7 为独占卡禁止多进程共享）与内存/IO 并发守卫（`SAMPLING_IO_CONCURRENCY=2`、`SAMPLING_MIN_AVAILABLE_GIB=100`、`OMP_NUM_THREADS=2`）。
- 历史 10k 协议（R01–R31）与废弃中间方案完整脉络见 [研究主记录](research/journal.md)。

## 4. HGGS 完整机制专项与 NTK 资源验证

连续训练和正式队列默认 `test_scope=both`。每个模型最终评测固定 126 株 real_mutants，以及同一 seed 的 mutation_test 和 lhs_test 各 5,000 条。两域的验证与测试输入继续禁止进入生成。训练期合成监控与选模仍仅使用来源域的相应队列，测试指标不参与选模。显式 `source` 仅供复查旧行为。

输入编码及输出解码使用模型自身冻结的训练统计。每个测试集在物理尺度上按全体样本与时间步计算各通道标准差，近常数通道回退到 RMS，再回退到 1。按同一测试集、同一 seed 配对比较，分别报告三个队列，不计算合并总分。跨 seed 汇总以各次结果为单位，测试划分有重叠。

`performance.csv` 和 `completion.json` 按域名保存三组结果。`eval/global_metrics_denorm.json` 中 `synth_test` 指来源域，`cross_pool_test` 指另一合成域，以 `source` 区分。逐样本 CSV 仍对应来源域与真实突变体。首批四项补评保留原 `config.json`，`cross_test_backfill` 记录所用权重及划分摘要。仅完整补评且通过来源校验的旧结果允许跳过，未完成任务不适用。

专项首选 `hggs_full_z`，用训练侧 10k 粗池标准化 GF 距离。原始距离对照使用 `hggs_full`，两者断点独立。两版都要求冻结 LHS 配置和 continuous 模式。以下命令在项目父目录检查时程，不会训练或求解 ODE。

```bash
export PYTHONPATH="$PWD"
PYTHON=/home/users/zsy/.conda/envs/neuralop/bin/python
DATA=/home/users/zsy/mydata/budding_yeast
RUNS="$DATA/experiments/budding_sampling"
"$PYTHON" -m budding_yeast_v2.utils.sampling.benchmark.cli continual \
  --protocol "$RUNS/shared/pool100k_5k_30k_100plus100/seed_42" \
  --pool lhs --method hggs_full_z \
  --lhs-config "$DATA/offline_pools/lhs_matched_100000_seed42/lhs_specification.json" \
  --continual-config "$RUNS/batches/common_rounds_5k_30k_100plus100_lhs10/schedule.json" \
  --output "$RUNS/protocol_5k_30k_100plus100" --plots --dry-run
```

- GF 从训练侧查询 10k 个唯一标签，包含共享 5k。冻结统计来自这 5k。粗池、保留 ID 与六个辅助阶段记录写入 `data/hggs_full_gf.json`。主训练的 `initial_dataset.json` 引用 GF 保留的 5k，其 ID 通过 2k 边界筛选与 5×600 残差补选确定。MGS 的 `acquisitions.csv` 记录 25k 个新增成功输入，每轮 A/D 成功配额 1,500/1,000。预期 `unique_labels_accessed=35000`、`unique_training_inputs=30000`、`gf_optimizer_steps=14100`、`optimizer_steps=47000`。重试成本另见 `generation_costs`。
- 本批包含 hggs_full_z。上面的 continual 命令用于单项检查。
- `hggs_gf_mgs` 与 `hggs_mgs` 的历史目录、方法名和运行语义保持不变。新入口按专用预算验收，不能复用它们的断点。
- `ntk_minvar_ll` 使用同一时程和分片配置。独立资源探针为 `scripts/analysis/profile_ntk_minvar.py`，必须显式传入设备。该探针只执行随机初始化 FNO 前向与选样。默认形状对应最后一轮，输出 JSON 行，记录耗时、峰值 RSS、PyTorch 显存和所选索引摘要。仅在已分配的设备上运行。小规模 CPU 自检可用 `"$PYTHON" budding_yeast_v2/scripts/analysis/profile_ntk_minvar.py --device cpu --anchors 5 --candidates 11 --budget 6`。

## 5. 连续模式的反馈验收

正式批次的 Breed 和 OGAS 共用 [主实验配置](../../scripts/launch/common_rounds_30k.py) 的 `CONFIG.loss`，目前为 `rel_l2_safe`。更换损失后用新配置重新准备协议，复用冻结划分。两者在主模型训练前向时调用同一个损失对象的 `criterion.per_sample(pred, target)`，取批次加权和聚合前的逐轨迹损失。新增损失须支持每条轨迹一个非负有限值，否则报错。每轮 `feedback_loss` 必须与协议 `config.loss` 一致。旧 nRMSE 反馈文件不能接续新实验。验证与测试数据不进入反馈。

- `ogas_round` 在 `generation_mode=continuous` 时沿用训练前向结果。检查各采样轮的 `selection.diagnostics`。标准时程应有 `feedback_source=training_batch_loss`、`feedback_batches=2350`、`feedback_draws=300800`、`feedback_rows=6000`。每轮 100 次辅助更新从第 24 批分散到第 2,350 批，核对 `update_batches`、`ddpm_updates` 与 `discriminator_updates`。轮末仅生成，后 100 ep 不采集反馈。旧 projected 模式不适用。
- `breed` 沿用 OGAS 的 Melissa 亲代窗口与变异规则，在每轮 `selection.diagnostics` 记录 `feedback_source=training_batch_delta_loss`、2,350 批、300,800 次曝光。`feedback_unique_rows` 应等于当轮训练集大小，`feedback_rows=450` 表示最近访问的不同亲代行数。每个训练批次计算正向标准化偏差，按稳定训练行号累计跨轮均值。在 `generation_costs` 记录 `breed_parent_attempts`、`breed_oob_retries` 和 `breed_parent_redraws`，均发生在 ODE 请求之前。亲代协方差、生成器历史和阶段反馈随断点保留。请勿混用旧实现的断点。

### 正式批次的恢复与结果检查

[批量入口](../../scripts/launch/run_common_rounds_gpu03.py) 在续跑前调用 [check_identity](../../scripts/launch/round_evidence.py)，核对当前训练、采样、生成源码摘要、时程、方法、seed、LHS 配置、共享划分和输入文件。训练器还会逐项比较完整运行配置。跳过已完成任务、子任务结束和 `--verify` 均调用 [verify_result](../../scripts/launch/common_rounds_30k.py)。旧版本、缺少来源证据或对账失败的目录不能作为本批已完成结果，保留原目录供核查。

- 核对初始和最终快照、有效参数与初值签名、标签账本。常规方法须有 30,000 个唯一标签。HGGS-Full-Z 单列 35,000 个标签和 30,000 个训练输入。
- 逐轮回查池选来源行是否属于冻结的 8,500 行分片。生成方法逐块核对请求 ID、参数覆盖值、成功和失败、求解器重试、入库来源与训练行。每轮按成功入库数验收 Breed、OGAS 和 HGGS 的配额。
- 未配对的请求或重复提案 ID 均不通过验收。进程在日志和状态提交之间被中断时，须核查差异，不能凭最终数据条数推定实际开销。该检查不会自动补写缺失的求解记录。

### 生成式基线的 LHS 口径

`--pool lhs` 指定初始化来源、混合边际映射、约束和验证测试参考。共享 5k 是从 100k LHS-Matched 池中取出的子集，未单独对这 5k 做拉丁分层。新增 25k 全部由各方法分十轮在线提案，无须查找最近的池样本。

| 方法 | 主模型初始数据 | 后续 25k 的提案机制 |
|---|---|---|
| Random-Generate | 共享 5k | 在自由分位坐标独立随机抽样，使用混合边际逆变换 |
| Breed-Round | 共享 5k | 在分位坐标按亲代适应度和方差变异，另有随机探索 |
| OGAS-Loss-Round | 共享 5k | 按训练批次反馈学习提案分布，另有随机探索 |
| HGGS-Full-Z | 10k 粗池经 GF 保留 5k | MGS 在物理参数空间按亲代区间插值，再按已有映射处理离散值和耦合 |

Breed 与 OGAS 的随机探索和 Random-Generate 使用同一[随机提案接口](../../utils/sampling/continual/continuous_domain.py#L134)。引导生成可以改变边际和联合分布。HGGS 的 [MGS 接口](../../utils/sampling/continual/hggs_full.py#L121) 保持原有映射，某些二值坐标在双亲不同时会偏向较低值。上述生成过程没有对新增批次做 LHS 分层。统一参考分布下比较最终预测性能，池选以 Random-Pool 为对照，生成以 Random-Generate 为对照，HGGS 另列查询和辅助训练成本。
