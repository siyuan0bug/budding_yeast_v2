# 采样实验运行指南

统一轮式协议的 WSD 预热共 10 个 epoch，第 1 个使用 5e-5，第 10 个达到 5e-4。旧 Power 运行使用从零开始的预热，复用结果时需标明版本。


## 30k 三种子主表（严格 30k-ODE 零未选真值双轨协议）

从项目目录用 neuralop 环境运行 `scripts/launch/run_common_rounds_gpu03.py`。参数 `--prepare` 生成和核对三个冻结协议、时程及精选 12 方法任务清单（默认 `mutation` 域 × 3 seeds = 36 项，可用 `--pools mutation lhs` 扩展到 `lhs`），`--dry-run` 打印命令，`--run` 启动正式训练，`--verify` 验收全批结果。GPU 0–3 每卡至多 4 个并发任务（共 16 槽位，子进程独立绑定单卡），加载 IO 槽 2 个，评分槽 3 个，同时至多 5 个 ODE 任务（每任务 2 个 ODE worker）。

mutation、lhs 分别使用 seed 42、123、1024 的同一来源划分。每个 seed 和池取训练侧 `random_order` 前 5,000 个 ID 供所有方法共用；第 10 至 100 个 epoch 每十个 epoch 交付 2,500 个名额，共十轮，累计真值/ODE 访问严格 `<= 30,000`（选样阶段严禁读取任何未入选样本真轨迹）。归一化在初始 5k 冻结，继承主模型和 AdamW。每 epoch 固定 235 步，满额前后各 23,500 步（总计 47,000 步；代码同时支持 `step_mode='natural'` 可选开关）。主成绩用第 101–200 个 epoch 中合成验证损失最优的单模型。

- **Track 1（8 个主队列池选 AL，零新增轨迹磁盘；另保留 `topk`/`coreset_ll`/`max_dist_pred`/`bait_ll` 于代码库）**：`random`、`power`、`lcmd_ll`、`vessal_penultimate`、`physics_pre_power`、`low_rank`、`clustering_sensitivity`、`lev_input`。按各 seed 冻结的 `random_order[5000:]` 切为 10 份互不相交的 8,500 分片（`candidate_window='disjoint_shard'`，遵循 OGAS NeurIPS 2026 §5.2 在线批采范式；`candidate_window='persistent'` 保留作 85k 持久池消融开关）。`clustering_sensitivity` 与 `low_rank` 每轮取 500 个代表/地标（占当轮 2,500 名额的 20%）直接编入当轮训练集并从余下 8,000 抽剩余 2,000 名额，零浪费 ODE。
- **Track 2（4 个无池连续生成 AL，现场按需解 ODE）**：`ogas_round`、`hggs_gf_mgs`（严格遵循原论文 50/50 划分：前 5 轮每轮随最新 FNO 预测轨迹重算无真值代理边界梯度 GF + 后 5 轮无池连续 MGS）、`oed_temporal`（每轮 8,500 零成本 UCB 搜索后仅对 Top-2,500 解 ODE）、`breed`（Dymchenko 2024 / OGAS App. B.5 高误差高斯混合变异）。`generation_mode='continuous'` 在 `lhs` 上使用潜空间 `[0,1]^141`（保留 2 对耦合坐标）经 `mixture_ppf` 精确解码，在 `mutation` 上使用由共享初始 5k 确定的 51 维活跃参数盒并由 `prepare_initial_conditions` 推导一致初值，全程零随机库投影。
- **离线监督数据选择对照（已移出主表队列，代码保留）**：`peaks_regression`、`eracs_regression`（强依赖读取未选候选真轨迹，保留在代码库中供附录对照）。

队列及预检放在 `batches/common_rounds_5k_30k_100plus100/`。正式结果根是 `protocol_5k_30k_100plus100/fno/<pool>/<method>_continual_rounds/<profile>/seed_<seed>/`，以上均相对于 experiments/budding_sampling。新运行在 seed 目录保存 train.log、loss.png、history.csv、performance.csv 和 completion.json。eval/ 直接保存逐样本 CSV、分域指标及 126 张 real 预测图。model/ 保存末段验证最优与末次主模型，集成方法另存各辅助成员正式模型及 eval_ensemble/。data/ 保存初始和最终快照、标签访问与方法诊断，生成轨迹按块仅写一次。_state/ 用于恢复，正式产物写入并登记哈希后清理。旧运行沿用原目录。

acquisitions.csv 每个追加名额一行，共 25,000 行。round 与 slot 从 1 开始，slot 包括初始名额，首个追加位置为 5,001。training_row 是最终来源数据集中的零基行号。池选记录 source 池名和 source_row 原池行号（池身份见 data/initial_dataset.json）；生成记录 source 相对块路径和 source_row 块内行号。HGGS 另记 GF/MGS 阶段。有放回抽取保留每次的 slot_factor，最终快照按唯一行合并为实际训练权重。轮次摘要、选模和产物哈希见 completion.json。

## R31 历史 10k 共同增量基准

从本工作树运行 `bash run_sampling_budding.sh continual`。例如以下命令检查 mutation 池的 Low-Rank 配置。正式入口还会读取并校验冻结协议与数据源。

```bash
protocol=/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/shared/pool100k_rel_l2_safe/seed_42/configurations/w192_n4_m24_b128_lr0.0005_rel_l2_safe_e100-100-100-100-200
bash run_sampling_budding.sh continual --protocol "$protocol" --pool mutation --method low_rank --dry-run
```

下述 10k 时程对应历史运行；当前三种子批量入口使用上节的 30k 时程。

同一池和 seed 的方法共用 2,000 个初始 ID、主模型初始化、归一化、验证集和训练时钟。每 948 步调用一次采样器，交付 800 个训练名额后统一可见。十轮后使用全部 10,000 个名额训练 6,320 步。主 FNO 使用 batch 128，累计 15,800 步。输出到 `<method>_continual_rounds`。生成式方法在 LHS 池上另传冻结的 `--lhs-config`。常规池选沿用原方法 ID，其他共同协议入口如下。

| 采样器 | 轮界行为 |
|---|---|
| `lev_input` | 固定输入特征，沿用分块 Gram 更新和已选状态，每次交出接下来 800 个唯一 ID。 |
| `low_rank` | 在主 FNO 最后隐藏层的投影特征上按 leverage 选 20% 地标，以 RBF 核岭回归估计候选轨迹训练损失，有放回抽 800 次，按各次抽中时的概率计权。 |
| `clustering_sensitivity` | 公共 2,000 条用于初训并保留。首轮在主 FNO 最后隐藏层的投影特征上聚类，用代表轨迹的逐样本训练损失和平方距离确定敏感度分布。每轮纳入 200 个代表，并从其余候选依固定分布有放回抽 600 次。 |
| `peaks_regression` | 用上一阶段全体训练样本的最后隐藏特征均值作原型，以当前逐轨迹训练损失乘以候选特征与原型的内积评分，按滚动分位数接受，记录实际扫描量。 |
| `eracs_regression` | 用当前梯度和非负 OMP 增量追加。原生 ERACS 的变异系数触发和固定容量重选由 `dynamic` 入口保留。 |
| `hggs_gf_mgs` | 正式主表。前两轮按归一化近邻边界评分，随后三轮按轮末主 FNO 的逐轨迹训练 loss 追加粗池样本，后五轮用 MGS 生成。每轮 800；GF 无独立 pilot。 |
| `hggs_mgs` | MGS-only 消融。 从公共初始集开始，用上一阶段残差执行 MGS 的交叉与变异。完整 GF 筛选加 MGS 的实验由 `generate --method hggs_projected` 保留。 |
| `ogas_round` | DDPM 宽度 1,024 沿用作者配置；每个轮界各做 100 次 DDPM 和判别器更新是本课题的辅助训练预算。作者的 nn_updates=100 用于检查重采样触发时机。用已有轨迹训练，在合法候选上投影，按混合比例同步供给 DDPM 和随机提案。作者的异步训练时钟在此改为共同轮界。 |
| `oed_temporal`、`random_generate` | 在同一合法生成域按后验评分或随机提出参数。OED 仅在下一轮开始时吸收上一轮观测。 |

每轮新求解的轨迹整批加入训练。批内去重、分位数缓存和多样性选择仍可以使用候选输入及已计算的选择分数。授权读取训练侧候选真值的选择器通过标签账本记录访问。每个有放回抽取名额保留原始 ID 与贡献，最终快照将同一行的贡献合并，`performance.csv` 同列名额、唯一训练轨迹数、主模型更新数。主评测加载 `stream/model.ckpt`（第 121–200 epoch 的合成验证最优），全局验证最优保存于 `stream/global_best.ckpt`，最终权重保存于 `stream/last_weights.ckpt`。辅助成员及 DDPM 开销见 `_state/completion.json`。默认一次连续训练到终点。

R19突变对照试训：`scripts/launch/run_contrast_coldstart.py --directory <外部批次目录> --dry-run`预览准备、四组真实冷启动和汇总。它是2256条/100epoch的单轮研究试训，不在正式suite注册、不与完整五轮结果混排；复用公共训练loss、逐训练集归一化及合成验证best。新探针在全部选择锁定后评测，不读real/test或旧保留审计。设计见[研究记录](research/journal.md)。默认只用已授权0—3卡、每卡一项、全局最多两项、加载I/O并发1。

响应缺失生成原型：`scripts/analysis/probe_background_transfer.py --score-kind response_omission`仅为学习收益诊断，未加入正式suite。使用三个已人工核对的独立标量机制、合法模块替换和同生成器/同机制预算随机对照；公共训练loss不变，诊断冻结统计、固定400步。主收益检查排除三个打分通道，避免将解析通道自身收益冒充耦合变量泛化。设计和停止条件见[研究记录R16](research/journal.md)；默认`integral_defect`保留原探针行为，不能混用或覆盖旧结果。

## 当前入口和输出

```bash
bash run_sampling_budding.sh extensions --suite all \
  --directory /home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/preview \
  --dry-run
```

该预览列出选定八类baseline和三类ours的23项适用池/流程组合；去掉dry-run才会启动。已有不同身份的结果不得覆盖。
无参数运行默认是固定池batch，不是全部23项。run、dynamic、generate分别调用独立流程。
统一路径由`utils/sampling/layout.py`生成：`experiments/budding_sampling/<model>/<pool>/<method>/<profile>/seed_<主seed>`。
`batches`为队列与维护审计，`shared`为共同数据协议，`summary`为跨实验汇总；模型目录才保存权重、loss、预测图与eval。

## 多seed与ensemble执行

`scripts/launch/run_multiseed_sampling.py`使用既有pool为多个实验主seed建立共享协议，分seed调用同一有界队列；每个seed内部共享划分/初始集。
显式启用`SAMPLING_ENSEMBLE_PARALLEL=1`时，普通固定池ensemble的主成员和辅助成员在独立spawn进程训练，复用同一训练快照和验证集，随机流独立；辅助日志在各成员目录。
多seed调度器支持`--jobs 1..4`、`--io-concurrency 1..4`；当前默认4项、I/O并发2，仅使用GPU0，保留系统约100GiB可用内存准入与运行保护。`--adopt-first-queue`通过已校验的交接凭据保留首个seed的在跑任务；交接时旧/新任务各自保留资源锁域，首个seed两域各1个加载槽，总计最多2个，后续seed统一2个加载槽。
GPU4～7禁止多进程ensemble。执行并行度不改变成员数量、训练epoch、损失或采样公式；正式启动后禁止热改sources范围内代码。

## 方法与运行库

- 作者baseline独立实现在`utils/sampling/baseline/`，项目方法在`ours/`。
- 完整池协议/普通多轮流程在`benchmark/`；原生持续选样在`dynamic/`；合法新输入生成在`generation/`。
- 共同接口是SamplingContext/SamplingResult、LabelOracle及公共训练/评测服务；算法不直接管理第二套训练循环。
- 必须区分未选真值不可见的AL与可读训练侧真值的数据选择。都不能读取测试/real真值选样。
- 生成式算法只复用现有合法参数、mutation、初值与ODE规则，不修改生物域；全部尝试/成功/历史曝光分别计费。

## 在线流程和归档

仍服务旧参数池工作流及Fission的在役实现位于`utils/sampling/online/`。
`utils/archive/online/`保留原始快照但不再作为生产依赖，当前入口和兼容映射指向在役实现。
Fission入口仍是其原在线流程；完整池新CLI的跨系统支持不能仅由改名推断。

## 原型与结果边界

Sensitivity、Transport、Closure已有Budding初步实验，不代表稳定优于baseline。
固定池Closure仅8/8000条新增端点来自完整四角，不能把其badcase收益归因于四角机制。
HGGS旧流程标为hggs_legacy；持续训练修正版本须单独正式运行，不可复用旧成绩。
Low-Rank 地标损失插值、PEAKS回归评分、PRE事件屏蔽及OGAS合法投影均需披露任务适配。
详见[现有原型与局限](history/OURS_IMPLEMENTATION_AND_PORTABILITY_2026-11-19.md)、[HGGS修正](history/HGGS_CONTINUOUS_FIX_2026-11-19.md)。

三种非四角反馈生成原型使用显式`--suite adaptive`，不改变旧suite默认任务；方法、实际实现限制和命令见[反馈生成原型](reference/ADAPTIVE_MUTATION_GENERATION.md)。

Response V2与同路径随机对照使用`--suite response_v2`，与旧`adaptive`三方法分开。未知误差不再赋固定高分，即时使用已查询支撑，并记录共享训练Relative诊断。见[Response路径V2](reference/RESPONSE_PATHS_V2.md)。

跨背景干预迁移暂只提供独立的实际学习收益探针，不加入正式suite。使用训练侧保留探针、同checkpoint及同更新预算比较评分/随机生成，见[跨背景学习收益验证](reference/BACKGROUND_TRANSFER_PROBE.md)。

“随机／真实高误差／反馈试训选批”机制诊断只访问训练侧已仿真数据，区分找准错误与实际训练收益；反馈和最终检查背景独立。另提供随机1万/3万数据量参考、近似等更新次数控制及近零通道分解，见[采样机制诊断协议](reference/SAMPLING_UTILITY_DIAGNOSTIC.md)。这些不是生产采样算法或同预算AL成绩。

条件机制覆盖、组合迁移及生成式缺口补充的三seed研究协议见[条件动力学选择对照](reference/CONDITIONAL_DYNAMICS_STUDY.md)。七组都使用最终1万条、近似47k次更新，池选择与生成的信息访问/额外pilot和ODE成本分别记录；一次性选择协议不与历史五轮榜单混排。

后续[干预阶数分布校准检验](reference/INTERVENTION_ORDER_CALIBRATION.md)只比较三个固定quota控制，先用seed42反馈筛选，有阳性信号才确认123/1024并开放独立审计；最多7个最终模型。阴性即停止，不用real调比例，不把改变L配额本身称为新算法。

配额筛选之后的统计来源控制只补跑seed42随机/低阶优先两项，沿用原有训练ID和47005步预算，公共初始2000条拟合统计；不开放独立审计/test/real，也不新增采样算法。入口`python scripts/launch/run_normalization_control.py --directory <外部批次目录>`，支持`--dry-run`。设计及归因边界见[干预阶数控制](reference/INTERVENTION_ORDER_CALIBRATION.md)。

DMCED统一采样与合法查询合成（R21）：实现在`utils/sampling/ours/dmced/`，使用`bash run_sampling_budding.sh extensions --suite dmced --seeds 42 123 1024`调度三方法（Track A 固定池`ours_dmced_pool`、支柱1消融`ours_dmced_power`、Track C 池外合法合成`ours_dmced_synth`）×三seed，沿用冻结五轮协议（2k→10k、100/100/100/100/200 epoch、2成员集成，评测仅用主成员0）。`ours_dmced_synth`仅使用原生1,159合法模块组合、原生强度/初值/碰撞救援与ODE求解器，全程计费ODE尝试与失败。设计、假设与结果状态见[研究记录R20–R21](research/journal.md)。

Switch-D2（R22）：实现在`utils/sampling/ours/switch_d2/`，使用`--suite switch_d2`调度`ours_switch_d2_pool`（未截顶逐通道平方相对方差+随机加权$D^2$采样）、`ours_switch_power`（支柱1消融）及`ours_switch_d2_synth`（层级边际守恒合法查询合成），先在`seed_42`正式五轮验证，通过门槛后再扩展多seed。见[研究记录R22](research/journal.md)。

Epistemic-D2（R23–R24）：实现在`utils/sampling/ours/epistemic_d2/`，使用`--suite epistemic_d2` / `epistemic_r24`调度`ours_epistemic_d2_pool`、`ours_epistemic_d1_pool`、`ours_epistemic_d05_pool`与`ours_epistemic_d1_synth` / `ours_epistemic_d2_synth`。R24三seed终评证实距离项`d^p`隐式饿死低阶L1/L2，该分支已终止扩大。见[研究记录R23–R24](research/journal.md)。

CEBS（R25）：实现在`utils/sampling/ours/cebs/`，使用`--suite cebs_r25`调度`ours_order_power_pool`、`ours_epistasis_pool`及`ours_epibif_synth`。`seed_42`消融证实仅模块三（0-ODE连续分岔强度合成）具强正收益，模块一/二已淘汰。见[研究记录R25](research/journal.md)。

分岔与池锚定混合查询合成（R26–R27）：实现在`utils/sampling/ours/bif_synth/`（池外分岔`synthesis.py`、纯无标签池锚定分岔与跨模式合成`pool_mode_synthesis.py`），无标签池锚点加载接口在`utils/sampling/generation/cohorts.py`（仅读输入参数与元数据，严禁读取轨迹标签），严格复用原生`catalog`/`ranges`/`apply_gene_mutation`/`valid_candidate`生物规则。队列入口：`--suite bif_r26`、`bif_r27_gpu0`、`bif_r27_gpu4`、`bif_r27_gpu7`；`run_sampling_extensions.py`对独占卡GPU 4–7强制约束`--jobs-per-gpu 1`并配合`exclusive_gpu_{4,7}.lock`。详见[研究记录R26–R27](research/journal.md)。

双残差校准（DREC）与平滑去离散化分岔合成（R28）：Route 2 固定池与池锚定合成实现在`utils/sampling/ours/drec/`（`ours_drec_pool` Track A 固定池、`ours_drec_bif_synth` Track C 统一旗舰），仅用已查询训练轨迹的持久双残差（归一化 Rel L2 + 物理 MAE）在`[预测轨迹特征, 潜空间草图, log(u)]`上拟合闭式 Ridge 代理校准 2 成员集成方差；Route 1 去离散化修复版`ours_bif_smooth_synth` / `ours_pool_bif_smooth_synth`采用全`[0,1]`分层抖动区间 + 3点核平滑 + `tau_dose=1.0`。统一三seed入口：`--suite dual_r28 --seeds 42 123 1024`。见[研究记录R28](research/journal.md)。

样本外前瞻双残差校准家族（Prospective OOS-DREC，R29）：扩展`utils/sampling/ours/drec/`，在每轮选样揭示真值后、重训前记录上一轮集成对新增批次的严格样本外双残差（`oos_residuals.npz` / `policy.observe`），消除训练集内差异化记忆偏置。含 5 项 Track A 固定池方法（`ours_oos_drec_pool`、`ours_hyb_drec_pool`、`ours_oos_pure_drec_pool`、`ours_hyb_pure_drec_pool`、`ours_oos_rel_drec_pool`）及 1 项 Track C 严格增益门控单调分岔合成（`ours_oos_drec_monobif_synth`，`monotonic_gate=1.25` 保证 `gain_ratio >= 1.0`）。统一三seed入口：`--suite oos_drec_r29 --seeds 42 123 1024`。见[研究记录R29](research/journal.md)。

零超参安全相对 L2 新协议与锁定评测体系（R30+）：通过 `BenchmarkConfig(loss='rel_l2_safe')` 与 `derive_training_protocol` 复用完全相同的冻结 100k 池切分（硬链接 `*_split.npz` / `*_inputs.npz`，0 数据拷贝），实验目录自动隔离至 `w192_n4_m24_b128_lr0.0005_rel_l2_safe_e100-100-100-100-200/seed_<seed>`，严禁与 R01–R29 的 `rel_l2_eps0.01` 目录混排。所有终评报告顶部统一输出 `core_metrics`（主指标 `mean_bounded_vrmse` + `MAE / RMSE / safe_sample_channel_rel_l2` + `six_group_accuracy / division_count_mae`）。见[研究记录R30](research/journal.md)与[损失与评测指南](3_LOSSES_AND_PHYSICS_CONSTRAINTS.md)。
