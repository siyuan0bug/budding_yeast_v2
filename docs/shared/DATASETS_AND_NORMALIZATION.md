# 数据集、随机种子、归一化与样本字段

## 1. 当前冻结 100k 离线完整池

- 两个完整离线池各含 100,000 条 ODE 轨迹（生成 seed 固定 `42`），仅在外部保存一份，严禁各实验复制累计轨迹：
  - `/home/users/zsy/mydata/budding_yeast/offline_pools/mutation_100000_seed42_numerical_qc/dataset.json`
  - `/home/users/zsy/mydata/budding_yeast/offline_pools/lhs_matched_51_100000_seed42/dataset.json`
- 旧宽域库位于 `offline_pools/lhs_matched_100000_seed42_numerical_qc/`，对应 `shared/pool100k_5k_30k_100plus100/`。运行 LHS51 时设置 `BUDDING_LHS51=1`，详见[采样指南](../sampling/GUIDE.md)。
- 真实突变体评测真值（126 株）：`/home/users/zsy/mydata/budding_yeast/benchmarks/budding_sampling/references/real_reference_b227aee93901.npz`。
- `mutation` 池按现行合法模块/模式规则生成，`lhs` 按已审核混合边际规则生成；字段契约与生成入口详见 [样本契约](#sample)、[数据生成速查](DATA_GENERATION_QUICKSTART.md) 与 [budding_random 流程](BUDDING_RANDOM_WALKTHROUGH.md)。

## 2. 共享划分与随机流

- 当前 `5k → 30k` 主协议共享划分位于 `experiments/budding_sampling/shared/pool100k_5k_30k_100plus100_lhs51/seed_{42,123,1024}/`（包含 `protocol.json`、`*_split.npz`、`*_inputs.npz`）。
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

<a id="sample"></a>

## 5. 数据集样本内容契约

本契约定义 `data/systems/` 静态导出、`offline_pools/` 离线候选池、持续采样新增轨迹块及 `dataset.json` 累计视图共用的样本字段与精度规范。新增轨迹仅存于增量 NPZ 块，初始数据共享不复制，样本内容和 dtype 保持无损一致。

### 每行保存什么

同一NPZ内，以下逐行数组都以第i项表示同一条样本；名称和时间轴为共享字段。

| 内容 | 字段 | Budding含义 |
|---|---|---|
| 动力学参数 | params、param_names | N×141，物理值及顺序；保留各历史配方原有参数dtype |
| 变量初值 | y_init、variable_names/var_names | N×39，系统实际准备的初值，float64单独保存 |
| 突变说明 | mutant_names、mutation_descriptions | 实际合成描述或原始real名称 |
| 结构化突变 | mutation_pairs_json、mutation_pairs_available | 最终基因—模式列表，复合模式展开；布尔字段表示是否有该结构化表示 |
| 参数和初值修改 | overrides_json、overrides_available | 保留init_*、事件开关等，不能只靠141维参数向量重建 |
| 候选来源 | candidate_metadata_json、candidate_ids | 包含模块集合/模式和source_pool/source_candidate_id等来源（如适用） |
| 行标识/配对 | sample_id、pair_id、is_real | sample_id在当前文件内唯一；无配对或候选来源时对应ID为-1 |
| 突变阶数 | levels、requested_levels、module_counts | 合成样本L1–L3；real保留0/-1哨兵，不把real的四模块情况删掉 |
| 物理轨迹 | data、time_grid | N×39×T，默认T=500、0–210min；只在已完成仿真文件中存在 |
| 生物标签 | labels、biological_labels_available | 原生viability/arrest等；不是六分类替代品 |
| ABC | pattern_labels | 保留原有三类训练目标 |
| 六分类 | pattern_group_codes/labels/ids | P1/P2/P3/P4/P5a/P5b，有限窗口的中性描述分组 |
| 分裂与分类规则 | observed_division_counts、pattern_group_version/rules_json | 分裂次数及可核对的规则版本 |
| 求解/初值来源 | simulation_status、simulation_diagnostics_json、initial_state_source | 成功状态、已有诊断及初值来源；未采集的诊断为{}，不伪造求解器细节 |

sample_metadata_version=sample_provenance_v1标记补齐后的样本元数据。静态导出同时记录system_id、model_version、benchmark_profile、mutation_profile、distribution_profile、catalog_version、seed、RNG契约、生成配置及报告。AL快照和新增文件继承初始数据中的模型/分布/catalog等版本，来源候选写入逐样本metadata，轮次/策略另见实验config和acquisition报告。

real mutant的原始名称和真实overrides完整保留。有些真实等位基因不能等同于合成catalog的KO/ts等，因此不会从名字或参数反推一个虚假的合成模式。此时mutation_pairs_available=False、mutation_pairs_json=[]，并不表示real名称或参数修改丢失。

### 候选池与轨迹文件的区别

参数候选池也保存完整参数、初值、mutation描述/列表、overrides和L信息，但没有data，也没有生物标签、ABC、六分类或分裂次数；simulation_status为parameter_only。它可以有计划使用的time_grid，该字段不表示已经进行完整轨迹仿真。上述依赖轨迹的标签在初始集仿真或AL候选被选中并成功仿真后计算。

正常轨迹数据集只保存通过数值有效性检查的完整轨迹，不用假的Pattern_C代表求解失败。合法完成但生物上不可存活的样本仍有对应原生标签。

### AL全过程保存

- 初始文件：systems/al_initial.py使用统一write_dataset，记录source_pool和原候选行ID，再保存固定train/val/test/real索引。
- 新增样本：acquisitions/after_round_XX/added_samples.npz保存同样的输入、mutation元数据、标签和来源。
- 累计视图：rounds/round_XX/dataset.json引用real、累计train及固定val/test，完整保留全部样本元数据；不只保存参数/轨迹和L。
- oracle在删掉候选池中的已消耗行之前提取provenance，因此失败过滤、动态补采和重排不会把mutation信息或ID错配给另一条轨迹。
- y_init独立于float32轨迹保存。模型的float32输入、归一化、训练目标不变。Fission仍保留自己的原生标签及None，不附加Budding六分类；质量单位沿用原协议。

全部16种Budding静态配方（含twins、KO镜像和BAMS诊断派生）最终共用systems/dataset_io.py的导出；本次没有另写一套按采样器区分的字段规则。

### 已有文件与兼容范围

历史 NPZ 不会被自动改写；兼容读入缺少 provenance 的旧文件时，`overrides_available=False`，初值仅能来自轨迹首点时标记 `trajectory_t0`。当前 `offline_pools/` 及 `protocol_5k_30k_100plus100/` 新生成的文件均按本契约保存完整来源与元数据。
