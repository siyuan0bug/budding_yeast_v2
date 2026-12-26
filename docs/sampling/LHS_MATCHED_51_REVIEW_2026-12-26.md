# LHS-Matched-51 是否应作为主对照

2026-12-26 · 正式库、质控及三组划分已完成。现有 141 维宽域的剩余 26 项暂停。下文的输入试划分早于正式建库。正式任务使用 [lhs51 入口](../../scripts/launch/prepare_budding_offline_pools.sh)，仅运行 ODE 建库与质控，不启动模型训练。保留之前的[宽域决策与逐列审计](SAMPLING_DOMAIN_AUDIT_2026-12-25.md)作为历史记录。

## 1. 研究问题

建议主实验比较同一可变参数集合下的布点、主动选择与生成。依据 [TOUCH](../../data/systems/budding/catalog.py#L184) 和 [PARAM_KEYS](../../data/systems/budding/parameters.py#L24) 预先确定 51 列，其余 90 列固定为 WT。三个 seed 的 Mutation 训练候选及 126 个真实参考输入在这些背景列上均精确等于 WT。列集合取自任务目录，未用真实表型、轨迹或预测误差挑选。固定背景只适用于本任务，不能据此推断这些参数没有动力学作用。

冻结 141 列模型接口、初值和现行归一化。固定背景消除了已知的 90 列零方差输入外推路径。仍需检查其余列在每个实际初始 5k 上的方差、极端值以及未见组合。宽域模型在新测试集上的表现不能代替 51 列训练的结果。已看过宽域表现后提出本修订，需在论文说明时间顺序，不按新结果好坏回选协议。

## 2. 不求解 ODE 的可行性检查

复查使用 [输入探针](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/lhs51_input_review_20261226/probe.py) 与[原始输出](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/lhs51_input_review_20261226/probe.log)。在仓库目录使用 neuralop 环境、PYTHONPATH 指向父目录，将共享划分根目录 shared/pool100k_5k_30k_100plus100 作为首个参数。生成 seed 42，按导出顺序选 51 列，调用 [sample_design](../../data/systems/budding/lhs.py#L80)。主块 100,000，备用块 20,000，分别用 [stream_seed](../../data/systems/budding/offline_pool.py#L49) 的 lhs 流、块号 0 和 1、阶段 11。保留 CDH1 和 BUB2 的两对共分位关系，实际有 49 个独立分位坐标。22 列为有限取值，29 列包含连续分量。初始化、事件重置及碰撞依据 [effective_inputs](../../data/systems/budding/real_mutants.py#L137)。

| 消耗的提案数 | 有效唯一输入 | 重复 | 首次遇到的真实输入碰撞 |
|---:|---:|---:|---:|
| 5,000 | 4,847 | 143 | 10 |
| 100,000 | 93,252 | 6,721 | 27 |
| 107,325 | 100,000 | 7,297 | 28 |

先识别重复参数行，再排除真实输入近碰撞，最后检查有效签名。重复撞到同一真实行可计入重复。主块前 5k 仅作前缀诊断。上述数字不含求解失败及质控，不可作为正式 ODE 成功率。建议顺序消费独立补充块直到满足唯一可用量，禁止靠微小扰动凑数。最终应描述为经拒绝和补采的 LHS 提案池，不能宣称最终 100k 或随机抽取的 5k 保持严格分层。

[边际构造](../../scripts/analysis/plan_budding_lhs_domain.py#L128)匹配拒绝前的 Mutation 提案。去重补采后与主块比较，51 列逐列经验 CDF 最大距离的中位数 0.00353，最大值 0.00649。与 seed 42 的 Mutation 训练候选比较，中位数 0.00346，最大值 0.06209（mdt）。mdt=150 占比为 60.879% 和 67.118%。ks20p 与 ks20pp 恰有一个为零的比例分别为 20.017% 和 0%。两组每行偏离 WT 列数的中位数均为 5，10% 至 90% 分位分别为 3–8 与 4–7。前者是输入提案，后者已经过建库筛选，正式建库后应重算。比较只能解释联合规则与剩余分布差异的合计效应。

## 3. 如何保留旧 Mutation 结果

**真实参考输入全局排除。** 对所有 seed 和所有合成域，离线候选、初始、训练、辅助 GF、验证、测试及在线新增都不得包含 126 株真实参考中的任何输入。若撞到真实样本，原提案不能入库，重新生成的输入须重新检查。真实参考只用于隔离与评测，不能用于挑选易预测样本。现已同时检查[求解器实际输入](../../data/systems/budding/real_mutants.py#L137)和模型可见的参数与初值。前者包含事件及定时干预，后者还需检查转为 float32 后的重合。任一口径命中均排除。对真实输入沿用逐元素绝对容差 1e-8 加相对容差 1e-5。现有[离线检查](../../data/systems/budding/offline_pool.py#L121)与[在线检查](../../utils/sampling/continual/continuous_domain.py#L177)均执行双重排除。模型输入按 [NormalizationStats.encode](../../data/normalization.py#L52) 的转换顺序，在归一化前将 141 维参数和 39 维实际初值转成 float32，正负零视作相同，任何非有限值均报错。

**合成域按同一 seed 隔离用途。** Mutation 测试输入出现在 LHS 原始提案中时，只能分给 LHS 测试或丢弃。验证输入同理。训练候选不能进入另一域的验证或测试。两池同为候选的输入可供各自独立实验使用，单项实验中按有效签名和模型可见签名去重。合成留出近重复仅记账，不额外删除或重新划分。两个测试集可有同一输入，分别汇报，不能当作两份独立证据。跨 seed 可以重新划分，每个模型仅按对应 seed 测试。真实参考没有跨 seed 例外。

**输入审计（2026-12-26）。** [离线池与在线块](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/lhs51_input_review_20261226/real_guard_check_1226.log)涵盖两套 100k 现有池和 17 个 training_source_10 目录下共 387,500 条在线新增记录（按行计，跨运行未去重）。与 126 株真实输入在上述两种口径均零碰撞。[LHS-51 输入复查](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/lhs51_input_review_20261226/real_guard_lhs51.log)中去重后 100,028 个输入剔除 28 个真实碰撞，余下 100k 同样零碰撞。[现有留出检查](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/lhs51_input_review_20261226/held_guard_check_1226.log)使用精确有效签名，三个 seed 的离线训练候选和上述在线新增记录均未命中对应 seed 的现有跨域留出。检查范围为输入，未读取轨迹标签。新 LHS-51 真正建库后须重新验收。

### 3.1 加入模型输入判重后的复核

[审计脚本](../../scripts/maintenance/audit_sampling_overlap.py)按 seed 核对两域候选与两域验证及测试集、验证与测试集，并按最终训练清单还原 34 个已完成实验（1,020,000 个训练行次，含 387,500 条在线新增）。[逐对结果](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/near_duplicate_audit_20261226/audit.json)的行号从零开始。使用留出或真实样本作参考，每一维都满足 `abs(x-ref) <= 1e-8 + 1e-5 * abs(ref)` 才记为近重复。低维投影只用于查找可能命中的行，最终逐维核查。两个既有 100k 离线池的三次划分都没有跨用途近重复。离线池及所有已检查训练集与 126 条真实参考均无碰撞。

**历史 COMPASS 不进入正式主表。** 旧有效输入签名检查没有发现完全相同的 float64 行，但网络接收到相同的 float32 输入。下表只计 float32 全等，括号内为去重后的留出行数。各 seed 独立计算。

| seed | 命中 Mutation 验证的训练行 | 命中 Mutation 测试的训练行 | 训练内不同 float32 输入数 |
|---|---:|---:|---:|
| 42 | 104（103） | 116（116） | 29,947 |
| 123 | 109（107） | 90（89） | 29,949 |
| 1024 | 91（90） | 106（105） | 29,951 |

[独立字节比较](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/near_duplicate_audit_20261226/confirm.log)确认上述重合全部来自在线新增。[回放](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/near_duplicate_audit_20261226/replay.log)将保存的物理参数放到解码器出口，616 条全部在求解前被新检查拒绝。验证集参与选模，事后只删掉测试重合行无法恢复独立评估。保留原始结果供诊断，正式比较需重新采样和训练。此结果不能证明读取了留出标签，也不能量化指标偏差。

另有两对仅在容差内接近、float32 可分的输入。COMPASS seed 123 训练行 18092 与 Mutation 测试行 42130，Breed seed 1024 训练行 6275 与 Mutation 验证行 99650。前者的训练行已计入上表，不另加一行。其余实验没有发现跨用途命中。首批 LHS seed 42 四项按旧版来源指纹和加强后的验收规则核验通过，恢复训练仍要求来源完全相同。

### 3.2 LHS-51 输入试划分

[双签名试划分](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/near_duplicate_audit_20261226/probe51.log)保留 100,000 个唯一输入，与真实参考无碰撞。此处先检查真实碰撞，含重复提案共拒绝 1,399 次，与前文先去重后命中的 28 个不同输入口径不同。三个 seed 均未发现精确有效输入或 float32 跨用途重合。seed 123 有一对 Mutation 训练候选（行 61133）与 LHS-51 测试输入（行 12152）仅在容差内接近。历史 Random-Mutation 未选中该候选，见[逐行核对](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/near_duplicate_audit_20261226/near123.log)。尚未求解，正式建库后须在质控和补采结束时再查。

本次新池与原 Mutation 全库有 426 个有效输入相同。下表为每个 seed 下这些输入在原库的用途，最后一列为试划分的新 5k 输入统计应用于本 seed 全部 Mutation 训练候选时的最大绝对 Z（仅 51 列，NumPy 总体标准差加 1e-6）。未使用测试轨迹。

| seed | 候选 | 验证 | 测试 | 最大绝对 Z |
|---|---:|---:|---:|---:|
| 42 | 384 | 25 | 17 | 16.87 |
| 123 | 373 | 29 | 24 | 16.12 |
| 1024 | 388 | 19 | 19 | 17.52 |

[现有逻辑](../../utils/sampling/benchmark/protocol.py#L133)会对跨池签名联合随机划分，更换一个库会扰动旧划分。建议冻结原 Mutation 的全部 ID、角色、初始集和顺序。每个 seed 先按[有效签名和可见签名](../../utils/sampling/benchmark/protocol.py#L81)继承所有重叠行的角色，再从非重叠行中随机补齐验证和测试各 5k，其余 90k 进入候选。三次试划分都满足目标数量，三个示例 5k 的 51 列均有变化。正式实施需在求解质控后重做，核验两域所有训练输入与两域留出签名零交集，沿用[在线禁入](../../utils/sampling/generation/cohorts.py#L45)。历史连续生成模型另查实际生成与查询记录，历史模型从未保护过新的 LHS-51 留出。如果出现重叠，应在新划分冻结前将这些输入限制为候选，并记录排除率。不能通过比较成绩重挑划分。

原 Mutation 的 real_mutants 与 mutation_test 结果可在配置一致时沿用。新 lhs51_test 须用对应 seed 的 checkpoint 另评。保留旧 lhs141_test 的原始结果，使用独立的池、协议、任务计划和输出路径。旧 LHS-141 的 90 列改变会改变方程输入，不可直接把原标签移给 LHS-51。原四项仍可接受新测试集上的外部评测，不能直接混入新训练主表。

### 3.3 正式库验收（取代试划分状态）

正式入库 100,000 条，1 条求解失败后补采，质控异常标记 0。使用[冻结脚本](../../scripts/launch/prepare_lhs51.py)生成[新协议](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/shared/pool100k_5k_30k_100plus100_lhs51)。原 Mutation 输入及划分副本逐字节一致。正式继承数量与上表一致。每个 seed 的 5k 初始、10 × 8,500 分片和各 5k 验证、测试行合计覆盖 100k 无重复。[正式审计](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/lhs51_final_audit.json)复核两域全部候选与留出，精确跨用途重合 0。seed 123 的近重复仍为 Mutation 候选 61133 与 LHS 测试 12152，仅记录。后续生成继续拦截两域留出。

LHS-51 的连续生成使用 49 个独立分位坐标，解码到 51 列，90 列填 WT。原 141 维域保留。30 项队列只做命令预览，未训练。

## 4. 建议的最小主实验

- 主表维持现有十个对照，常规域只选 LHS-Matched-51。Mutation 规则及历史 Random-Mutation 作为同域参照保留。real_mutants 为主终点，mutation_test 评估目标分布，lhs51_test 辅助诊断。同一 seed 配对，三组各报均值和标准差。选模仅用来源域验证。不得再增加一个全量 141 维对照矩阵。
- 先确认 51 列是否属于预先可知的任务信息。若研究主张包括自动发现可变参数或完全无生物学先验，51 列主表不能证明该能力。应保留宽域实验作为边界条件，或修改主张。研究通用 141 参数动力学时不适用此缩域。
- Random-Pool 对六个池选入口共享初始集与十片 8,500 候选。Random-Generate 对照 Breed 与 OGAS。后者应在 49 个独立分位坐标提案，解码到 51 列并填回 WT。保留高斯变异、条件扩散、反馈和探索日程。不把突变组合规则加进生成器。[现有连续域](../../utils/sampling/continual/continuous_domain.py#L58)对旧版分配 141 维，对新版分配 49 维，[控制器](../../utils/sampling/continual/generation.py#L146)使用编码结果，单改数据库会保留无效方向，影响距离、越界及扩散成本。HGGS 保留[物理插值与回映射](../../utils/sampling/continual/hggs_full.py#L134)，检查固定列恒为 WT，单列 35k 查询及 14,100 辅助步。
- 统一 5k 起步、前 100 ep 每 10 ep 追加 2,500，后 100 ep 继续训练，主模型 47k 更新。保留 HGGS 从 10k 粗池筛到 5k 的例外。正式运行前先验收新数据的有效输入、真实碰撞、质控、边际漂移、耦合、离散退化、初始尺度与跨池泄露。之后只先跑 Random-LHS-51 seed 42，作为正式一项检验流程，禁止按测试成绩决定是否采用该域。
- 成本为新 100k 有效池及十方法三 seed 共 30 个新任务，比继续原计划多 4 个。四个在线方法共需 4 × 3 × 25k = 300k 条新增有效轨迹名额，重试、缓存及重复另计。无需额外 Uniform、Sobol 或两套全量实验。若仅做探索，可先限制为 Random 一项，不据此代表其余方法。

**可支持的结论。** Random-LHS-51 对 Random-Mutation 比较控制可变列后的完整采样过程。各方法对各自随机对照比较策略收益。宽域旧结果对新域是描述性比较。若要单独量化背景变化效应，需逐行匹配 51 列并控制两侧共同通过筛选，当前不增加此实验。输入检查不能证明预测性能、求解成功率或跨域误差已恢复。
