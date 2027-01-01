# R64 结构先验与输入域能否独立于评测目录

2026-12-29，接续 [R63](R63_report.md)。开放审计。范围为当前系统接口、采样域来源、R57 实际调用和一个有限数学例。未加载真实配置表、样本、轨迹、模型或测试成绩，未调用仿真、建库或训练。只使用旧源码中的依赖关系判断来源，不从旧目录提取新规则。

## 研究决定

将论文问题限定为给定动力学模型和独立定义的任务输入，结构信息能否提高有限标注下的轨迹预测精度。通用性体现在跨系统复用输入审查和结构处理规则。允许每个系统有自己的物理坐标、初值协议和输入来源。数学模型可以说明某输入如何影响响应，单靠方程不能唯一确定自然变化的支持、频率或联合概率。

**可以先做池选版的独立性验证。** 若已有独立、冻结、来源可核查的有限输入清单，限定在清单内做选择即可，无须先声称掌握连续可行域。对照推理若使用清单外输入，仍须具备独立的可行性与访问依据。现有两套历史池都不满足新主张。生成版另需清单外输入合法性依据。未据此改变现行实验。

## 1. 两个项目接口实际提供的信息

|核对项|Budding|Fission|
|---|---|---|
|唯一导出字段及有限默认值|141/141|58/58|
|零默认值个数|2|0|
|默认连续右端直接用到的导出字段，沿用 R62|134|56|
|状态维数|39|16|
|基础接口是否给出完整逐列上下界、独立自由度和联合约束|未找到|未找到|
|实际初值的来源|覆盖与初始化逻辑|含逐输入预热及回退|

[SystemSpec](../../../../data/systems/contracts.py#L9) 的八项字段描述系统、版本、状态名、参数名、时域、网格、基准标识和质量尺度。两端分别见 [Budding 声明](../../../../data/systems/budding/parameters.py#L24)、[Fission 声明](../../../../data/systems/fission/parameters.py#L43)。零默认值在任何纯倍数映射下都保持为零。该事实不能作为固定资格的证据。正默认值同样不能证明可独立变化。导出字段数、连续方程支持数和独立输入维数应分列记录。

[SBML 的 constant](https://sbml.org/software/libsbml/5.18.0/docs/formatted/c-api/class_parameter__t.html) 描述单次仿真中的变化权限。[PEtab 参数表](https://petab.readthedocs.io/en/latest/v2/documentation_data_format.html) 把标称值、估计标记、估计边界和先验分开。可借鉴字段语义，不能直接把校准范围解释为任务输入分布。核查了 [PEtab 基准库](https://github.com/Benchmarking-Initiative/Benchmark-Models-PEtab) 的公开索引和相关模型资料，本轮未核实到与这两个本地版本逐项对应、独立于评测配置的完整联合域声明。此结论限于本次核查。[既有 Budding 模型优化研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC3702416/) 使用多株表型作为优化依据，引用这类拟合范围仍需披露信息来源。

## 2. 旧先验进入流水线的位置

|环节|直接证据|对结论的限制|
|---|---|---|
|Budding 配置入口|[specification.py](../../../../data/systems/budding/specification.py#L8) 在模块级导入目录和参考模块|单纯白名单整个模块不能证明独立。导入本身也不能证明读取了标签|
|LHS-141 与 LHS-51|[混合边际的出处](../../../../scripts/analysis/plan_budding_lhs_domain.py#L169)、[matched51_spec](../../../../data/systems/budding/lhs.py#L80)、[生成器检查](../../../../utils/sampling/generation/domain.py#L28)|前者部分边际来自旧提案。后者还按 TOUCH 确定 51 列。[分位坐标合并](../../../../utils/sampling/continual/continuous_domain.py#L58) 后的 49 维是历史生成器的设计维数|
|Fission 旧随机池|[random.py](../../../../data/systems/fission/samplers/random.py#L3)、[recipes.py](../../../../data/systems/fission/recipes.py#L3)、[sampling_policy.py](../../../../data/systems/sampling_policy.py#L5)|模块与配额由项目提供。不能根据另一个常量文件的注释认定当前执行配额|
|R57 对照分解|[build_panel](../../../../utils/sampling/ours/compass_abc/references.py#L19)|使用手工 touch_set、固定背景、39 维切片、重构及初值和控制量一致性检查。换池无法消除这些依赖|
|R57 覆盖与信息范围|[读取候选元数据](../../../../utils/sampling/continual/runner.py#L511)、[全候选频数](../../../../utils/sampling/continual/runner.py#L566)、[分片选择](../../../../utils/sampling/continual/runner.py#L696)、[describe 与 frequencies](../../../../utils/sampling/ours/compass_lite.py#L44)|每轮选择限定于分片，但频数提前汇总整个允许候选集合，包括未来分片。不能声称只看当前分片。未据此发现读取未选标签|
|R58 提案|[guided_candidates](../../../../utils/sampling/ours/compass_abc/proposal.py#L57)|反馈仍调用既有提案源，无法自动消除其先验|

[项目分数](../../../../utils/sampling/ours/compass_abc/scoring.py#L5) 的代数计算可以独立执行。参考面板和覆盖权重的构造需要单独重设。旧的同域随机对照回答给定旧先验下的增益，不能证明移除先验后仍有效。

## 3. 选前信息与成本

Budding [仿真记录](../../../../data/systems/budding/offline_pool.py#L157) 将导出参数与实际初值分开。Fission [通用参数入口](../../../../data/systems/fission/adapter.py#L96) 拒绝直接 parameter_only，[专用池](../../../../data/systems/fission/al_pool.py#L32) 对候选执行[预热及回退](../../../../data/systems/fission/states.py#L32)，[正式入口](../../../../data/systems/fission/simulation.py#L112) 再准备初值，[查询端](../../../../utils/sampling/online/fission.py#L151) 检查一致性。仅说明存在专用路径，未验证 R57 已支持 Fission。

若比较实际成本，应分别记录公共准备、候选预热、查询时重复预热、正式积分和失败成本。不能把无完整轨迹解读为零计算。若对照初值不同，原 R57 的同初值定义不成立。若改为比较整个初始化加动力学的复合映射，需要更名并披露被比较的量。

## 4. 可复核的反例

令四个二元输入 a,b,c,d，零初值，u′=ab、v′=cd，在 t=1 观察两维输出。数学清单 A 在 16 个输入上等概率。清单 B 只在四位之和为偶数的 8 个输入上等概率。任取少于四个坐标，B 的每种投影值都恰有 A 一半的原像，归一化概率相等。

固定全零背景，比较任意两输入，要求背景、两个单项和联合项都在给定清单。用有理数检查 14 个一至三维投影完全相同。仅对闭合面板调用项目 score('A')，单位通道尺度。

|清单|联合候选对数|完整对照|其中非零分数|
|---|---:|---:|---:|
|A|6|6|2|
|B|6|0|不可评估|

B 的联合项都在，但缺少所有单项。此处衡量清单内可构造性。当前 build_panel 能合成推理输入，并不要求清单成员身份。此例没有测量真实池可配率。没有完整对照时不得把缺失解释为零交互。

## 5. 最小实验协议建议

- 事前封存模型版本、输入来源、字段顺序、独立自由度与派生量、可用清单或联合约束、初值成本、可见时序、训练和留出边界。缺少概率时仅报告给定清单的结果。外部发布与独立于目标评测是两个不同条件。
- 结构提取只接收基础表达式和公开角色。真实配置仅由隔离的冲突检查层处理，不作为评分输入。各方法共享可见候选，统一禁止提前汇总未来分片，或共同声明全部无标签输入预先可见。建议新对照采用前者，旧结果保留原口径。
- 先做无标签验收。移除旧目录、名称和配方字段后验证处理路径；冻结可配掩码，报告完整对照比例与预热成本。可配率为零时停止该对比。通过后再比较相同输入上的真结构、同度置换与无结构，另保留同域随机参照。不能将不同输入域的差距全部归给打分算法。
- 若没有独立输入清单或外部约束，下一步先用公开非生物算例验证上述软件边界。若另行制定数值实验域，应预先声明为研究者设计，限制结论于该域。不要用已知测试表现反推边界。

证据为本机 scratch/probes/r64/plan.txt、check.py 和 result.json，文件哈希见[证据清单](../evidence_manifest.json)。脚本依赖 R61 源摘要及本地已审查的默认参数函数，未提供通用解析器。
