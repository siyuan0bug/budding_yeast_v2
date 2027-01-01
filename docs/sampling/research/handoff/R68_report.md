# R68　两系统的目录依赖与 Fission 历史访问证据

2026-12-29，接续 [R67](R67_report.md)。开放审查，当前工作树基于 c8fc8f6。仅检查源码、文档和历史产物路径存在性。未读数据集、指标值或样本，没有仿真、训练、调参或业务改动。

## 决定

**当前只支持“给定既有输入设计，主动选择有多少增益”这一条件性研究问题。** 目前核对过的旧入口不能担任目录独立对照。Fission 可用于冻结方法的第二系统复核，不能再宣称整个项目第一次接触 Fission。不要因为曾经做过接口测试就删除这个系统。

### 1　来源审查

静态探针 scratch/probes/r68/audit.py 遍历 data/LHS/lhs*.py，检查名称含 lhs 的函数中三个全局标识符的读取语法。11 个文件全部命中，27 个函数中 26 个命中。唯一未命中的 [count_lhs_per_mutant](../../../../data/LHS/lhs_v1_origin_guaranteed.py#L874) 负责计数。语法命中仅用于定位，是否实际执行、用了哪版规则和数据版本仍要分别判断。

|候选替代来源|手工检查的关键依赖|结论|
|---|---|---|
|旧 LHS|[v0](../../../../data/LHS/lhs_v0.py#L490)、[no_filter](../../../../data/LHS/lhs_v1_origin_no_filter.py#L517)、[v6](../../../../data/LHS/lhs_v1_origin_v6.py#L521) 的 generate_lhs_tasks 都从 mutant_rules 构造输入池|去除过滤仍保留设计依赖，不能只当作排重访问|
|现行 LHS-51、Sobol|[matched51_spec](../../../../data/systems/budding/lhs.py#L80) 读取 catalog。[Sobol](../../../../data/systems/budding/samplers/sobol.py#L3) 保留目录与上游组合采样|序列名称不能说明输入来源独立|
|Fission random 和 AL pool|[generate_pool](../../../../data/systems/fission/al_pool.py#L57) 使用 fission_random，[随机入口](../../../../data/systems/fission/samplers/random.py#L3) 导入目录|include_real=False 仅能说明不把参考记录作为该池成员引入|
|旧机理接口|[select](../../../../utils/sampling/ours/mechanistic/selectors.py#L145) 拒绝读取候选标签，但 closure 分支通过 [rectangles](../../../../utils/sampling/ours/mechanistic/actions.py#L20) 调用 [module_parameters](../../../../utils/sampling/ours/mechanistic/systems.py#L162)，两系统均导入既有目录|有双系统接口和标签隔离，仍不足以证明此分支的先验独立。结论不外推到所有分支|
|R57|[score](../../../../utils/sampling/ours/compass_abc/scoring.py#L13) 与 [combine](../../../../utils/sampling/ours/compass_r57.py#L22) 没有直接目录导入。[参考构建](../../../../utils/sampling/ours/compass_abc/references.py#L6) 有直接依赖|能复用评分定义，完整方法不满足删除目录后仍可执行的要求|

### 2　Fission 曾经评测过，归因有边界

[旧 R37 盘点](R35-R39.md#L494) 第494行讨论 R34a–R34l 的设计过程，不能扩大为项目级从未评测。以下证据缩小断言范围，未证明 R34 或 R57 根据 Fission 结果调参。

- [Fission 专项记录](../../../shared/FISSION_EXTENSION.md#L42) 明确写有一次 CPU 冒烟、20 real 评测和单次 HPO 目标调用。旧探针 fission_monitoring_2026-10-21/run_hpo_smoke.py 第9–26行固定小配置并只运行一个 trial。hpo_smoke.json 和两处 per_mutant_metrics.csv 存在，未读其值。
- 当前 [tune.py](../../../../tune.py#L258) 在重载 checkpoint 后评测 real， [第278行](../../../../tune.py#L278) 返回 real_mae。若用多个 trial 的最小结果决定超参数，便会将测试指标用于决策。单次固定配置不能证明发生了这种选择。没有将当前源码身份追溯为十月执行版本。
- 旧探针 fission_al_2026-10-21/cli_smoke.py 第25–41行调用训练并检查两轮 real 记录数。Random 与 Power 的 al_rounds_summary.json 均存在。仅证明存在接口实验记录，不据此推断正式结果或谁看过。当前 [online engine](../../../../utils/sampling/online/engine.py#L273) 与 [查询分派](../../../../utils/sampling/online/engine.py#L389) 有 Fission 路径。不能用旧文档中的接口限制推断每条工作流都禁止 Fission，也不能推出 R57 的 continual 流程已迁移。
- 正式持续训练为另一条路径。[默认配置](../../../../utils/sampling/benchmark/protocol.py#L35) 及 [monitor 映射](../../../../utils/sampling/continual/runner.py#L431) 指向合成验证损失。选 checkpoint、选超参数、选择论文方法三种决策应分别审计。

### 3　最小可证伪方案

冻结同一算法定义，不增加超参数。每系统只保留同来源随机和同来源主动这一个配对，比较同 seed 的随机误差减主动误差。各系统单列。若输入是既有目录派生池，明确报告为条件效果；原始历史实验只能在版本和预算一致时复用。若要单独主张非加性贡献，增加同一流程去掉该项的对照。已做过的 R59 只能回答相应历史生成分支的问题。

要升级为目录独立结论，要求同时通过两项检查。第一，来源证据能从原始独立输入定义重建排重前的候选清单，不能把已由目录派生的缓存当作原始输入。第二，在固定批准清单和训练历史下，评测标签及目录不可访问时仍能重现选择与选模决定。仅第二项通过，最多支持“选择器运行时不需要目录”。两项都未在本轮实测通过。

若新来源 U 可被独立证明，可用已有 M 随机、U 随机、U 主动三个匹配条件分解流程差异。M 随机与 U 随机反映来源整体差，U 随机与 U 主动反映同来源增益。若还要判断主动增益是否依赖来源，须有第四格 M 主动且算法定义相同。R57 依赖旧目录，故不能默认充当未来另一算法的第四格。以上为可识别性条件，无运行安排。

复核入口为仓库根 python scratch/probes/r68/audit.py，输出与 result.json 比较。plan.txt、脚本和摘要位于本机忽略目录，摘要记录源码哈希与五个路径的存在性，未读取这五个产物内容。文件清单见[证据索引](../evidence_manifest.json)。
