# R34l 参数与复杂度回查

以下行号固定在 549d6ca 的 utils/sampling/ours/compass/controller.py。字段默认值由语法树提取，引用行仅统计直接读取，不能据此判断因果贡献。[源文件摘要与逐轮统计](R34l_config.json)

|字段|默认值|定义行|引用行|
|---|---|---|---|
|pure_anchor_fraction|0.24|36|622, 934, 1053|
|spread_anchor_fraction|0.26|37|623, 893, 935, 1054|
|epi_pair_bank|700|39|617, 933|
|epi_triple_bank|1300|40|618, 933|
|recomb_bank|850|41|619, 933|
|order_explore_bank|600|42|620, 933|
|top_epistasis_pairs|240|43|461|
|top_triangle_cliques|1200|44|539|
|hub_cap_multiplier|2.2|45|214|
|max_pair_scan_per_ctx|1500|46|409, 410|
|epistasis_risk_weight|0.35|48|1194|
|guided_risk_alpha|0.55|49|1213|
|pca_dim|16|51|1127, 1214|
|topo_weight|0.25|52|1128, 1215|
|param_weight|0.35|53|1129, 1216|
|sketch_dim|512|54|998|
|coact_threshold|0.7|55|177|
|context_mode_threshold|0.75|56|178|
|motif_lift_threshold|3.0|57|179|
|min_motif_count|25|58|180|
|max_order|None|59|607, 1025|
|shrinkage_main|10.0|60|313|
|shrinkage_pair|5.0|61|327|

## 审计口径

三 seed 的 config.json 均包含历史 controller、manifold、scoring、selection 和 continual/generation.py 的源文件哈希。generation.py:154 使用默认构造，199–201 调用 plan_round。30 轮均为稀疏分支。23 个字段均有读取点，不等于 23 个独立调参维度。以下均指 549d6ca。前述行号可用 git show 549d6ca:utils/sampling/ours/compass/controller.py 核查。

|功能|字段数|代码以外的证据与限制|
|---|---:|---|
|角色份额|2|第三份额由剩余量决定，三种角色并非三个独立自由度|
|四个候选容量、两个截断数、频次上限、扫描限制|8|容量与预算相关。未证明每个限值是性能敏感参数|
|风险融合与强度|2|实际还有额外乘子|
|几何与表示维数|4|影响特征与距离。投影维度还有上限|
|结构发现与阶数|5|其中 max_order 自动推断，manifold.py:426 使用 99% 分位|
|归因收缩|2|未做独立删减验证|

## 影响解释的固定设置

- controller.py:177–180 依赖初始数据估计结构。manifold.py:19 的变化检测容差与评测防泄露判重不是同一概念。
- scoring.py:163–225 的反馈是中位数归一化主损失与 0.3 倍同类归一化 MAE 之和。235–261 的 Ridge 正则为 max(0.15n,10)，截距另计，预测对数截断到 ±4。拟合 R² 不能视为外部预测性能。
- controller.py:615–625、1051–1055 有容量下限、扩充倍数和 5% 备选余量。1155–1167 和 1190–1202 包含频率、覆盖、重复与来源修正。Ridge 和交互分别截断到 [0.25,4]、[0.40,3.5]，后者跳过 0、1 阶。仅写两个分数的加权几何平均不完整。
- selection.py:100、161–182、304–308 还有参数分位缩放、风险截断 [0.1,10] 和距离带宽分位 0.25。定向分支 alpha 由 controller.py:1213 覆盖为 0.55。以上列代表性常数，未将数值保护小量逐一当作超参数。

## 日志核验与成本

acquisition.jsonl 每批一行，按 seed 和 cycle 去重轮级统计，并逐批验证标签数等于成功与尝试数。三 seed 共 75000 条新增，pure_anchor 18000，spread_anchor 19500，其余 37500。实际 24/26/50。每轮先计划 2625 个位置，和入库 2500 有别。

controller.py:1244–1251 的候选计数平均 7854.53，范围 7652–8084。未计 1002 行的已标注集重评。按每轮完整重评一次推算，每 seed 共 162500 个已标注样本前向，加平均候选量约 241045 样本次。此为逻辑样本数，不是 GPU 调用数或墙钟实测。比较总成本需同样核算对照组。

## 简化决策

优先合并文档中重复的预算描述，区分外部协议、派生量和方法假设。显式先验与经验结构发现存在功能重叠，等价性未证。历史移除 RelPRE 和 Stream C 各有真实 bVRMSE 代价，不能写为无损。R35 联合置换无法单独归因，R44 并未验证原控制器的单模块删除。暂无依据宣称某个核心模块可无损移除。参见[历史归因与数据隔离限制](R44_attribution.md)。本轮只读审计，未改业务代码或启动训练。统计探针 scratch/probes/r44/config_audit.py 仅生成表头与字段表，重跑应另存以免覆盖本报告。
