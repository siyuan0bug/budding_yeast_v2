# R51 · 现有终评能否支持面向 real_mutants 的方法设计？

2026-12-28。主问题是固定训练协议下，主动采样能否在已有 Mutation 先验之上改善 126 株 real_mutants 的整条轨迹预测。保留 Mutation Test 为公共合成终点，分开报告。R50 的困难样本命中率仅作机制诊断。

## 结果复核

scratch/probes/r51/check.py 检查 completion.json 完成状态和 performance.csv 的 30k、47000 步。按 seed 42、123、1024 等权平均。LHS51 有 28/30 份终评，Random-Generate 只完成 1024，不参与排名。batches/common_rounds_5k_30k_100plus100_lhs10_lhs51/remaining26/unified/logs/ 中 lhs_s42_continual_random_generate.log 记录第 93 ep 后 SIGTERM，123 的日志止于资源等待与退出清理，未确认原因。未重启。HGGS 额外查询与辅助训练单列。此处未重新审计每个任务的输入隔离。

|方法|real_mutants NRMSE|真实最差 10% 平均样本 NRMSE|Mutation Test NRMSE|
|---|---:|---:|---:|
|Random-Mutation（内部先验对照）|0.26851|0.65225|0.35986|
|Power|0.39464|0.82891|0.43432|
|Lev-LL|0.39789|0.84181|0.46303|
|LCMD|0.40131|0.83341|0.43387|
|NTK-MinVar-LL|0.40244|0.83962|0.42277|
|Random-LHS51|0.40578|0.88294|0.43700|
|Top-K|0.40971|0.87246|0.45338|
|OGAS-Round|0.44298|0.95095|0.44537|
|Breed-Round|0.45655|0.91349|0.48093|
|HGGS-Full-Z（专项）|0.46961|0.93815|0.46391|

八个常规完整 LHS51 方法按三 seed 均值排序，real_mutants NRMSE 与 Mutation Test NRMSE 的 Spearman 为 0.476，逐 seed 为 0.452、0.595、0.595。含 HGGS 时均值排序相关为 0.617。方法少、训练域不同，不能推断 Mutation 域内部的代理有效性。Random-Mutation 三 seed 均胜 Random-LHS51，差异同时涉及训练分布、归一化和验证分布。历史 R34l 受合成留出重合影响，参见 [R44](R44_attribution.md)。

## 决策

沿用显式先验，先验证同域增量。若研究交互覆盖，固定初始 5k、候选分片、模型、训练损失和训练时程。比较同域随机、普通轨迹覆盖、相同选择过程只替换交互表示。须确保候选支持、参考缺失处理与权重可比，避免只在可配齐子集评价。若无法控制差异，暂停该归因。历史 [R45](R45_history.md) 已说明一般覆盖未稳定改善真实终点。

先锁定方案，以合成验证选模。不得依据真实队列误差调整生成、评分、权重、超参数或检查点。最终给出真实 NRMSE 配对差、逐 seed 结果、最差 10% 与 bVRMSE，公开合成终点。三 seed 共用同一队列，历史反复查看，不能称独立盲测。真实输入排重保持。无新训练。

[逐 seed 数据与路径](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/r51_endpoints_20261228/report.json) 的 values 依次为真实、Mutation、LHS NRMSE，真实尾部均值与 global_best_score。历史 Mutation 的旧 LHS 列不参与比较。
