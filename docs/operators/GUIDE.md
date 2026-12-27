# 模型与架构指南（Track B: Operators）

当前优先开展采样算法创新，沿用 LHS51 与 FNO-192。[跨架构采样兼容性审计与待办](#sampling)已记录，暂缓实施。

## 1. 当前职责

- 模型定义在 `models/baselines/`（26 个注册入口，本轮九类十个配置见 [M04 paper_v1](PAPER_V1.md)）与 `models/ours/`（30+ 生物/图/多尺度/事件神经算子源码），由 `models/yeast_lit_module.py` 统一注册与调度。
- `train.py`、`eval.py`、`tune.py` 为 CLI 入口，复用 `utils/training` 与 `utils/evaluation` 服务；采样模块不维护第二套 FNO 或训练器。
- `scripts/` 仅为命令行入口层，不得被 `models/`、`data/`、`utils/` 反向导入。

正式配置、预览命令及待定方案见 [训练协议](PAPER_V1.md) 和 [容量匹配提案](PAPER_V1.md#容量匹配提案)。

## 2. 输入输出契约

- **Budding**：实际初值与时间网格 `(B, 39, 2, T)`，归一化参数 `(B, 141)`，输出 `(B, 39, T)`。
- **Fission**：使用自身 16 变量、58 参数、300 分钟网格与实际初值（详见 [Fission 扩展契约](../shared/FISSION_EXTENSION.md)），禁止套用 Budding 维度或标签规则。
- `forward_ic_time(x, p)` 统一调用预测。主动采样还依赖具体方法所需的特征或梯度，见[兼容范围](#sampling)。
- 模型输入采用统一编码后的 `float32`；磁盘存储物理初值 `y_init` 的 `float64` 不代表模型以 `float64` 训练。

## 3. 路线二科研账本与榜单

- [神经算子交接入口](research/README.md) · [研究主记录（M01–M04）](research/journal.md) · [当前状态 JSON](research/current_state.json) · [证据清单](research/evidence_manifest.json)
- [神经算子榜单与历史参考](LEADERBOARD.md)

<a id="history"></a>

## 4. 历史技术档案

- [选型审计](notes/BASELINE_SELECTION_AUDIT.md) · [KAN 等适配](notes/BASELINE_SELECTION_AUDIT.md#operatorfree) · [12 月候选清单](notes/BASELINE_SELECTION_AUDIT.md#candidates) · [来源哈希](notes/BASELINE_SELECTION_AUDIT.json)
- [模型全景](notes/GUIDE_SNAPSHOT_1_ARCHITECTURE_AND_MODELS.md) · [坏例与 ICHFO 设计](notes/OPERATOR_DESIGN_AND_BADCASES_2026-10-30.md)
- [关系图来源](notes/YEAST_GRAPH_SOURCE_CONTRACT_2026-10-18.md) · [六关系与 27 模块修复](notes/GRAPH_RELATION_MODULE_FIX_2026-10-19.md)

## 5. 扩展与加载要求

- 标准 baseline 只允许必要输入输出适配，不得加入原论文没有的图先验或参数调制机制后沿用原名；SC-FNO 要求严格匹配的灵敏度监督 sidecar。
- checkpoint 加载统一通过 `utils/evaluation/checkpoints.py`，严格校验归一化统计量、维度与 `system_id`。

<a id="sampling"></a>

## M04 跨架构主动采样兼容性审计与待办

2026-12-27 · **暂缓实施**。当前主线是[采样算法创新](../sampling/research/README.md)，沿用 [LHS51 采样协议](../sampling/GUIDE.md)和 FNO-192。以下待办不阻塞该主线，不触发已有实验重跑。后续明确恢复跨架构工作时再处理。

[神经网络独立训练协议](PAPER_V1.md)已完成九类十配置的合成验证。独立训练、采样时的模型构造、选样接口和完整多轮实验分别验收。下表仅记录此前 CPU 合成接口检查，未验证正式训练效果。

### 已查明的兼容范围

用 paper_v1 构造十个配置，使用 141 个参数、39 个初值、500 个时间点，8 个候选、4 个训练输入、预算 2。直接调用六个池选器共 60 组。Random、Top-K、Power 的 30 组均可返回合法 ID。双成员使用独立初始化，未训练。COMPASS 另测特征提取，未执行完整控制器。

|配置|LCMD-LL 与 Lev-LL|NTK-MinVar-LL|COMPASS 特征|
|---|---|---|---|
|FNO-192、FNO-48|通过|通过|可提取|
|MLP(t)、DeepONet、Transolver|缺少接口|拒绝非 FNO|缺少接口|
|FEDONet|能执行，特征退化|拒绝非 FNO|同网格候选特征差为零|
|Laplace NO、SAOT|通过|拒绝非 FNO|可提取|
|hpFNOx、CoEvol-NO|能执行，特征定义待审|拒绝非 FNO|可提取，定义待审|

Random-Generate、Breed、OGAS、HGGS-Full-Z 仅做源码审查。生成、损失反馈、辅助训练、阶段恢复和重载仍需集成验证。未逐一验证全部历史采样方法。

### 恢复工作时的整改顺序

P0–P2 仅表示跨架构工作内部优先级。以下各项均未实施。

#### P0 模型身份与候选特征

- [ ] 让[持续训练](../../utils/sampling/continual/runner.py#L251)和[普通轮次及辅助训练](../../utils/sampling/benchmark/rounds.py#L67)显式传递 paper_v1。现有路径默认 legacy，DeepONet、hpFNOx、SAOT、CoEvol-NO 即使同尺寸同种子也观察到输出差异。
- [ ] 从[正式架构表](../../models/baselines/__init__.py#L40)读取宽度、层数和模态，避免仅改模型名就继承[采样默认值](../../utils/sampling/benchmark/protocol.py#L15) 192/4/24。
- [ ] CUDA 训练沿用 BF16 mixed，Laplace NO 整网 FP32，保留局部精度保护。同步检查辅助模型、恢复训练和评估。
- [ ] 修复 [FEDONet](../../models/baselines/fedonet.py#L32) 仅返回时间基的问题。验证 Branch 或联合表示能区分同时间网格下的参数与初值变化。
- [ ] 为 MLP、DeepONet、Transolver 暴露[采样特征接口](../../utils/evaluation/checkpoints.py#L134)。候选位置分别为输出前隐藏层、Branch、输出前 token。验证预测不变、特征有限且随条件变化。
- [ ] 消除[队列输出路径](../../scripts/launch/run_common_rounds_gpu03.py#L108)中的固定 fno。核对模型名、结构、profile、精度、结果目录与检查点身份，保留旧 FNO 结果。对不支持的组合在训练前报错。

#### P1 数学定义和集成验证

- [ ] 核查 [hpFNOx 变量平均](../../models/baselines/hp_fnox.py#L215)对变量信息的影响，以及 [CoEvol-NO](../../models/baselines/coevol_no.py#L65) 返回的 token 与最终线性层输入的区别。
- [ ] 按输出头推导 [NTK-MinVar](../../utils/sampling/baseline/ntk_minvar.py#L82)，明确参数子集、偏置、跨变量共享和归约方式。逐模型对照显式 Jacobian 迹核，验证后再开放对应组合。
- [ ] 十个配置逐一验证 [COMPASS](../../utils/sampling/ours/compass/scoring.py#L30) 的训练侧特征、候选特征、轨迹摘要和实际选样，检查退化与标签隔离。
- [ ] 合成集成验证四种生成方法，覆盖训练损失反馈、HGGS 辅助模型、阶段保存与恢复、预算和结果身份。

#### P2 历史方法

- [ ] 盘点[回归梯度](../../utils/sampling/baseline/regression.py#L82)及[动态采样](../../utils/sampling/dynamic/runner.py#L31)等 FNO 专用路径。按需适配并对照逐样本自动微分，保留未支持组合的明确限制。
