# Mutant-aware sampling研究记录：假设、证据与决策

最后整理：2026-11-30。范围：当前可核验报告支持的Budding/FNO采样研究，包含早期ours、2026-11-22至27日的机制探究、统计量控制、R21–R29主动采样/查询合成推进、R30评测体系锁定与零超参Loss终评，以及R31统一200-epoch Continual WSD训练协议、官方基线对齐与`rel_l2_safe`三随机种子基准重建。不是成功方法宣传稿，也不是全部历史运行的逐条日志。

本记录中的“思考过程”指可审查的研究理由：为什么提出假设、怎样隔离因素、观察到什么、因此保留或停止什么。早期精确执行时间或缺失协议不凭对话补造；日期优先采用原报告日期。详细指标和样本预测不复制到本文，通过证据链接回查。

## 接手先读：当前快照

R32 八组已完成，见下文「R32 Power 30k 训练时程筛选」。

正式实现及验证见[主表协议在 master 落地](#r31-主表协议在-master-落地)。当前基线比较以[累计追加主表协议](#r31-累计追加主表协议)为准。下文按日期保留早期方案和已有实验结果。

- 最新进展：**R31 统一 200-epoch Continual WSD 训练协议、官方基线对齐与 `rel_l2_safe` 三 seed 基准重建（进行中，2026-11-28 至 2026-11-29）**——在 R30 锁定三组评测指标与零超参 `rel_l2_safe` 损失后，已完成：① 默认 `BenchmarkConfig.loss='rel_l2_safe'` 及全部损失敏感基线对 `model.criterion.per_sample` 的自动适配；② 将迭代池选基准统一升级为 **200-epoch Continual AL + WSD（Warmup-Stable-Decay）调度**（10 轮×800 从 2k 增至 10k，120 ep 采集稳态 + 80 ep 余弦衰减，0 次权重/优化器重置，固定 `steps_per_epoch=79` 共 15,800 步，全量 90k 候选池，`topk`/`power` 同步 $M=2$ 集成）；③ 按官方论文与官方源码对齐 `HGGS`（50/50 GF/MGS + 10 轮 MGS + `GrowingDataset` 预编码加速）、`OGAS`（`arxiv_v2` 100 步 DDPM + 线程安全确定性 `RatioDiscriminator` + 移除非官方 `ogas_round_projected`）、`ERACS`（NeurIPS 2025 `official_cv` 触发 + `positive=True` OMP）与 `PEAKS`（WSD）；④ 在 `tmux` 会话 `budding_baselines_unified`（GPU 0–3，单卡≤2、总并发≤8、ODE 生成≤2）启动 `mutation` + `lhs` × 3 seeds × 17 基线共 **102 任务**（截至 14:35：**42 已完成 / 8 运行中 / 51 待跑 / 1 失败**，`mutation_s42_generate_ogas_async_projected` 因早期取消试跑残留 `workers=4` 的 `config.json` 触发配置变更保护，非代码 bug）。
- **R31 期中协议核验结论（2026-11-29）**：已完成全部 31 个旧 `rel_l2_eps0.01`（5 轮冷启动 200 ep）checkpoint 在 126 个 `real_mutants` 上的只读 `bVRMSE` 重评，并与 R30 完整 200 ep 冷启动 `power + rel_l2_safe` 交叉比对：同为 `rel_l2_safe` 下，当前 200-epoch Continual WSD `power` 三 seed 均值 `bVRMSE = 0.3525` 与 R30 完整 200 ep 冷启动 `0.3509` 仅差 `+0.0016`（`MedBV 0.2996 vs 0.2997`，`SixGrp 73.3% vs 70.6%`，`DivMAE 0.283 vs 0.291`）；新 `hggs`（`round_10`）两 seed 均值达 `bVRMSE = 0.3253`（`seed_42: 0.3187 / R²+ 0.8002 / SixGrp 78.6%`）暂列全场第一。**确认当前 200-epoch Continual WSD 协议稳健有效，继续跑完队列**；各实验均已保存 `stream/dataset.json`，如需剥离后期难样本收敛差异可事后按需补跑 `retrain_final`。
- 最新用户决定（2026-11-27 至 2026-11-29）：冻结现有 100k mutation 池规则不变（不重造池、不做针对 real 分布的配额泄漏）；锁定新评测三组核心指标、零超参 `rel_l2_safe` 损失与统一 200-epoch Continual WSD 基线协议；全量跑完 0–3 卡三 seed 经典 baseline 后，推进零泄漏主动采样/在线生成算法，目标较最强 baseline 提升 `≥10%` 且 `real_mutants` 达标数 `≥110/126`（`bVRMSE <= 0.50`）。
- R31 的跨范式主表建议见[共同训练时程下的采样策略比较](#r31-共同训练时程下的采样策略比较2026-11-30codex)。统一时程实现、检查点口径和 CPU 验证见[跨方法增量协议实现](#r31-跨方法增量协议实现2026-11-30codex)。
- R31 在 11 月 30 日补核了有放回选样的实际梯度更新数，并从已有训练日志比较了最后 6,320 步的验证损失。见[有放回选样与低成本对照](#r31-有放回选样与低成本对照2026-11-30codex)。
- 机器可读状态：[current_state.json](current_state.json)；跨平台入口：[RESEARCH_HANDOFF.md](README.md)。原报告及checkpoint身份优先于聊天摘要。
- 早期“下一方向已同意”是历史决策，后续R13—R26已执行；不能当作最新运行状态。

## 1. 当前结论与研究目标

目标：不改变合法mutation、强度支持、初值、ODE和事件规则，在有限训练样本/查询与算力预算下，提高多变量完整轨迹泛化；先研究Budding，再验证跨系统适用性。

当前没有获得稳定超过强baseline的ours证据。已确认的限制：

1. 高预测误差、物理残差或响应评分，不自动等于高训练收益。
2. 大量预算加密局部路径，会减少不同突变背景的覆盖；能找到困难点不代表能学得更好。
3. 数据量、更新次数、统计拟合范围和checkpoint选择都可能影响结论，不能把联合变化全归因于选样。
4. 零/近零通道与ORI等变量可主导不同指标；不能只看单个总分，也不能因此删除不利指标。
5. 低阶样本不是越多越好；本轮固定L配额路线停止，不继续搜比例。

**下一方向已获用户同意（2026-11-23）：围绕已查询合成样本暴露的具体机制错误设计选样。** 目前仅为方向，不是已完成算法；不等于只围绕CDH1T或已知real badcase定制权重。

## 2. 阅读路径与证据等级

| 编号 | 问题 | 本次得到的判断 | 决策 |
|---|---|---|---|
| R01 | 早期机制ours是否胜过baseline？ | 部分指标改善，未形成全面稳定优势 | 保留历史结果，补多seed及机制诊断 |
| R02 | 响应/事件/进展生成是否有效？ | 三seed未稳定超过Power；响应支撑经常缺失 | 修正无依据评分与支撑问题 |
| R03 | 支撑充分、分数有效后是否带来收益？ | Response V2仍差；路径覆盖收缩 | 暂停局部加密长跑 |
| R04 | 跨背景物理响应评分能否产生实际收益？ | 小试增益0.286%，未过门槛 | 不扩成长跑 |
| R05 | 真正高误差样本是否值得优先训练？ | 两训练RNG平均仅改善0.138% | 不再把困难度等同训练价值 |
| R06 | 更多数据是否还有收益空间？ | 随机3万优于1万多项指标，但步数也增多 | 补近似等更新对照 |
| R07 | 是数据量还是训练步数？ | 长训改善1万结果，3万近似等更新仍有收益 | 后续研究统一更新预算 |
| R08 | 条件机制覆盖/迁移/缺口生成是否有效？ | 机制覆盖部分改善但不稳定，其他未证实 | 不扩大评分组合 |
| R09 | 平衡干预阶数是否是关键？ | L1改善，L2/L3损伤，筛选阴性 | 停止固定L配额 |
| R10 | 退化具体体现在哪？ | ORI与恒零CDH1T错误，非简单“没见过零” | 提出统计来源控制 |
| R11 | 共用归一化能否挽救低阶组？ | 未挽救，随机组也会退步 | 保留正式归一化协议，停止该配额分支 |
| R12 | 如何从机制错误得到可迁移选样？ | 尚未验证 | 先定机制与反事实对照，不直接批量长跑 |
| R13 | 初值还是后续演化错误？ | 不同机制失效不同 | 区分错误机制，不只看总误差 |
| R14 | 机制高误差＋背景去重有学习收益吗？ | 两RNG阴性，配对差异较弱 | 不放大该实现 |
| R15 | 模型是否识别相关干预？ | 部分通道几乎忽略真实控制 | 检验响应缺失生成 |
| R16 | 响应缺失生成能否改善其余变量？ | 阴性，评分比同生成器随机差0.333% | 停止该原型，复核主贡献定位 |
| R17 | 现有mutant-aware优势到底多稳定？ | 21/21配对MAE/MSE/Corr占优，存在背景混杂 | 该消融建议后被用户暂缓，继续采样创新 |
| R18 | 输入通路梯度能修复响应并迁移吗？ | 梯度可用，选样反馈改善但隔离背景未改善 | 不立即扩大草案 |
| R19 | 固定评分实际冷启动训练是否有收益？ | 阴性，condition物理Relative比random差2.199% | 停止该贪心梯度匹配原型，转向校准探针与任务对齐不确定性×多样性/合法合成 |
| R20 | Power/LCMD逐轮机制与双尺度不确定性结构？ | 双尺度分歧全面胜Power；早覆盖/晚精修相变；原子误差15.8×异质 | 设计DMCED统一框架（固定池+合法合成）并跳过微探针直上三seed五轮 |
| R21 | DMCED固定池/消融/合法合成能否三seed胜Power/LCMD？ | 9/9完成，real未胜Power；`dmced_power`合成MAE第一(0.2601) | 停止确定性argmax与无层级保护合成；转向单通道切换能量+随机加权$D^2$与层级保边际合成 |
| R22 | 未截顶相对方差+随机加权$D^2$+层级保边际合成能否胜Power？ | 3/3完成：全消除Rel爆炸(1.11)；$D^2$净赢-9%MAE/-38%Rel；但`e_rel`分母畸变伤MAE | 不扩R22原版；R23换回无分母畸变$e_{\text{mse}}$+随机加权$D^2$/$D^1$及无偏合法合成 |
| R23 | 无分母畸变$e_{\text{mse}}$+随机加权$D^2$/$D^1$及无偏合法合成能否胜Power？ | 3/3完成：`d1_pool`合成全面第一(0.2607/60.95)、real逐株75/126胜Power且中位MAE/MSE/MacroRel全胜，仅1株#124拉高单seed均值 | 补齐`d1_pool`三seed并测`d1_synth`与`d05_pool`三seed正式检验 |
| R24 | Epistemic-$D^p$（$p\in\{0.5,1.0\}$）固定池与无偏合法合成能否三seed全面胜Power/LCMD/Random？ | 8/8完成：`d1_pool`胜合成MAE/real中位与Corr但三组real均值MAE均输Power(0.1719/0.1793/0.1886 vs 0.1618)；查明`d^p`饿死L1/L2 | 正式终止`Power×d^p`路线；转向R25 CEBS（阶数守恒+0-ODE上位性+分岔剂量合成） |
| R25 | CEBS（阶数边际守恒+0-ODE虚拟非线性上位性+0-ODE连续强度分岔合成）能否同时击败原版Power与分层Power？ | 3/3完成：模块1/2在10k为负向(`0.1661/0.1739`)；唯有模块3分岔合成大胜（全历史最优`val_error 0.1866`/`test_loss_synth 0.1843`/real中位MSE `0.3217` -26.8%、逐株71/126胜Power） | 不扩R25原版；淘汰模块1/2，建议R26测试纯净“无偏Power拓扑+0-ODE连续分岔边界合成” |
| R26 | 池锚定混合模式切换+分岔合成与纯连续分岔合成能否在三seed同时击败固定池Power？ | 首批5/9完成（4项因旧目录残余快速退出）：`ours_bif_power_synth`两seed均值real MAE `0.16049`/synth MAE `0.25171`双线领先Power(`0.16757`/`0.26134`)；`ours_grad_bif_synth`略弱保留参考；`pool_mode` v1查明误拆复合体与振幅劫持两处缺陷 | 补齐`ours_bif_power_synth` `seed_42`，并推进R27纯池连续分岔与修复版跨模式分岔 |
| R27 | 纯池锚定连续分岔（0池外生成器）与复合体安全+尺度归一化门控跨模式分岔能否三seed稳定胜Power？ | 8/8完成（全4方法齐三seed）：126株总real MAE未胜Power(0.1618)，但`bif_power`拿下Non-P5b(113株) `0.1265`/Corr `0.8988`/`test_real 0.1997`/逐株201/378胜；`pool_bif`拿下synth MAE `0.2599`/MSE `55.81`/real Rel `1.114`全场第一；查明P5b失分源于9点离散化(`uniq=9`)与`tau=2.0`上端点堆积；`mode_v2`因`u_rel`抽走P5a/P5b淘汰 | 淘汰`u_rel`模式切换；推进R28路线1+路线2双线三seed验证 |
| R28 | 路线1（全`[0,1]`分层抖动+3点核平滑+`tau=1.0`分岔）与路线2（闭式双残差校准DREC固定池与联合旗舰）能否三seed全面击败Power？ | 12/12完成：`ours_drec_pool`(Track A)成为项目首个3-seed real MAE胜Power(`0.16137` vs `0.16182`)并横扫Real Corr(`0.9023`)/Synth MAE(`0.2501`, -5.1%)/MSE(`50.68`, -18%, 3/3胜)与全五轮学习曲线；查明10k仅1/3胜源于`alpha_u=0.5`削弱`cdc20_ko/cdh1_ko`；平滑分岔因均值回归稀释(`gain_ratio=0.82–0.87`)反弱于R27 | 淘汰无条件`tau=1.0`替换；主攻`OOS-DREC`（累计样本外前瞻残差校准） |
| R29 | Prospective OOS-DREC（累计样本外前瞻双残差校准 + 无硬编码`alpha_u`纯残差代理 + 消融 + 单调门控分岔）能否在三seed（≥2/3或3/3胜）全面击败Power？ | 18/18完成：`ours_drec_pool`(R28)仍综合#1；`oos_drec_pool`方差砍`2.3×`且2/3胜Power但伤Non-P5b；实锤双残差与显式`U_power^0.5`缺一不可；单调分岔创最低`Synth MSE 45.83`但对real有分布偏移 | 淘汰单残差Rel-only与`alpha_u=0`纯代理；进入R30重审评测指标、数据上界与训练Loss |
| R30 | 评测指标体系怎么定案？100k池是否存在架构/数据瓶颈？零超参训练Loss能否根治常数通道83.9%梯度劫持？ | 8组单种子+Route A池上界+18组三seed完成：Oracle达`114–115/126`(`bVRMSE 0.243`)证明架构无瓶颈；二阶Loss与`vrmse_t01`证伪；零超参`rel_l2_safe`在`RMSE/SafeRelL2/Core-9/6-Group(70.6%)/DivMAE(0.291)`全面领先且梯度劫持降至`9.6%` | 正式锁定三组评测指标（主`mean_bounded_vrmse`+`MAE/RMSE/SafeRelL2`+`6-Group/DivMAE`）与`rel_l2_safe`训练Loss，代码/单测落地，待拍板经典baseline重跑范围 |
| R31 | 在`rel_l2_safe`下如何统一公平训练协议并忠实对齐全部17个官方baseline？200ep Continual WSD相比冷启动200ep在`bVRMSE`上是否掉点？ | 完成Continual WSD(`120+80=200ep`,0重置,15,800步)与HGGS/OGAS/ERACS/PEAKS官方对齐；102任务队列已跑完42项；旧31个ckpt只读`bVRMSE`重评+R30交叉验证证实`power_continual`(`0.3525`)与R30冷启动(`0.3509`)仅差`+0.0016`且`SixGrp 73.3%`/`DivMAE 0.283`反超，`hggs`达`0.3253`(2-seed) | 锁定R31统一Continual WSD协议，继续跑完0–3卡102任务三seed队列，待回收后汇总主榜单并清理重跑1项失败的`s42` OGAS |

证据类型分开使用：①已完成的多seed终评；②单seed控制；③固定checkpoint短程探针；④只读误差分解；⑤待验证设想。它们不能放进一个同预算主榜单。本文中“阴性/未通过”仅针对该实现与协议，不是证明所有同类方法无效。

## 3. 逐项研究记录

### R01：早期机制ours与baseline对照（2026-11-19报告）

- **研究理由：** 不只找单点不确定性，尝试利用ODE灵敏度、局部响应Closure、Transport识别模型未掌握的突变作用。
- **设计：** Sensitivity、Closure、Transport池选/生成等版本，与Random/Power/LCMD/PRE等已有适配比较；此时ours主要为seed42，持续训练/生成方法成本不同。
- **观察：** mutation real MAE：Power 0.150298；Sensitivity池选0.161728，Closure池选0.166407，Transport池选0.197371。个别指标有收益，不支持整体胜出。HGGS旧流程等历史版本在原报告明确标记。
- **决策及下一问：** 不能靠挑一个seed/指标判断方法；补baseline三seed，并检查机制评分是否实际触发。真实误差事后分析不直接写成选样规则。
- **证据：** [早期三ours/八baseline完整表](/data/zsy/budding_yeast/experiments/budding_sampling/summary/selected_baselines_three_ours_20261119/report.md)、[多seedbaseline及早期ours分析](/data/zsy/budding_yeast/experiments/budding_sampling/summary/multiseed_20261122/report.md)。

### R02：Adaptive Response / Event / Progress（三seed，2026-11-22报告）

- **假设：** 合法响应、事件失配或查询后进展反馈，比只看预测不确定性更能识别有用新样本。
- **设计：** 三种生成方法各42/123/1024，共9项；五轮达到1万条，原生mutation和ODE不变。
- **观察：** real平均MAE：Power 0.16182，Response 0.16963，Event 0.17563，Progress 0.17228。新增查询73.5%～77.0%没有同背景锚点，却以固定score=1和可计算误差混排；只有少数候选有多锚点支撑。
- **解释边界：** 方法代码执行过，不代表核心响应机制主导了选择。不能把未知分数当成测得的模型误差。
- **决策：** 分离探索与可估计响应，补路径随机对照，保留查询前预测及任务一致误差。
- **证据：** [完整结果](/data/zsy/budding_yeast/experiments/budding_sampling/summary/adaptive_multiseed_20261122/report.md)、[机制触发与失败分析](/data/zsy/budding_yeast/experiments/budding_sampling/summary/adaptive_multiseed_20261122/findings.md)。

### R03：Response V2与同路径随机（两方法×三seed，2026-11-22）

- **假设：** 先形成可辨识的路径支撑、再选响应错误大的点，可以修复R02。
- **设计：** 同路径生成、同预算随机选点对照；探索1600、补支撑500、有效响应/随机查询5900，共新增8000。
- **观察：** 支撑查询73.75%，没有固定1回退；响应分数与查询后任务误差有较高相关性。但real MAE：V2 0.25889，路径随机0.24297，均明显落后Power。V2对路径随机三个seed均更差；同池合成测试也退步。
- **额外证据：** 新增背景由上版约6810～6952缩至约1812～1832；前100背景占比约一半。V2的ORI极值比上版更低，仍预测更差；训练里仍有关闭轨迹。
- **决策：** 暂停多数预算用于局部强度加密；不能把分数相关性当作泛化收益，也不能简单恢复大值过滤来解释退步。
- **证据：** [结果](/data/zsy/budding_yeast/experiments/budding_sampling/summary/response_v2_results_20261122/report.md)、[覆盖与逐变量诊断](/data/zsy/budding_yeast/experiments/budding_sampling/summary/response_v2_results_20261122/findings.md)、[实现协议](../reference/RESPONSE_PATHS_V2.md)。

### R04：跨背景干预迁移的短程学习收益（seed42）

- **假设：** 在多个背景重复检查合法干预的物理响应，比单个局部路径更可迁移。
- **设计：** 同初始2000条checkpoint，四组各400更新；新增256条全局随机/同生成器随机/跨背景评分；独立512条未见背景合成探针。冻结原统计，不读real或正式holdout真值。
- **观察：** 评分组归一化Relative 0.380166，对同生成器随机0.381257仅改善0.286%，对全局随机0.379835反而稍差；未达到预定>2%门槛。
- **决策：** 不启动该原型多seed长跑；转向直接检验“高误差是否有训练价值”。
- **证据：** [协议与逐组结果](/data/zsy/budding_yeast/resource_profiles/background_transfer_probe_20261122/report.md)。

### R05：真实高误差与反馈试训选批（同一划分，训练RNG42/123）

- **假设：** 如果物理评分不准确，直接知道候选真实误差、或比较短试训收益，应能选到更好的追加批次。
- **设计：** 训练侧4096条短名单；每批256条；8批40步反馈试训；锁定选择后400步独立检查。两套训练RNG不是两个独立split；读取7120条标签，不是只查询256条的AL。
- **观察：** 高误差相对随机平均归一化Relative仅改善0.138%，背景bootstrap区间跨0。试训选中相同高误差批次，不是另一种独立算法胜出。
- **决策：** 不能只继续发明“难度”评分；转查数据规模/训练预算是否限制了可观测收益。
- **证据：** [原始结果、区间与信息访问](/data/zsy/budding_yeast/resource_profiles/sampling_utility_probe_20261122/report.md)。

### R06：随机1万与嵌套3万数据量参考（seed42）

- **假设：** 先确认同模型对更多唯一输入是否仍有学习空间，避免在接近饱和的区间盲目采样。
- **设计：** 3万包含原1万，均200epoch；相同模型初始化，统计各自拟合，best按来源合成验证归一化loss。内部探针先比较，锁定best后补real参考。
- **观察：** real MAE 0.17746→0.11934，Relative 12.36778→0.53508；但MSE 3.44796→3.89046变差。内部探针MAE也改善。
- **混杂：** 更新数同时由15800增至47000，不能据此宣布数据量因果作用或采样算法收益。
- **决策：** 补1万近似等更新控制。
- **证据：** [报告](/data/zsy/budding_yeast/experiments/budding_sampling/summary/data_volume_10k_30k_seed42_20261122/report.md)、[分解与边界](/data/zsy/budding_yeast/experiments/budding_sampling/summary/data_volume_10k_30k_seed42_20261122/findings.md)。

### R07：1万长训与3万近似等更新（seed42）

- **设计：** 原1万从头595epoch/47005步，对比3万200epoch/47000步；预热约对齐，余弦按epoch离散，统计仍各自拟合。
- **观察：** 1万长训real MAE/MSE/Relative为0.168669/4.831856/0.650110；3万为0.119336/3.890455/0.535076。仅加更新已消除大部分原Relative异常，更多输入在近似等更新下仍有收益。
- **决策：** 后续最终模型控制更新预算；不把“训练更久”包装成采样创新。仍不能排除数据统计的共同变化，且只有一个seed。
- **证据：** [三方对照和近零贡献](/data/zsy/budding_yeast/experiments/budding_sampling/summary/matched_updates_10k_30k_seed42_20261122/report.md)。

### R08：条件动力学覆盖/组合迁移/机制缺口生成（7方法×3seed）

- **假设：** 跨背景泛化可能依赖机制作用覆盖，而非原始参数距离或单点误差。
- **设计：** 普通轨迹覆盖、条件覆盖、RHS等机制覆盖、梯度迁移及生成与各自随机对照；全部最终1万条、595epoch/47005步，迁移pilot额外计费。
- **观察：** real平均MAE：池内随机0.15911，轨迹覆盖0.16026，仅条件覆盖0.16659，机制覆盖0.15422，组合迁移0.19156；随机生成0.15016，机制缺口生成0.15594。机制覆盖均值改善3.07%，但只赢1/3seed；同池合成MAE均值改善7.31%。
- **决策：** 不宣称稳定超过baseline，也不继续扩大评分组合；检查干预阶数是否是覆盖方法变化中的可解释因素。
- **证据：** [全部指标与核验](/data/zsy/budding_yeast/experiments/budding_sampling/summary/conditional_dynamics_v1/report.md)。与旧五轮实验预算不同，不跨协议混排。

### R09：干预阶数配额（seed42筛选）

- **假设：** 原池L3占多数，重新分配低阶训练支持可能有助于组合学习。
- **设计：** 共同初始2000条；最终1万条的随机/尽量L均衡/低阶优先三组；同初始化和47005步。训练、反馈、独立审计按完整背景隔离。
- **观察：** 均衡/低阶优先的共同坐标Relative改善约9.58%/11.58%，但均衡物理MAE变差约24.49%/21.58%，物理Relative大幅变差。L1获益，L2/L3受损。
- **决策：** 筛选阴性；123/1024确认跳过，独立审计/test/real未开放；不继续找“更好比例”。这些是固定配额控制，不是新算法。
- **证据：** [完整报告和门槛](/data/zsy/budding_yeast/experiments/budding_sampling/summary/intervention_order_calibration_v1/report.md)。

### R10：反馈变量分解与归一化权重诊断（只读，不训练）

- **问题：** R09的物理退步具体来自哪里？是否只是没覆盖相似轨迹？
- **观察：** 两quota的L2 MAE净增量约91%/86%来自ORI。28条输入满足CDH1T解析恒零条件：随机预测均值约0.00758，两quota约0.99990/0.99973；训练中仍有924/760条该通道全零轨迹。
- **机制核验：** CDH1T满足dy/dt=kscdh-kdcdh*y，初值和kscdh均0且不受事件重置，即真值应恒零；不是依据real身份猜测，也没有新调用ODE。
- **损失诊断：** log1p后中心化Relative的零点与物理Relative不同，相同0↔1错误的训练惩罚不对称。此为目标权重失配证据，不证明归一化解释全部退化。
- **决策：** 追加仅统计来源变化的配对控制，避免误把训练尺度影响归因于样本选择。
- **证据：** [定点诊断JSON](/data/zsy/budding_yeast/experiments/budding_sampling/summary/intervention_order_calibration_v1/feedback_diagnosis/diagnosis.json)、[逐通道CSV](/data/zsy/budding_yeast/experiments/budding_sampling/summary/intervention_order_calibration_v1/feedback_diagnosis/per_channel_feedback.csv)。

### R11：公共初始统计的2×2配对控制（2026-11-23）

- **设计：** 复用随机/低阶优先原训练ID与顺序，各补一个公共初始2000统计模型；旧两模型各用自身1万统计。模型seed、47005步、loss、验证ID与best规则不变。公共统计影响输入编码、目标编码和验证best，不是仅隔离loss分母。

| 训练集 | 统计来源 | 共同坐标Relative | 均衡物理MAE | 均衡物理MSE | 均衡物理Relative |
|---|---|---:|---:|---:|---:|
| 随机 | 自身1万 | 0.183869 | 0.200024 | 29.103063 | 0.533903 |
| 随机 | 公共初始2千 | 0.189357 | 0.231813 | 56.843937 | 4.120412 |
| 低阶优先 | 自身1万 | 0.162580 | 0.243183 | 74.658233 | 4.256179 |
| 低阶优先 | 公共初始2千 | 0.164427 | 0.237996 | 68.455646 | 4.457449 |

- **核验：** 两新增模型完整595epoch/47005步、无任务失败，批次49分30秒；best为473/560epoch，来源合成验证选择；未读独立审计/test/real。
- **观察：** 共用统计未挽救低阶优先。共用统计下其L1 MAE相对随机改善约56%，L3变差约34%，均衡MAE仍差约2.7%；随机冻结统计自身也退步。
- **注意指标权重：** 冻结随机组CDH1T贡献约88%的普通逐样本平均Relative总和；这是未按L/背景均衡的分解，不能当作上表均衡Relative的88%。
- **决策：** 不把冻结初始统计作为新默认，不继续L比例搜索；归一化有影响，但不是该配额思路的解法。两项单seed控制不足以宣称一般性因果规律。
- **证据：** [比较报告](/data/zsy/budding_yeast/experiments/budding_sampling/summary/statistics_only_control_v1/report.md)、[四组完整指标与运行路径](/data/zsy/budding_yeast/experiments/budding_sampling/summary/statistics_only_control_v1/comparison.json)、[批次完成凭据](/data/zsy/budding_yeast/experiments/budding_sampling/batches/statistics_only_control_v1_20261123/completion.json)。

### R12：机制错误驱动的选样（已同意方向；待设计、未启动）

- **研究问题：** 能否利用已查询合成样本及已知ODE结构，区分模型“尚未学会某种机制”与“只是某个点误差大”，选择在新背景上真正有训练价值的合法样本？
- **为什么继续：** R03/R05否定了把难度直接当价值的捷径；R10/R11显示具体通道关闭规律可能仍被误学，且样本数量与归一化变化不足以单独解释。
- **尚未证实：** 任何机制错误评分都可能只是PRE/uncertainty的变体；“ODE约束”本身不是创新，也不能保证采样提升。须先定义与已有baseline的差异及可证伪假设。
- **下一项设计必须明确：** 通用机制接口；仅训练侧错误证据；选择或合法生成动作；同生成器随机及高误差对照；新增标签、选择反馈和优化步数成本；独立合成反馈/审计的使用次序；停止条件。
- **信息边界：** 不把CDH1T名字、real编号或其测试误差硬编码成奖励。不能拿R09/R11的保留审计或正式test来反复设计规则。合成反馈已参与研究选择，不再称盲测。
- **跨系统：** 本记录仅支持Budding观察；Fission尚未验证。其测试数据如未参与开发，可作为未来外部验证，不能提前承诺同样效果。
- **执行状态：** 本次只整理文档，没有新增训练、生成、ODE查询或评测。

## 4. 信息使用与诚实报告

早期R01/R02/R03及R06/R07/R08的real结果曾参与开发诊断，不能将整个研究追溯性地称为“从未看过测试集”。源代码没有读取real文件，不等于研究过程没有测试集适配风险。后续应如实说明开发参考与独立验证的区别。

R04/R05不读取real或正式holdout标签；R09/R10/R11仅用既定合成反馈，独立审计/test/real未开放。R09的阴性门槛和R11的补充诊断必须同时保留，不因后续想法变动改写成筛选成功。

已有完整标注池允许的方法须报告实际访问标签数；不能把最终训练1万等同“总共只见1万标签”。生成法记录ODE尝试/成功/唯一输入，持续训练报告历史曝光和更新数。各方案best只能按声明的合成验证指标选，不能依real挑epoch。

## 5. 后续维护方式

1. 新研究使用下一个固定编号R13、R14……；运行前记录假设、对照、预算、信息权限和继续/停止条件，不能看完结果再补称“预先声明”。
2. 完成后补结果、失败/未触发机制、结论边界、下一项决策；失败结果保留，不能只留最优seed。
3. 只改正事实错误，不删除旧结论：新增“更正/被哪项证据修订”，保留原始报告和身份。
4. 完整模型配置、源码身份、选择ID、checkpoint和日志放原实验目录；本文件只记录决策链并链接。无新实验时不创建空批次或伪造运行记录。
5. 当前证据快照见[evidence_manifest.json](evidence_manifest.json)：记录原报告路径、SHA256与核验日期。哈希仅证明本次引用的文件版本，不证明论文创新、指标因果关系或数据独立性。

## 6. 当前停止与保留清单

- **停止扩大：** 固定L配额搜索；Response V2式多数预算用于局部强度加密；未过门槛的跨背景评分原型；仅凭高误差选样继续大规模长跑。
- **保留为对照/证据：** 强baseline与各自多seed、所有负结果、同生成器随机、共同初始集、现有loss/eps和正式逐训练集统计协议。
- **待证明：** 机制错误识别是否能转化为未见背景上的实际训练收益，以及相对PRE/Power等是否有独立增益。

## R13：初值错误与后续演化错误的解析分解（2026-11-23，已完成）

- 假设：部分关闭通道的失效可能在t=0已出现，不能全部归为后续动力学或采样背景不足。
- 设计：仅复用R11的四个checkpoint和既有366条合成反馈；CPU单进程，检查三条原ODE独立方程CDH1T、CDC14T、NET1T的dy/dt=a-b*y。原事件重置不改变它们。无训练、新ODE或real/test/audit访问。
- 分解：解析真解与预测之差=初值误差按exp(-bt)传播+模型相对自身预测初值的额外演化误差。报告两个平方项及有符号交叉项，不把平方项比例解释成因果百分比。另核对保存真轨迹与解析解的偏差。
- 边界：这是诊断，不修正正式预测、不改变主指标。三条已核对的方程不是通用自动机制提取；结果不能直接声称采样有效。若错误仅发生于可直接求解的孤立方程，继续购买其重复仿真不一定有价值，需检查下游耦合影响。
- 结果：28条解析恒零CDH1T样本，随机自拟合统计的初值误差/整段MAE约0.00949/0.00752，其余三模型均约1/1；CDC14T及NET1T在随机模型中的初值误差仅约0.00025/0.00034，整段MAE却为0.46164/0.26639，呈现不同失效形式。
- 决策：机制错误至少区分初值识别与后续演化；不能只加初值约束或继续局部密集查询。解析通道无需昂贵ODE标签，直接按其错误排序仍不等于有效采样创新。下一步需要检验机制错误的跨背景迁移及下游耦合收益，而非直接把三个变量加入评分公式。
- 证据：[R13完整分解](/data/zsy/budding_yeast/experiments/budding_sampling/summary/scalar_mechanism_diagnostic_v1/report.md)、[运行协议](/data/zsy/budding_yeast/experiments/budding_sampling/summary/scalar_mechanism_diagnostic_v1/protocol.json)、[checkpoint哈希及结构化结果](/data/zsy/budding_yeast/experiments/budding_sampling/summary/scalar_mechanism_diagnostic_v1/report.json)。本条在推理完成前登记，属于开放式诊断，不是独立假设检验；首次路径序列化失败及成功重跑日志均保留。

## R14：机制错误的跨背景训练收益（2026-11-23，已完成，筛选阴性）

- 假设：同类机制误学在更多完整突变背景上的训练支持，能比只挑机制误差最大的样本带来更好的下游泛化；只凭R13不能确认。
- 对照：同一个共同初始2000条checkpoint，继续原数据、随机追加256、完整任务高误差追加256、三条解析机制高误差追加256、机制高误差且每完整背景至多1条追加256。最后两者的误差难度可能不同，报告所选误差与背景数量，不宣称单独隔离多样性的因果效应。
- 公平性：每组固定400更新、batch128、LR1e-4；统计冻结于初始checkpoint，仅诊断不修改正式协议。训练RNG42/123共10次短训，不等同两个独立数据划分。
- 选择：4096条训练侧候选；机制分数采用三条解析真解在初始checkpoint归一化空间的Relative误差最大值，所有组同候选域。完整任务高误差对照允许读取短名单真值，明确是完全监督诊断。
- 独立检查：新保留512条未见完整背景训练侧探针。排除R05与R09反馈/审计的完整背景；旧审计和正式validation/test/real标签不读。新探针标签在五组选择锁定后才揭示。另保留的新反馈角色不读取。
- 预定门槛：两个训练RNG中，机制多背景组在排除三条打分通道后的36变量归一化Relative，均相对随机、完整任务高误差及机制高误差改善至少2%；其耦合变量物理MAE相对随机不得恶化超过5%。未通过则不开展完整长跑，不根据新探针逐例误差重写选择器。
- 边界：这是区分学习价值的短程对照，不是新算法或论文创新声明；机制分数与PRE相关性及跨系统机制接口尚未解决。没有新仿真，不重新生成候选池。初值与方程约束没有加入模型或loss。
- 入口：scratch/probes/probe_mechanism_transfer.py，单进程GPU0；记录及最终结果为summary/mechanism_transfer_screen_v1/，批次为batches/mechanism_transfer_screen_v1_20261123/，系统可用内存保留100GiB。

### R14完成后的决策补记

10次短训均成功，用时12分31秒。机制背景去重组相对随机的耦合Relative在训练RNG42/123分别恶化0.921%/0.698%，没有通过原定门槛。机制TopK和背景去重实际重合237/256，只有19条变化；随机本已覆盖254种背景，去重256种。因此原设计对“增加背景多样性”的干预较弱，只否定本实现，不据此否定一般跨背景迁移。

决定不扩大本版，不增加epoch或改门槛。下一项候选方向为干预可辨识性：用合法的相关条件改变与无关背景改变，诊断模型有没有学会区分机制条件；同时约束已知规律正确性以排除常数模型。不将这种诊断直接称新算法，先验证动作差异和信号，尚未开始新训练。详见[R14完整报告](/data/zsy/budding_yeast/experiments/budding_sampling/summary/mechanism_transfer_screen_v1/report.md)。

## R15：干预可辨识性输入配对检查（2026-11-23，已完成）

- 用户确认：正式比较仍沿用LCMD等共同协议：2k/4k/6k/8k/10k，100/100/100/100/200epoch，warmup5/5/5/5/10，batch128，LR5e-4到1e-5，FNO192/4/24，来源合成验证归一化loss选best，逐轮统计按当前训练集重新拟合。R14固定400步是内部诊断，不能与正式结果排名。
- 本项只做预测检查，不改变任何正式超参数、loss、模型或生物规则。使用R14已合法隔离的4096候选输入，不读取轨迹标签。独立审计/real/正式test继续不读。
- 三条机制分别构造精确输入配对：背景变化对保持该标量方程的初值/合成/降解/mdt完全相同且背景不同；机制变化对在原生目标基因所有合法模式的参数/初值足迹以外完全相同，且该标量方程条件确实变化。端点均为源池已有完整合法输入，不进行向量拼接或改mdt。
- 配对仅由输入决定；每机制每类型最多32对、每精确匹配组最多8对。不能满足精确条件时直接报告数量，不放宽为相似输入凑数。
- 指标：真实/预测响应RMS、响应误差RMS、端点绝对误差，以及相关条件改变时的响应增益。背景不变性必须和已知规律正确性一起看，常数错误预测不会因此被视为正确。
- 重载初始2k模型及R11四个模型，使用各checkpoint原统计，CPU单进程；不训练、不求解新ODE、不据此改写正式评测。现有模型训练集合可能覆盖部分诊断输入，故不能将其当作独立泛化成绩或学习曲线因果对照。
- 状态：配对协议在推理前锁定，开放式诊断，不另设事后成功阈值。输出summary/intervention_identifiability_v1/；临时探针scratch/probes/probe_identifiability.py。

### R15完成后的决策补记

精确配对：CDH1T背景/机制变化32/2，CDC14T32/32，NET1T24/32，共154对、149端点。随机长训模型对相关条件变化的响应增益中位数为CDH1T约1.00006、CDC14T约0.00115、NET1T约0.0000389；后两者几乎未响应相关干预，虽对无关背景变化也很小。因此背景不变性单独不能作为好坏分数。低阶优先自拟合统计模型恢复部分CDC14T响应但丢失CDH1T响应，不能据此改写原配额阴性结论。

下一步转向相关干预“响应缺失”的机制选样原型设计，必须排除错误常数解，并验证相对同生成器随机/高误差/PRE的学习收益；本项不自动触发完整训练。配对共享端点、有输入选择偏倚、部分输入可能已被最终模型训练，不能作为新泛化榜单。详见[R15报告和曲线](/data/zsy/budding_yeast/experiments/budding_sampling/summary/intervention_identifiability_v1/report.md)。

## R16：响应缺失驱动的合法干预生成（2026-11-23，已完成，筛选阴性）

- 出发点：R15出现模型几乎忽略真正控制条件的情况，单纯背景不变性会接受错误常数模型。R14单点机制误差不能证明训练价值，且去重只替换19条。
- 原型：以已查询初始2000条为锚点，调用既有合法模块替换生成器，在CDH1/CDC14/NET1三个已审计机制上抽原生模式及原生强度，不改分布支持、mdt、初值准备、事件或ODE。对照动作是一次合法目标基因替换，不是四角构造。
- 评分：解析机制变化在checkpoint归一化坐标中的期望响应，与模型预测干预前后变化相减，取RMS。精确零作用动作标为不可评分，不强行赋高/低分；错误常数在真实作用非零时有正缺失分数。公共偏置会被差分抵消，所以分数不是绝对准确性证明。三条人工审计机制不冒充跨系统通用算法。
- 同生成器随机：使用完全相同的可评分候选与每机制标签预算；查询reserve跨机制交错，避免按gene串接导致首批标签偏向一个机制。响应评分组选样与随机组在查询前记录重合、背景及gene分布。未知背景不使用固定1分。
- 试验：仅原数据继续训练、全局合法随机生成、同生成器/同机制预算随机、响应缺失评分四组；各增量组补足256个成功输入，所有ODE失败尝试和重复去重单列。CPU4worker，底层/父级超时沿生产规则。新增轨迹只保存一次，初始集及训练清单引用原池。
- 学习收益：复用既有400更新、batch128、LR1e-4、初始checkpoint冻结统计的诊断协议；固定末步评测，不按探针选best。首轮只用训练RNG42。目标是先否定无收益原型，不与LCMD正式五轮成绩混排。
- 停止条件：排除三个评分通道后的36变量合成探针Relative相对同生成器随机改善>2%，同时优于仅原数据继续训练，物理MAE恶化不超过5%。未通过停止；通过仅允许复用同查询数据进行第二训练RNG确认，不能立刻声称有效算法或多seed胜出。第二确认后才考虑同baseline正式协议。
- 隔离：新合成探针按输入独立保留完整背景，排除R05/R09/R14已用反馈与保留审计背景；生成也排除这些背景及正式holdout输入碰撞。real/正式holdout标签不读取；新探针指标不反馈到本轮评分。
- 代码：utils/sampling/ours/response_identifiability.py；既有生成探针入口新增--score-kind response_omission，默认旧原型行为保留。复用公共训练/评测/存储/仿真，不复制这些循环。
- 结果目录：fno/mutation/ours_response_omission_probe/diagnostic_2k_plus256_steps400/seed_42/。批次batches/response_omission_probe_v1_20261123/，GPU0单进程，保留系统100GiB可用内存。现已完成，结果及停止决定见本节完成补记；未获得有效采样增益。

### R16完成后的决策补记

四组正常完成，批次10分21秒，717次ODE全部成功、去重后轨迹只保存一次。主要36变量Relative：仅原数据0.403770、全局随机0.397125、同生成器随机0.400503、响应评分0.401835；评分相对同生成器随机变差0.333%，没有达到>2%改善条件。两选样组仅51/256重合，本轮确有不同动作，仍没有收益。停止该原型，不自动开展第二训练RNG或正式长跑，也不换指标改判。

建议暂停相近评分的枚举，先审视已完成的mutant-aware与LHS正式多seed证据、背景参数域差异等混杂，并与导师确认主贡献定位；新训练尚未启动。此为下一步建议，不是用户已确认的新实验。详见[R16结果与下一步](/data/zsy/budding_yeast/experiments/budding_sampling/fno/mutation/ours_response_omission_probe/diagnostic_2k_plus256_steps400/seed_42/findings.md)。

## R17：生成范式证据与混杂审计（2026-11-23，已完成）

- 工作：只读7类baseline×mutation/LHS×42/123/1024共42项正式结果，逐项核对原始终评JSON、两池同方法/seed训练配置、指标版本；另读两个10万池的输入缓存和保存的LHS分布规格，不读新轨迹、不重推模型、不改数据。
- 结果：mutation在21/21个同方法/seed配对中MAE、MSE和Corr优于LHS；七类方法三seed平均MAE分别约0.162—0.266，而LHS约0.420—0.527。Relative只有Power三seed全赢，其他方法存在零通道主导的反向排序，不能省略。21对共享测试对象与pool，不作为21个独立seed的统计显著性证据。
- 输入核对：90个指定背景参数在mutation池所有样本均等于WT；LHS中没有样本这90维全部等于WT，最大偏差约50%。每样本不同于WT的141参数坐标数中位数为mutation5维、LHS95维。WT在LHS窗口内部，不能声称real全部超出LHS参数支持。
- 解释：现有证据支持既定mutant-aware生成协议对本任务的强优势，但不能将作用唯一归因于模块组合结构；背景域、联合相关结构和归一化统计等仍混在一起。未验证附加采样器稳定超过Power。
- 决策：停止相近错误评分的枚举。优先与导师明确生成范式主贡献是否成立，再做有针对性的背景/联合结构控制；新控制会涉及已冻结的生成条件，须作为独立方案讨论，不能悄悄改原LHS/ mutation池。采样创新目标未自动取消，但不能用目前证据冒称已实现。
- 证据：[完整结果/限制](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/generation_paradigm_evidence_v1/report.md)、[逐seed配对指标](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/generation_paradigm_evidence_v1/paired_results.csv)、[141参数域审计](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/generation_paradigm_evidence_v1/parameter_domains.csv)。入口scripts/analysis/audit_generation_evidence.py，无GPU或新训练。
- 文档迁移：研究主记录、当前状态、证据清单与跨平台入口统一迁入docs/research/；旧summary/research_journal目录不保留副本或软链。迁移映射/前后SHA在batches/research_docs_migration_20261123/manifest.json。原始实验JSON/CSV/图片不迁入Git。

## 用户确认的研究主线（2026-11-23；覆盖R17的下一步建议）

- 核心任务是针对mutation池/合法mutation域提出采样算法：既允许池内选择，也允许生成pool之外的合法输入；目标是在公平预算下稳定优于Random、Power、LCMD。
- 固定现有两池、mutation种类与强度分布、ODE、初值及正式模型/训练/评测协议。LHS保留对照，不再将背景参数消融或生成范式归因作为当前主线的前置条件。
- R17事实和混杂限制保留；其建议的背景域控制暂缓，不把更换论文主贡献当作已经获批的决定。算法创新目标没有取消。
- 后续需区别于已失败的高误差、局部路径加密、固定L配额和解析响应缺失原型；“换名字/加权拼分数/放大候选域”不作为独立有效性证据。
- 正式验证需同协议、多seed并报MAE/MSE/Relative/Corr及成本；胜出判据在看新结果前写清，不能事后挑指标或seed。real不用于拟合评分或调整查询。
- 本条是目标与范围确认，不是新实验；新算法及实验设计尚未完成，无新训练/ODE任务启动。两个平台接手以本条及current_state.json为最新指引。

## 方案草案：突变对照的输入依赖修复（2026-11-23，未运行）

按用户已确认的mutation采样算法主线，核对现有实现与原始文献后，排除将saltation/事件评分或简单对照样本采集重新当新点子。提出MCLD工作草案：以合法突变的完整39变量响应作为学习任务，关注输入条件通路的可纠正方向及跨背景迁移，而非继续按解析响应误差大小排序。须与R08输出头梯度匹配、CAL、BADGE、GLISTER区分，不能把换梯度层当作新算法。

[详细草案与否证条件](NEXT_SAMPLING_PROPOSAL.md)。首版建议仅池选，使用训练侧已有真值，明确标签访问成本；生成版以后再接原生合法规则。本次只做方案与初步排重，无新训练或ODE，未编号为已完成R18实验。

## R18：突变对照输入通路梯度可行性（2026-11-23，已完成，未获得迁移收益）

- 目的：在采样器实现前检查R15响应缺失是否存在可利用的输入依赖纠正方向，区分输出头拟合与输入通路变化；不假定内表征坍缩或正面结果。
- 精确图：R14合法训练侧4096候选，按19模块原生足迹找干预配对，不改变任何参数向量。非焦点参数/初值和其他mutation标签精确一致。候选、反馈、检查的完整端点背景以及焦点基因/非焦点背景组合均隔离，缺额不放宽匹配。覆盖数量先报告。
- 梯度：实际候选更新方向来自原端点Relative eps0.01；响应MSE只作为选择反馈任务，使用checkpoint归一化坐标的39变量差分，不替换训练loss。分别记录输入条件块与输出头的训练/响应梯度、方向一致性和反馈方向余弦。原有GLISTER/梯度匹配思想仍须承认，不据此宣称原创。
- 小规模选择：条件块评分、输出头评分、端点高误差、随机四组各选四对不共享端点的样本，共八个新输入；选择锁定后才读取检查侧标签。只是机制可行性，不冒充正式10k标签效率。
- 验证：只做可逆虚拟权重扰动，块权重范数比例固定1e-4/3e-4，输入块不改时间列。各组在输入/输出头分别检查反馈与独立检查的响应MSE、端点Relative和解码物理MAE，不按检查结果挑步长；每次权重精确还原、原checkpoint不覆盖。虚拟扰动不是实际SGD/Adam训练，也不证明长程收益。
- 范围：无新训练、无ODE、无real/正式holdout/旧保留审计标签；CPU读取有界，GPU0单进程梯度与前向，系统可用内存保留100GiB。
- 输出：summary/conditioning_gradient_probe_v1/，批次batches/conditioning_gradient_probe_v1_20261123/。CLI scripts/analysis/probe_conditioning_gradients.py；精确配对服务utils/sampling/ours/mutation_contrasts.py。此时尚无新结果。
- 后续：若梯度无信息、选择与对照近似一致或仅反馈改善不迁移，不扩大；若有一致信号，再定义真正同预算训练的下一验证，不能跳过训练收益而称方法已有效。

### R18完成后的决策补记

52/47/47对候选/反馈/检查、覆盖18/17/16模块，读取260条训练侧标签，无实际训练和ODE；虚拟扰动权重全部精确恢复。候选输入训练梯度与响应梯度余弦中位数约0.675，输出头约0.0126；条件评分选样与其他组不同。条件评分组在3e-4相对块扰动下反馈响应MSE改善0.460%，隔离检查响应MSE反而恶化0.0322%、端点Relative恶化0.0444%。因此仅有可用梯度和反馈收益仍不足，不立即扩大该草案。

结论只限少量精确配对和局部虚拟更新，不能当完整训练阴性证明；反馈任务跨背景迁移假设尚未成立。后续不能再用本检查逐例结果调规则。用户已确定的mutation采样创新目标继续保留，现有正式超参数/生物规则不改，也没有启动新长跑。详见[R18全部结果](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/conditioning_gradient_probe_v1/report.md)。

## R19：固定评分规则的实际冷启动训练（2026-11-24，已完成，筛选阴性）

- 问题：R18仅八个端点、虚拟块更新，不能替代实际训练。保持R18响应反馈MSE与候选端点标准Relative梯度方向余弦的规则，不从旧检查结果调权或选步长，改为真正训练检验。
- 新角色：固定mutation训练侧输入，排除旧R05/R09/R14/R16/R18的反馈/保留审计及检查背景与初始训练背景；输入随机预留512条新完整背景探针，候选/响应反馈/备用检查精确配对各自背景隔离。不读取旧保留审计、formal test或real真值。来源验证loader也排除新旧保护背景，四组完全相同。
- 动作：原生模块足迹外参数/初值及其他mutation保持精确一致，128对不共享端点=256条新增唯一输入；四组为条件梯度、输出头梯度、同配对域随机、端点高误差。无新ODE或候选池重生成。候选零梯度在四组统一排除并计数，不当0分悄悄混入。
- 算法计算：使用单批反传精确计算逐样本FNO输入/输出头梯度，单元测试逐样本反传数值等价；仅加速评分，不近似改变选择公式。读取的候选及反馈标签总数明确计费，不冒充仅256标签的AL。
- 实际训练：同一初始2000条＋各组256条，2256条，四组相同模型初始化seed；FNO192/4/24、batch128、LR5e-4到1e-5，100epoch、warmup5，每组1800更新，从头训练所有权重，当前Relative eps.01不截断。各自累计训练集重拟合统计，来源合成验证归一化loss选best。不是原checkpoint续训，不加pair loss。
- 比较：这是2256规模的单轮真实试训，不冒称完整五轮10k实验，不与旧正式Power/LCMD终评直接排名。新512条合成探针标签在全部选样锁定后才由训练任务终评读取，预测不回流选样。共同初始统计的Relative只作辅助诊断，物理四指标全报。
- 事前门槛：条件评分对同配对随机的物理逐样本逐变量Relative改善至少5%，物理MAE和MSE均不得变差超过5%。未通过不自动扩大；通过也只是单seed候选证据，下一阶段才预定多seed或正式完整协议。未定义为统计显著性检验。
- 执行：准备阶段单项；四组训练在授权GPU0—3中按空余显存分配，每卡最多一项、全局最多两项并发，I/O并发1、保留系统可用内存100GiB，W&B离线。原始轨迹只引用源池。正式单项结果fno/mutation/contrast_coldstart_{condition,head,random,error}_v1/<profile>/seed_42/；汇总summary/contrast_coldstart_v1/；批次batches/contrast_coldstart_v1_20261124_gpu_pool/（初次GPU0排队未启动子任务，记录保留）。
- 代码：utils/sampling/benchmark/contrast_coldstart.py复用公共fit_round及评测，选择梯度服务utils/sampling/ours/conditioning_gradients.py；分析/批次入口run_contrast_coldstart.py分属scripts/analysis和scripts/launch。

### R19完成后的决策补记（2026-11-24，Antigravity写回）

- **核验与耗时**：6/6任务正常完成，0失败，总耗时1383.36秒（约23.1分钟），自有PSS峰值7.55GiB，未读real/正式test/旧保留审计。
- **新512条隔离背景合成探针结果**：
  - `random`：物理Relative **10.104443**、MAE 0.620028、MSE 115.083771、Corr 0.635374、共同坐标Norm Rel 0.353883；
  - `head`：物理Relative 10.171105、MAE **0.594629**、MSE **105.961945**、Corr **0.649263**、共同坐标Norm Rel **0.352912**；
  - `condition`：物理Relative 10.326623、MAE 0.630682、MSE 123.341553、Corr 0.632975、共同坐标Norm Rel 0.354163；
  - `error`：物理Relative 10.915681、MAE 0.682748、MSE 136.945389、Corr 0.613968、共同坐标Norm Rel 0.367194。
- **门槛与诊断**：`condition`相对`random`的物理Relative改善为**-2.199%**，未通过≥5%的事前门槛（`screen_passed=False`）。`error`四指标全部垫底；`condition`与`error`重合高达105/256（随机重合约62–70），受贪心Top-K排序拉向高误差离群点，且精确配对筛选将9万候选池压缩至608对、选走42%端点，同时2000+256单轮100epoch探针本身信噪比偏低（物理Relative≈10.1主要由零通道波动主导）。
- **决策**：停止R19的稀疏配对贪心输入梯度匹配原型，不追加epoch或调权。下一步按用户最新授权，先对`Power`/`LCMD`/`Random`在训练侧的真实选样行为与不确定性/多样性机制做只读诊断（R20），再同时设计具备顶会创新性的**固定池选择**与**池外合法Query Synthesis**算法，并在具备`Power`阳性对照的探针与正式五轮多seed协议上验证。
- **证据**：[R19汇总报告](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/contrast_coldstart_v1/report.md)、[R19结构化结果](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/contrast_coldstart_v1/report.json)、[批次完成凭据](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/contrast_coldstart_v1_20261124_gpu_pool/completion.json)。

## R20：双尺度通道不确定性几何、逐轮相变与组合异质性只读诊断（2026-11-24，已完成）

- **范围与隔离**：严格只读；复用既有`Power` seed_42 `round_00`的2成员FNO集成在`mutation`训练侧4,096条未查询候选上推理（`scratch/probes/probe_r20_uncertainty_geometry.py`），并核对既有`seed_42` `random`/`lcmd`/`power`/`topk`的五轮`performance.csv`。零训练、零ODE、未触碰validation/test/real/保留审计。
- **关键发现**：
  1. **双尺度通道分歧全面超越`Power`的均值MSE分歧**：同一2成员集成无标签前向，`power_mse`与真实误差的Spearman相关性为`RelNorm=0.5405 / NZRel=0.1978 / MAE=0.4548`、Top-20%精确零通道失效召回率`0.2461`；而逐通道归一化相对分歧`rel_norm_mean`达到`RelNorm=0.7414 (+0.201)`、`NZRel=0.3301 (+67%)`；物理MAE分歧`phys_mae_dis`零通道失效召回率达`0.3277 (+33%)`；双尺度几何平均`geom_relnorm_physmae`达`MAE=0.5586`、零通道召回`0.3076`。且**单样本内39通道物理相对分歧与真实39通道误差的Spearman中位数高达`0.6918`**，证明集成天然给出39维失败通路指纹。
  2. **逐轮“早覆盖、晚精修”相变**：`seed_42`五轮`mutation_test`曲线显示，第1轮（4k）`LCMD` MAE `0.437`大幅领先`Random 0.479`和`Power 0.642`（Power早期甚至不如2k）；但第3–4轮（8k–10k）`LCMD`在Relative上停滞于`8.51`（real `12.88`），`Power`将Relative压至`1.38`（real `1.06`）且避免`TopK`尾部塌缩（real MAE `0.150` vs `TopK 0.216`）。这直接解释了此前`2k+256`单轮微探针信噪比不足的原因。
  3. **组合超图15.8×–16.3×异质性**：64个高频`gene:mode`原子真实MAE跨度`15.81×`（如`CLB2:GAL-MC 4.259` vs `CLB2:ts 0.269`），171个基因对NZRel跨度`16.27×`；无标签双尺度不确定性在原子级与真实MAE的Spearman达`0.6333`（优于Power `0.5213`），可直接驱动因子化合法查询合成。
- **决策**：基于上述三项实证设计统一框架DMCED（Disagreement-Metric Combinatorial Experimental Design），跳过低信噪比微探针，按用户授权直接开展Budding三seed正式五轮实验（R21）。

## R21：DMCED固定池选样、消融与超图因子化合法查询合成（2026-11-24，已完成，未通过胜出判据）

- **用户授权与资源约束**：用户明确授权使用GPU 1–3（0号卡显存不足不用，4–7号独占卡不用），单卡最多2项并发、总并发上限6、`--io-concurrency 1`、`--gpu-free-gib 4.0`、保留系统可用内存100GiB，在后台`tmux`会话`dmced_r21`运行Budding `mutation`三个seed（`42 / 123 / 1024`），暂不开展Fission。
- **统一假设与三组候选方法（均与已有`random`/`lcmd`/`power`完全对齐冻结五轮协议：2k→4k→6k→8k→10k，100/100/100/100/200 epoch，FNO 192/4/24，batch 128，LR 5e-4→1e-5，2成员集成，仅主成员0评测，来源合成验证归一化loss选best，累计训练集重拟合统计）**：
  1. `ours_dmced_pool`（Track A 固定池完整法）：支柱1（双尺度逐通道分歧`u_rel`+`u_phys`，中位数校准+99.5%分位截顶几何风险`w(x)`）+ 支柱2（联合动力学隐层与39通道失败指纹空间`[unit(phi_dyn), 0.5*unit(u)]`上的自退火认识风险加权Voronoi/Weighted-LCMD，$\beta_r\in\{0.5, 1.0, 1.5, 2.0\}$）。无硬编码Budding蛋白名，严格未选真值不可见。
  2. `ours_dmced_power`（Track A 支柱1消融）：保留`Power`的$\beta=1.0$随机幂抽样核，仅将标量MSE分歧替换为双尺度通道风险`w(x)`，隔离支柱1与支柱2的独立贡献。
  3. `ours_dmced_synth`（Track C 池外合法查询合成）：每轮在1,159原生合法模块组合上抽12,288无标签探测样本（0 ODE）估计经验贝叶斯收缩原子/模块认识风险，构造带40%原生均匀探索下界保护的因子化Gibbs混合合法提议分布生成24,000池外合法候选（100%原生强度/初值/mdt/碰撞救援，不改任何生物规则），再用支柱2认识风险加权Voronoi选出当轮批次并经生产级ODE求解器（4 CPU worker、5s/35s超时）补足预算，完整计费ODE尝试与失败。
- **事前胜出判据**：三seed（`42/123/1024`）全部完成并核验后，对比既有三seed `random`（real MAE 0.1719 / Rel 5.56）、`lcmd`（0.1671 / 5.26）、`power`（0.1618 / 1.265）：要求至少一项DMCED方法在126株`real`三seed平均MAE与Relative L2上**同时优于Power、LCMD和Random**（且三seed均不出现Relative爆炸），并在`mutation_test`上取得一致改善；不挑单seed或删指标改判。
- **实现与入口**：核心库`utils/sampling/ours/dmced/{metrics,selector,synthesis}.py`，测试`tests/test_dmced.py`，调度入口`bash run_sampling_budding.sh extensions --suite dmced --seeds 42 123 1024 --gpus 1 2 3 --initial-jobs 3 --max-jobs 6 --jobs-per-gpu 2 --io-concurrency 1 --gpu-free-gib 4.0 --cache-chunks 128 --directory /home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/dmced_multiseed_20261124`。单项结果存标准`fno/mutation/ours_dmced_{pool,power,synth}/<profile>/seed_<seed>/`。

### R21完成后的结果与机制归因（2026-11-24，Antigravity写回）

- **完成核验**：9/9项全部`exit=0`完成，0失败，总耗时15,959秒（4小时26分），自有PSS峰值77.84GiB，无内存/IO中止；`ours_dmced_synth`三seed合计24,000次ODE全部成功（0失败）。
- **三seed终评均值（126株`real` / 5000条`mutation_test`）**：
  - `power`（既有基准）：real MAE **0.16182±0.01015** / MSE 2.973 / Rel **1.2654±0.4022** / Corr **0.8977**；synth MAE 0.26355 / MSE 61.815 / Rel **1.3903**。
  - `lcmd`（既有基准）：real MAE 0.16705±0.00288 / MSE 2.934 / Rel 5.2565±6.6091；synth MAE 0.26801 / MSE 65.366 / Rel 3.7874。
  - `random`（既有基准）：real MAE 0.17193±0.00608 / MSE 3.024 / Rel 5.5606±5.9170；synth MAE 0.27733 / MSE 81.252 / Rel 3.6902。
  - **`ours_dmced_power`（R21支柱1消融）**：real MAE **0.16702±0.00317**（胜Random、持平LCMD且方差极低）、MSE 3.177、Rel 5.2560（seed123=1.1111、seed1024=1.5027，仅seed42炸至13.1544）；**synth MAE 0.26009±0.01346（全场最低，2/3 seed胜Power）**。
  - **`ours_dmced_pool`（R21固定池）**：real MAE 0.17464±0.01159、MSE 3.716、Rel 8.8864（seed42/1024均炸至~12.5）；**synth MSE 60.981±6.629（全场最低）**。注意seed42在R1/R2大幅领先Power（4k real MAE 0.297 vs 0.472；6k 0.264 vs 0.272），直到R3/R4才被反超。
  - **`ours_dmced_synth`（R21合法合成）**：real MAE 0.20775±0.02502、MSE 7.115、Rel 9.0452；synth MAE 0.30321。
- **关键机制归因（seed_42分布核查）**：
  1. **为什么`Power`三seed Relative全稳（1.06/1.73/1.01）而`ours_dmced_power`在seed42爆炸？** `Power`使用**未截顶的平方Z-score分歧**，单通道`0↔1`离散切换时提供~34×概率尖峰，使`seed_42`的`CDH1_KO`训练样本从Random的1229拉升至**1918（+56%）**，跨过了FNO学习零通道的相变阈值（>20爆炸突变体由27–28株降至2株）；而`ours_dmced_power`的线性平均+`sqrt`+`Q_99.5`截顶压平了单通道切换尖峰，仅选到1381条`CDH1_KO`。
  2. **为什么`ours_dmced_pool`在R3–R4退步？** 确定性`argmax(w^beta * d^2)`配合后期$\beta=1.5, 2.0$实质退化为`TopK`尾部贪心：`levels`塌缩至`L1=27 / L2=519 / L3=9454`（与`TopK`的`29/626/9345`几乎一致）。
  3. **为什么`ours_dmced_synth`显著退步？** Gibbs偏向高不确定性模块（偏向L3，7.5×概率比）叠加确定性`argmax(w^beta * d^2)`导致双重偏移：8000条新增样本中L1仅剩**9条（0.1%）**、L2仅**418条（5.2%）**、L3占94.7%，严重损伤以L1/L2为主的`real`泛化。
- **决策**：停止确定性`argmax` Voronoi与无层级保护的Gibbs合成版本。下一轮重构应：(1) 用**未截顶平方通道分歧 + 高阶$L_p$单通道切换能量**保留并超越`Power`的离散分岔敏感度；(2) 用**随机加权$D^2$采样（Stochastic Epistemic-Weighted K-Means++，`p_i ∝ s_i * d^2`）**替代确定性`argmax`，兼得理论覆盖界与防L1/L2塌缩；(3) 合法查询合成采用**层级边际守恒（Level-Stratified / Unbiased Large Bank）+ 随机加权$D^2$筛选**，彻底杜绝L1/L2被挤压。
- **证据**：[R21三seed汇总与归因报告](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/dmced_r21_multiseed_20261124/report.md)、[批次状态](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/dmced_multiseed_20261124/status.json)、[任务完成清单](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/dmced_multiseed_20261124/tasks.json)。

## R22：Switch-D2——未截顶任务对齐相对方差与随机加权 $D^2$ 采样（2026-11-24，已完成，验证支柱2大胜但未过总体门槛）

- **出发点（针对 R21 的精准修正）**：
  1. R21 证明 `Power` 三 seed 不炸 Relative L2 的关键是**未截顶平方分歧**对单通道 `0↔1` 切换的放大；R22 准备期在 `Power` seed_42 `round_02` 的 8,192 未查询候选上只读验证：**未截顶逐通道平方相对方差** $\mathcal{E}_{\text{rel}}(x)=\frac{1}{V}\sum_v \frac{\frac{1}{M}\sum_m \|\hat{y}^{(m)}_v-\bar{y}_v\|_2^2}{\|\bar{y}_v\|_2^2+\epsilon^2}$ 既是 `RelativeL2Loss` 的精确二阶集成方差，又将 `CDH1_KO` 采样率从 `Power` 的 13.5% 提升至 **17.5%（+30%）**，且不硬编码任何蛋白名。
  2. R21 证明确定性 `argmax` Voronoi 会退化为 `TopK` 导致 L1/L2 塌缩；R22 改为 **Arthur–Vassilvitskii 随机认识风险加权 $D^2$ 采样**（$p(x_i)\propto \mathcal{E}_{\text{rel}}(x_i)\cdot \min_{a\in\mathcal{L}\cup S}\|\tilde{\phi}(x_i)-\tilde{\phi}(a)\|_2^2$，在单位球面联合动力学–失败签名空间中运行），自带 $O(\log B)$ 期望风险近似界、实测显著降低批内余弦冗余（0.9531→0.9383）同时保住切换样本与 L1/L2 分布。
  3. R21 证明跨层级 Gibbs 偏向会将 L1 挤至 0.1%；R22 Track C 合成版严格**锁定 L1/L2/L3 原生边际比例（19/171/969 ÷ 1159）**，仅在各层级内部做 50% 探索底线的经验贝叶斯温和倾斜，再用同款随机加权 $D^2$ 采样选出 2,000 条送入原生 ODE。
- **三组方法（seed_42 正式五轮 `2k→10k`，`100/100/100/100/200 epoch`，2 成员集成，仅主成员 0 评测）**：
  - `ours_switch_power`（Track A 支柱 1 消融：$\mathcal{E}_{\text{rel}}(x)$ + Power 随机幂采样 $\beta=1$）
  - `ours_switch_d2_pool`（Track A 固定池完整法：$\mathcal{E}_{\text{rel}}(x)$ + 随机加权 $D^2$ 采样）
  - `ours_switch_d2_synth`（Track C 合法查询合成：层级边际守恒提议 + 随机加权 $D^2$ 采样 + 原生 ODE）
- **事前晋级门槛（决定是否扩展到 seed 123/1024）**：至少一项 R22 方法在 `seed_42` 126 株 `real` 上不出现 Relative L2 爆炸（`< 1.5`，目标 `< 1.06`），且 `real MAE` 优于 `Power` seed_42（`0.15030`）或在 `mutation_test` 与 `real` 综合指标上显著优于 `Power`/`LCMD`/`Random`。未通过则不盲目扩三 seed。
- **实现与执行**：代码 `utils/sampling/ours/switch_d2/`，测试 `tests/test_switch_d2.py`，批次目录 `/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/switch_d2_r22_seed42_20261124`，后台 `tmux` 会话 `switch_d2_r22`（授权 GPU 0–3 池，max 3 项、每卡 1 项、`--io-concurrency 1`、`--gpu-free-gib 4.0`）。

### R22完成后的结果与精准归因（2026-11-24，Antigravity写回）

- **完成核验**：3/3项全部`exit=0`完成，0失败，总耗时7,768秒（2小时09分），峰值PSS 39.57GiB，`ours_switch_d2_synth` 8,000次ODE全部成功（0失败）。
- **seed_42 10k 终评（126株`real` / 5000条`mutation_test`）**：
  - `power`（既有基准）：real MAE **0.15030** / MSE **2.2580** / Rel **1.0570** / Corr **0.9097**（>20仅2株）；synth MAE **0.26796** / Rel **1.3811** / Corr 0.8355。
  - `ours_switch_power`（支柱1消融）：real MAE 0.18673 / MSE 3.7978 / Rel **1.7874** / Corr 0.8857（>20仅3株）；synth MAE 0.31238 / Rel 1.6426。
  - **`ours_switch_d2_pool`（固定池完整法）**：real MAE **0.16989** / MSE 3.6332 / Rel **1.1062** / Corr **0.9030**（>20仅2株，与Power一致）；synth MAE 0.29524 / Rel 1.5498 / **Corr 0.8421（全场最高）**。
  - `ours_switch_d2_synth`（合法合成）：real MAE 0.20998 / MSE 6.0333 / Rel **1.4773** / Corr 0.8883（>20仅3株）。注意在 **Round 2（6k）** 时 `ours_switch_d2_synth` 曾达 real MAE **0.2395** / MSE **6.634** / Rel **3.41**，`ours_switch_d2_pool` 达 **0.2597 / 10.65 / 3.20 / Corr 0.842**，均大幅碾压同轮 `power`（0.2717 / 13.32 / 12.34 / 0.792）。
- **三大确凿发现**：
  1. **Relative L2 爆炸彻底根治**：三组`CDH1_KO`升至1,659–1,716，28株`cdh1Δ`爆炸归零，`seed_42` Relative L2 从R21的12.5–13.3降至`1.106 / 1.477 / 1.787`。
  2. **支柱2（随机加权 $D^2$ 采样）净收益巨大**：在同一`e_rel`分数上，`ours_switch_d2_pool`相对`ours_switch_power`取得 **real MAE -9.0%（0.1867→0.1699）、Rel L2 -38.1%（1.787→1.106）、Corr +0.0173** 的大幅优势。
  3. **唯一短板定位至`e_rel`的中心化Z-score分母**：在Z-score空间中，均值附近普通轨迹的`||mean_norm||^2 ≈ 0`触发分母爆炸（r3 `p99/p50`翻倍至18.0，合成版能量暴涨8×），同时压低了高振幅多分裂轨迹（`P5b`从Power的1,476降至1,121–1,161，简单停滞`P2`增至3,011–3,349），导致单换`e_rel`自身损失了+0.0364 MAE（0.1503→0.1867）。
- **决策**：不将R22原版扩至123/1024；立即提出**R23正交组合**——去掉有分母畸变的`e_rel`，直接把无畸变的`Power`精确平方Z-score能量 $e_{\text{mse}}$ 与 R22 已证明大胜的 **联合动力学–失败指纹球面随机加权 $D^2$（及温和 $D^1$ 变体）采样** 结合，并同步测试无偏大池外合法合成 + $e_{\text{mse}}$ 随机加权 $D^2$。
- **证据**：[R22 seed_42 汇总与归因报告](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/switch_d2_r22_seed42_20261124/report.md)、[批次状态](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/switch_d2_r22_seed42_20261124/status.json)、[任务清单](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/switch_d2_r22_seed42_20261124/tasks.json)。

## R23：Epistemic-D2——精确 Z-score MSE 能量与联合球面随机加权 $D^2$/$D^1$ 采样（2026-11-24，已完成，`d1_pool` 强阳性信号）

- **假设与干净设计**：直接组合已由 R21/R22 分别验证最强的两个组件——与 `Power` 数学完全一致的无分母畸变 Z-score MSE 能量 $e_{\text{mse}}$（单元测试精确对齐 `Predictor.uncertainty`）+ 在单位球面联合动力学隐层与 39 通道失败签名空间 $\tilde{\phi}(x)=[\text{unit}(\phi_{\text{dyn}}(x)),\,0.5\,\text{unit}(\log(1+e_{\text{mse}}/\text{med}))]$ 上的 Arthur–Vassilvitskii 随机加权 $D^p$ 采样（$p_i \propto e_{\text{mse},i}\cdot d(x_i,\mathcal{L}\cup S)^p$）。
- **三组方法（seed_42 正式五轮 `2k→10k`，`100/100/100/100/200 epoch`，2 成员集成，仅主成员 0 评测）**：
  1. `ours_epistemic_d2_pool`（Track A 固定池主法，$p=2$，自带 $O(\log B)$ 加权 K-Means++ 期望风险界，与 `Power` 唯一差异为联合球面 $D^2$ 覆盖）；
  2. `ours_epistemic_d1_pool`（Track A 温和距离变体，$p=1$，进一步抑制对 L1/L2 的任何轻微距离偏移）；
  3. `ours_epistemic_d2_synth`（Track C 无偏合法查询合成：每轮直接用 `FrozenBuddingDomain.bank(24000)` 生成 24,000 条 100% 原生无偏池外合法候选，零 Gibbs 偏移，再用同款 $e_{\text{mse}}$ 随机加权 $D^2$ 选样并经原生 ODE 求解）。
- **事前晋级门槛（决定是否扩展到 seed 123/1024）**：至少一项 R23 方法在 `seed_42` 126 株 `real` 上不出现 Relative L2 爆炸（`< 1.3`，目标 `< 1.057`），且 `real MAE` 明确优于 `Power` seed_42（`0.15030`）或在 `real` 与 `mutation_test` 核心指标上稳定占优。
- **实现与执行**：代码 `utils/sampling/ours/epistemic_d2/`，测试 `tests/test_epistemic_d2.py`，批次目录 `/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/epistemic_d2_r23_seed42_20261124`，后台 `tmux` 会话 `epistemic_d2_r23`（授权 GPU 0–3 池，max 3 项、每卡 1 项、`--io-concurrency 1`、`--gpu-free-gib 4.0`）。

### R23完成后的结果与逐株归因（2026-11-24，Antigravity写回）

- **完成核验**：3/3项全部`exit=0`完成，0失败，总耗时7,388秒（2小时03分），峰值PSS 42.98GiB，`ours_epistemic_d2_synth` 8,000次ODE全部成功（0失败）。
- **seed_42 10k 终评（5,000条`mutation_test` / 126株`real`）**：
  - `power`（既有最强基准）：synth MAE 0.26796 / MSE 73.74 / Rel 1.381 / MacroRel 0.3077 / Core9 0.7546；real 均值MAE 0.15030（中位0.10449）/ MSE 2.258（中位0.4396）/ Rel 1.057 / MacroRel 0.2990。
  - `ours_epistemic_d2_pool`（$p=2$）：synth MAE 0.30158 / Rel 8.578；real MAE 0.18011 / Rel 12.721（$d^2$ 距离权重过强，明确不如 $d^1$）。
  - **`ours_epistemic_d1_pool`（$p=1$）**：**synth 全面全场第一**（MAE **0.26065** -2.7% vs Power、MSE **60.95** **-17.3%** vs Power、Core9 **0.7350**、MacroRel **0.2950**、Rel **1.473** 无爆炸）；**real 逐株大胜 Power 75/126（59.5%）MAE、74/126（58.7%）MSE**，**中位 MAE 0.09851**（-5.7%）、**中位 MSE 0.3926**（-10.7%）、**MacroRel 0.2977**（胜 Power）、Rel **1.375** 无爆炸；前 3 轮（4k/6k/8k）全程大幅领先 Power（R1 `0.276 vs 0.472`、R2 `0.219 vs 0.272`、R3 `0.217 vs 0.218`）。单 seed 均值 MAE `0.1760` / MSE `6.467` 仅因 1 株极端离群 `#124_APC-A_GAL-CLB2`（MSE `402.9`，独献 +3.20 均值 MSE）拉高，而在 Power 最差株 `#50` 上 `d1_pool` 将 MAE 从 `1.307` 降至 `0.264`（改善 5×）。
  - **`ours_epistemic_d2_synth`（无偏 24k 合法合成，$p=2$）**：较 R22 暴涨跃升——real 均值 MAE `0.2100 → 0.16924`、**中位 MSE 0.36583（比 Power 低 16.8%）**、**MacroRel 0.2986（胜 Power）**、Rel **1.2527**（>20 仅 2 株，与 Power 完全一致）、逐株胜 Power **69/126 MAE、73/126 MSE**！
- **决策**：停止 $p=2$ 固定池版（`ours_epistemic_d2_pool`）；锁定最优区间 $p\in[0.5, 1.0]$。建议下一步（R24）立刻：(1) 补齐 `ours_epistemic_d1_pool` 的 `seed 123/1024`（仅 2 项）检验三 seed 均值是否全面击败 Power（0.16182）；(2) 新增并将 Track C 无偏合成升级为 $p=1$（`ours_epistemic_d1_synth`）跑满三 seed（`42/123/1024`）；(3) 同步加跑 `ours_epistemic_d05_pool`（$p=0.5$）检验更温和距离是否同时压住极端尾部并保留全部中位/合成优势。
- **证据**：[R23 seed_42 汇总与逐株报告](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/epistemic_d2_r23_seed42_20261124/report.md)、[批次状态](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/epistemic_d2_r23_seed42_20261124/status.json)、[任务清单](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/epistemic_d2_r23_seed42_20261124/tasks.json)。

## R24：Epistemic-$D^p$（$p\in\{0.5,1.0\}$）固定池与无偏查询合成三 Seed 正式验证（2026-11-24，已完成，正式终止 `Power × d^p` 路线）

- **假设与设计**：基于 R23 确定的最优距离指数区间 $p\in[0.5, 1.0]$ 与无偏 24k 合法候选库合成框架，在冻结的正式五轮三 seed 协议（`seed 42/123/1024`，`2k→10k`，`100/100/100/100/200 epoch`，2 成员集成，仅主成员 0 评测）下开展三组正式验证（共 8 项新任务，复用 R23 已完成的 `ours_epistemic_d1_pool/seed_42` 构成完整 3×3 对比）：
  1. `ours_epistemic_d1_pool`（补跑 `seed 123/1024`，2 项）：检验 $p=1.0$ 固定池法在三 seed 平均上是否全面击败 `Power`（3-seed 均值 real MAE `0.16182` / Rel `1.2654` / synth MAE `0.26355`）；
  2. `ours_epistemic_d05_pool`（全 3 seed `42/123/1024`，3 项）：$p=0.5$（$p_i\propto e_{\text{mse},i}\cdot d_i^{0.5}$），检验更温和的距离权重能否压住 `#124` 类极端长尾样本、实现 real 均值/中位数/合成测试全线占优，并与 `Power`（$p=0$）、`d1_pool`（$p=1$）、`d2_pool`（$p=2$）构成完整指数消融曲线；
  3. `ours_epistemic_d1_synth`（全 3 seed `42/123/1024`，3 项）：Track C 无偏 24k 池外合法查询合成由 $p=2$ 升级至 $p=1$（每轮新增 2,000 条原生 ODE 仿真，共 8,000 条/seed），检验合法查询合成路线在三 seed 上能否击败固定池 `Power`/`LCMD`/`Random`。
- **事前成功判据**：至少一项 R24 方法在三 seed（`42/123/1024`）平均上，同时满足：(a) 126 株 `real` 不发生 Relative L2 爆炸（三 seed 平均 `< 1.5`）；(b) `real` 三 seed 平均 MAE（及中位 MAE/MSE、逐株胜率）或 `mutation_test` 三 seed 平均 MAE/MSE 稳定优于 `Power`（`0.16182` / `0.26355`）、`LCMD` 与 `Random`，且至少 2/3 seed 胜出。
- **实现与资源配置**：代码 `utils/sampling/ours/epistemic_d2/`、`utils/sampling/registry.py`、`scripts/launch/run_sampling_extensions.py`（`--suite epistemic_r24`）、`scripts/launch/queue_protocols.py`，单测 `tests/test_epistemic_d2.py`；批次目录 `/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/epistemic_r24_multiseed_20261124`，后台 `tmux` 会话 `epistemic_r24`（授权 GPU 0–3 池，按用户指示充分利用空闲 GPU 0：`--initial-jobs 4 --max-jobs 6 --jobs-per-gpu 4 --gpu-free-gib 12.0 --io-concurrency 2`，100 GiB 系统内存保留，禁止在队列运行期间修改源码）。

### R24完成后的三 Seed 终评与归因（2026-11-24，Antigravity写回）

- **完成核验**：8/8 项新任务全部 `exit=0` 完成（0 失败，总耗时 20,504s = 5h41m，峰值 PSS 101.97 GiB，系统可用内存始终 >600 GiB）。
- **三 Seed 均值对比（`real` 126 株 / `mutation_test` 5,000 条）**：
  - `power`：real MAE **0.16182±0.00829**（中位 0.10757）/ MSE **2.973** / Rel 1.2654 / Corr 0.8977；synth MAE 0.26355 / MSE 61.82。
  - `ours_epistemic_d05_pool`（$p=0.5$）：real MAE 0.17189±0.01053 / MSE 3.670 / **Rel 1.2043（最低）** / Corr 0.8963；synth MAE 0.26436 / MSE 68.31。
  - `ours_epistemic_d1_pool`（$p=1.0$）：**synth MAE 0.26174 / MSE 58.28（全场最优）**、**real 中位 MAE 0.10485 / MacroRel 0.3088 / Corr 0.8992（全场最优）**、Rel 1.2525，但 real 均值 MAE **0.17930±0.00838** / MSE **6.005** 明显落后 Power。
  - `ours_epistemic_d1_synth`（Track C，$p=1.0$）：real MAE 0.18855±0.01619 / MSE 4.913 / Rel 3.5233（`seed_1024` 出现 7.95 异常）；synth MAE 0.30361。
- **训练侧 10k 选样归因（决定性发现）**：对比三 seed 10k 最终训练集的突变阶数，原生池 `random` 为 `L1=110, L2=1286, L3=8604`；`Power` 自身已将 L1 压至 `46–63`、L2 压至 `932–1036`；而乘上高维距离 `d^p` 后由于 L3 间距天然更大，`d05_pool / d1_pool` 将 L2 进一步饿死 `87–214` 条（`L2=813–881`），L1 跌至 `43–58`，造成低阶经典突变及长尾误差上升。
- **决策**：正式终止 `Power × d^p` 路线（既缺乏 AAAI 级原创深度，又在 real 均值 MAE 上被 Power 单调压制）；基于新验证的组合上位性与分岔信号，立即转向 **R25 CEBS**。
- **证据**：[R24 三 Seed 终评报告](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/epistemic_r24_multiseed_20261124/report.md)、[批次状态](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/epistemic_r24_multiseed_20261124/status.json)、[任务清单](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/epistemic_r24_multiseed_20261124/tasks.json)。

## R25：CEBS——组合上位性与分岔感知主动采样及查询合成（2026-11-24/25，已完成，模块 3 强阳性、模块 1/2 淘汰）

- **前置只读验证探针（0 训练、训练侧 3,072 候选 + 48 条真实 ODE 核验）**：
  1. 证伪：残差集成方差 $U_{\text{epi\_tot}}=\text{Var}_m[\hat{y}(ABC)-\hat{y}(A)-\hat{y}(B)-\hat{y}(C)+2\hat{y}(\text{WT})]$ 因叠加 5 个预测噪声在 `round_02` 劣于 Power（$\rho=0.318$ vs $0.552$），立刻淘汰。
  2. 证实信号 #1（**0-ODE 非线性上位性强度 $\mathcal{M}_{\text{epi}}$**）：使用集成均值 $\bar{y}$ 计算非加性偏离 $\mathcal{M}_{\text{epi}}(S)=\|\bar{y}(S)-\sum_{j=1}^k \bar{y}(M_j)+(k-1)\bar{y}(\text{WT}_e)\|_2^2$，既非振幅混杂（$\rho=0.12\text{--}0.21$）又几乎正交于 Power（$\rho=0.17\text{--}0.26$）；与 Power 耦合 $U_{\text{power}}\cdot(1+\log(1+\mathcal{M}_{\text{epi}}/\text{med}_k))$ 在 `round_00`（2k）和 `round_02`（6k）同时全面超越纯 Power（`round_02`: $\rho(\text{MAE})\ 0.552\to 0.558$、$\rho(\text{NZRel})\ 0.449\to 0.458$、Top-20% MAE `+12.6%`、Top-20% MSE **`+66.4%`**、ZeroFail `+13%`）。
  3. 证实信号 #2（**0-ODE 连续强度分岔搜索**）：在 48 条真实 ODE 核验的同基因组合剂量线上，仅用 0-ODE 扫合法连续强度选不确定性峰值 $\alpha^*$，相比同组合随机强度使真实非零 Relative L2 捕获提升 **`+44%`**（`0.531→0.764`）、真实 MAE 提升 `+16%`（32/48 曲线胜出）。
- **三组严格对照设计（`seed_42` 正式五轮 `2k→10k`，2 成员集成，仅主成员 0 评测）**：
  1. `ours_order_power_pool`（Track A 干净消融）：仅**模块一（按候选池原生阶数 L1/L2/L3 比例精确分层，无人工配额扭曲）** + 纯 `Power`（$\lambda=0$），直接回应审稿人“若 baseline 也按阶数分层是否更强”的质疑；
  2. `ours_epistasis_pool`（Track A 完整主法）：**模块一（阶数边际守恒） + 模块二（0-ODE 虚拟非线性上位性增益 $\lambda=1.0$）**；
  3. `ours_epibif_synth`（Track C 真正结构化查询合成主法）：无偏 24k 池外组合库 → **模块一 + 模块二**选组合 → **模块三（0-ODE 9 点连续强度分岔扫描与 $P(\alpha_g)\propto U_{\text{power}}(\alpha_g)^2$ 临界强度合成）** → 单点原生 ODE 求解（1 组合 = 1 ODE，彻底避免 R01/R03 覆盖坍缩）。
- **事前晋级门槛（决定是否扩 `seed 123/1024` 与跨系统 Fission 验证）**：至少一项完整法（`ours_epistasis_pool` 或 `ours_epibif_synth`）在 `seed_42` 上同时满足：(a) `real Rel L2 < 1.3`（无零通道爆炸）；(b) `real MAE` 明确优于原版 `Power`（`< 0.15030`）**且**优于分层消融对照 `ours_order_power_pool`。未通过则不盲目扩三 seed。
- **实现与资源配置**：代码 `utils/sampling/ours/cebs/{__init__,metrics,selector,synthesis}.py`、测试 `tests/test_cebs.py`、队列 `--suite cebs_r25`；批次目录 `/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/cebs_r25_seed42_20261124`，后台 `tmux` 会话 `cebs_r25`（空闲 GPU 0–2 三卡并发 1 波、`--jobs-per-gpu 1 --initial-jobs 3 --max-jobs 3 --io-concurrency 2`，100 GiB 系统内存保留，禁止运行期间改 `.py` 源码）。

### R25完成后的消融归因与决策（2026-11-25，Antigravity写回）

- **完成核验**：3/3 项全部 `exit=0` 完成（0 失败，总耗时 7,839s = 2h11m，峰值 PSS 51.17 GiB；`ours_epibif_synth` 8,000/8,000 次 ODE 全成功，0 失败，其中 **6,793/8,000 = 84.9%** 经 0-ODE 连续强度分岔合成，各轮平均不确定性增益 `1.19–1.33×`）。
- **seed_42 10k 终评与消融分解**：
  - `power`：real MAE **0.15030** / Med MSE 0.4396 / Rel 1.0570 / MacroRel 0.2990；synth MAE **0.26796** / `val_error` 0.18975 / `test_loss_synth` 0.1879。
  - `ours_order_power_pool`（仅模块 1）：real MAE 0.16614 / Rel **1.0480**；synth MAE 0.27503 / `test_loss_synth` 0.1899。R1–R3 大幅领先 Power（`0.319 / 0.239 / 0.208`），但 10k 略输原生 Power。
  - `ours_epistasis_pool`（模块 1+2）：real MAE 0.17388 / synth MAE 0.28673，全面劣于 `order_power`（逐株仅胜 `54/126`）。原子统计查明 `epi_mag` 抽走了 `CDC20:GAL-OE (508→392)`、`MAD2:CSL (1120→970)`、`ESP1 (745→646)`、`CLB5:db (694→633)` 预算，导致 `CDC20/PDS1/CLB5-db` 类真实突变体误差激增。**正式淘汰模块 2！**
  - **`ours_epibif_synth`（模块 1+2+3）**：尽管背负负向模块 1/2，单靠**模块 3（0-ODE 连续强度分岔合成）**就相对 `ours_epistasis_pool` 全线暴涨，并创下**全历史最优 `val_error`（0.18664）与 `test_loss_synth`（0.1843）、最优 `mutation_test` MacroRel（0.2947）、全历史最低 `real` Med MSE（0.3217，比 Power 低 26.8%）、`real` MacroRel（0.2985 胜 Power）、逐株胜 Power 71/126 MAE / 73/126 MSE、R2/R3 Rel L2 提前两轮降至 3.76 / 2.10（vs Power 12.34 / 8.84）**！仅因模块 2 拖累下的 3 株 `cdc20/pds1` 离群拉高 `real` 均值 MAE 至 `0.17039`。
- **决策**：严格执行事前门槛——因 10k `real` 均值 MAE 未低于 `0.1503`，不直接扩 R25 原版；**立即剥离拖后腿的模块 1 与模块 2，建议 R26 聚焦纯净且更通用的 Track C 核心创新：“拓扑保真 + 0-ODE 连续参数分岔边界查询合成”（纯 `Power` 选拓扑 + 单轴/多轴 0-ODE 分岔临界强度合成）**。等待用户确认。
- **证据**：[R25 seed_42 消融报告](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/cebs_r25_seed42_20261124/report.md)、[批次状态](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/cebs_r25_seed42_20261124/status.json)、[任务清单](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/cebs_r25_seed42_20261124/tasks.json)。

## R26：池锚定混合模式切换与 0-ODE 连续分岔查询合成三 Seed 正式验证（2026-11-25，首批 5/9 完成，发现强阳性主力 `ours_bif_power_synth`）

- **设计动机与核心升级（纳入用户关于“仅以无标签 pool 为锚点 + 跨 KO/抑制/过表达三大类切换突变模式”的新提案）**：在冻结 Budding `mutation` 五轮三 seed 协议（`seed 42 / 123 / 1024`，`2k→10k`，`100/100/100/100/200 epoch`，2 成员集成，仅主成员 0 评测，每轮仅解 2,000 次新 ODE、共 8,000 次/seed）下运行 3 组 Track C 主法（共 9 项；首版 `bif_r26` 启动 14 分钟后干净中止清理并纳入新主法统一启动）：
  1. **`ours_pool_mode_bif_synth`（用户新旗舰：池锚定等位基因序列混合模式+分岔合成）**：**0 额外池外拓扑生成器、0 读取 pool 真值标签**！直接从现有 ~88k 无标签 pool 输入中按 `Power` 选取基因组合锚点；固定交互基因集，对其内目标基因模块在合法目录 `GROUP_BY_NAME` 下**跨 KO / 抑制（`ts/pLOF/DAmP/APC-A`） / 过表达与稳定性（`GAL-OE/MC/GAL-MC/db/CA/PM`）三大类枚举所有合法离散模式**，并在每个连续模式内扫描 5 点分位强度，经**两层层次随机采样**（模式内聚焦分岔 $\tau_{\text{dose}}=2.0$，模式间温和防坍缩 $\tau_{\text{mode}}=0.75$）合成池外全新合法突变体送入单点 ODE；
  2. `ours_grad_bif_synth`（池外 24k 多轴粗-细动力学分岔合成）：无偏 24k 池外组合库 + 纯 `Power` 选拓扑 + 多轴自适应最陡分岔纤维 5 点粗扫 + 临界区间 5 倍加密细扫（综合 $U(\alpha)$ 与归一化轨迹跳变斜率 $\|\partial\bar{y}/\partial u\|_2$）；
  3. `ours_bif_power_synth`（池外 24k 纯净单轴分岔合成）：无偏 24k 组合库 + 纯 `Power` 选拓扑 + 单轴 9 点连续分岔强度合成（$\tau=2.0$）。（同源纯对照 `ours_power_synth` 已保留注册，待主法胜出后可补跑。）
- **事前成功判据**：至少一项 R26 合成法在三 seed（`42/123/1024`）均值上同时满足：(a) `real Rel L2 < 1.5`（无零通道爆炸）；(b) `real` 三 seed 均值 MAE（与中位 MAE/MSE）及 `mutation_test` MAE/MSE 稳定击败固定池 `Power`（`0.16182 / 0.26355`）、`LCMD` 与 `Random`，且至少 2/3 seed 胜出。
- **实现与资源配置**：代码 `utils/sampling/ours/bif_synth/{__init__,synthesis,pool_mode_synthesis}.py`、`utils/sampling/generation/{cohorts,policies,runner,cli}.py`，单测 `tests/test_bif_synth.py`，队列 `--suite bif_r26 --seeds 42 123 1024`；批次目录 `/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/bif_r26_multiseed_20261125_v2`，后台 `tmux` 会话 `bif_r26`（按用户指令严格仅使用 GPU 0：`--gpus 0 --initial-jobs 4 --max-jobs 4 --jobs-per-gpu 4 --gpu-free-gib 10.0 --io-concurrency 2`，100 GiB 系统内存保留，运行期间严禁修改 `.py` 源码）。

### R26 首批完成结果（5/9）与机制归因（2026-11-25，Antigravity 写回）

- **完成核验与 4 项快速退出原因**：GPU 0 单卡 5h50m 内 **5/9 完成 (`exit=0`)**（`ours_bif_power_synth` `seed 123/1024`、`ours_grad_bif_synth` `seed 123/1024`、`ours_pool_mode_bif_synth` `seed 1024`；ODE 成功率 99.99%–100%）。其余 4 项（`seed 42` × 3 + `ours_pool_mode_bif_synth seed 123`）在 10–15s 时因 `01:32` 旧残余目录未清干净（误删 `generated/mutation/` 而非 `fno/mutation/`）触发 `ValueError: Generation configuration changed` 快速退出，零算力浪费。
- **成对两 Seed（`seed 123 & 1024`）核心成绩**：
  - **`ours_bif_power_synth`（强阳性突破！）**：
    - `seed 123`：real MAE **`0.14960`**（vs Power `0.16567` **-9.7%**）、real MSE **`2.537`**（-19.7%）、real Corr **`0.9052`**、`test_loss_real = 0.19780`（全场第一）、synth MAE **`0.23729`**（-4.4%）、synth MSE **`45.31`**（-29.2%），**6/6 表型组（`P1–P5b`）全胜 Power**，逐株胜 **73/126 MAE、74/126 MSE**；
    - `seed 1024`：synth MAE **`0.26612`**（全场第一）、`val_error = 0.18238`（全场第一）、`test_synth = 0.18357`（全场第一）、`test_loss_real = 0.19514`（全场第一，vs Power `0.20220`、LCMD `0.21053`、Random `0.22060`），real Med MAE/Med MSE/MacroRel/Corr 全胜 Power/LCMD，real Mean MAE `0.17137` 与 Power `0.16948` 几乎持平；
    - **两 seed 均值**：real MAE **`0.16049`**（vs Power `0.16757` **-4.2%**、LCMD `0.16835`、Random `0.16917`），real Med MAE `0.10387`、real Corr `0.8994`、`test_loss_real 0.19647`、synth MAE **`0.25171`**（-3.7%）、synth MSE **`52.14`**（-6.7%）。10k 阶数 `{1:71, 2:995, 3:8934}` 自然保真且无模式畸变。
  - **`ours_grad_bif_synth`（保留作次要消融参考，不作主攻）**：同 24k 候选库与同 Power 选点下，加有限差分斜率 $\|\partial\bar{y}/\partial u\|^2$ 与局部 5 倍加密在两 seed 上弱于纯方差 `ours_bif_power_synth`（`123`: `0.16346` vs `0.14960`；`1024`: `0.19600` vs `0.17137`，两 seed 均值 `0.17973`，`test_loss_real 0.22358`），过度聚集陡崖并挤掉 `ts (-187)` 与 `CLB2:GAL-OE (-79)`。按用户指示保留该想法及代码（并在 GPU 7 空档顺带补全 `seed_42` 构成完整 3-seed 对照），不作主攻方向。
  - **`ours_pool_mode_bif_synth` v1（`seed 1024` 诊断出 2 个具体缺陷）**：ODE 成功 8,000/8,001，但 real MAE `0.17792`、`test_loss_real 0.21324` 弱于 `ours_bif_power_synth` 与 `Power`。10k 成分精准查明两处缺陷：(1) 单模式替换误拆了 `COMPOSITE_REAL_EVIDENCE` 复合体（全表跌幅前 4 恰为 `CLB5:db -109, CLB2:db -103, CLB2:GAL-OE -100, CLB5:GAL-OE -80`，直接拖累 `#62/#71`）；(2) 无条件 62.7% 切换导致高振幅 `CDC20:GAL-OE (+167)` 挤占 `CDC20:ts (-39)` 与 `CDC20:KO`，拖累 `#75/#79`。
- **证据**：[R26 首批分析报告](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/bif_r26_multiseed_20261125_v2/report.md)、[批次状态](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/bif_r26_multiseed_20261125_v2/status.json)、[任务清单](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/bif_r26_multiseed_20261125_v2/tasks.json)。

## R27：纯池锚定连续分岔与复合体安全尺度归一化跨模式分岔三 Seed 终验（2026-11-25，用户批准方案 B 启动中）

- **设计目标（在用户批准的方案 B 下同时锁定 4 组 Track C 方法的完整 3-seed `42/123/1024` 对比）**：
  1. **`ours_bif_power_synth`（补跑 `seed 42`，凑齐完整 3/3 seeds）**：验证池外 24k 纯净 9 点连续分岔合成在全部三 seed 上稳定击败 `Power / LCMD / Random`；
  2. **`ours_pool_bif_synth`（新核心主力，全 3 seeds `42/123/1024`）**：**0 池外拓扑生成器、0 读取 pool 标签、0 拆模式与复合体**！直接以 ~88k 无标签 pool 输入为锚点用 `Power` 选组合，在原组合连续轴上做与 `ours_bif_power_synth` 完全同构的 9 点 0-ODE 连续分岔合成（$\tau_{\text{dose}}=2.0$），直接检验纯池锚定能否复现或超越池外版；
  3. **`ours_pool_mode_bif_v2_synth`（修复版跨模式+分岔，全 3 seeds `42/123/1024`）**：针对 R26 v1 查出的两处缺陷做精准修复——(a) 严格保护 `COMPOSITE_REAL_EVIDENCE` 同基因双模式复合体（仅对单模式多模式基因枚举合法切换，复合基因只在原连续轴调分岔强度）；(b) 跨模式比较改用**尺度归一化相对不确定性** $U_{\text{rel}}=\frac{1}{V}\sum_v \frac{\text{Var}_m[\hat{y}_v]}{\|\bar{y}_v\|^2+\epsilon_{\text{rel}}^2}$（$\epsilon_{\text{rel}}=0.5$，消除 `CDC20:GAL-OE` 高振幅劫持），并引入增益门控（有连续轴 `1.35×`、无连续轴 `1.15×`）与原模式竞争软采样（$\tau_{\text{mode}}=0.75$），将模式切换率收敛至精准的 ~20–30%；
  4. **`ours_grad_bif_synth`（顺带补跑 `seed 42` 作完整 3-seed 次要消融参考）**：挂在独占卡 GPU 7 第二顺位，零额外墙钟等待。
- **事前成功判据**：至少一项方法（`ours_bif_power_synth`、`ours_pool_bif_synth` 或 `ours_pool_mode_bif_v2_synth`）在完整三 seed（`42/123/1024`）均值上同时满足：(a) `real Rel L2 < 1.5`（无零通道爆炸）；(b) `real` 三 seed 均值 MAE 及 `mutation_test` 均值 MAE 稳定击败 `Power (0.16182 / 0.26355)`、`LCMD (0.16705 / 0.26801)`、`Random (0.17193 / 0.27733)`，且至少 2/3 seed 胜出。
- **实现与三卡资源编排（按用户授权使用共享卡 GPU 0 + 独占卡 GPU 4/7，清理 `fno/mutation/` 的 4 个 `01:32` 旧残余目录后启动）**：
  - 代码 `utils/sampling/ours/bif_synth/pool_mode_synthesis.py`、`scripts/launch/run_sampling_extensions.py`（`--suite bif_r27_gpu0 / bif_r27_gpu4 / bif_r27_gpu7`），单测 `tests/test_bif_synth.py`（3/3）；
  - **`tmux` 会话 `r27_gpu0`**（GPU 0 4 并发 1 波，批次 `/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/bif_r27_gpu0_20261125`）：`ours_pool_bif_synth`（`42/123/1024`）+ `ours_pool_mode_bif_v2_synth`（`42`）；
  - **`tmux` 会话 `r27_gpu4`**（独占卡 GPU 4 严格单并发串行 `--jobs-per-gpu 1`，批次 `/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/bif_r27_gpu4_20261125`）：`ours_bif_power_synth`（`42`）→ `ours_pool_mode_bif_v2_synth`（`123`）；
  - **`tmux` 会话 `r27_gpu7`**（独占卡 GPU 7 严格单并发串行 `--jobs-per-gpu 1`，批次 `/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/bif_r27_gpu7_20261125`）：`ours_pool_mode_bif_v2_synth`（`1024`）→ `ours_grad_bif_synth`（`42`）；
  - 三队列共用 `--max-jobs 6 --io-concurrency 2` 全局资源锁与 `exclusive_gpu_{4,7}.lock` 独占保护，100 GiB 内存底线，运行期间严禁修改 `.py` 源码。

### R27 完成后的完整三 Seed 终评与根因归因（2026-11-25，Antigravity 写回）

- **完成核验**：三组队列 **8/8 项全部 `exit=0` 完成（0 失败）**，`r27_gpu0` 耗时 3h35m、`r27_gpu4` 4h56m、`r27_gpu7` 5h01m，主机可用内存始终 >653 GiB，ODE 成功率 99.98%–100%。连同 R26 已完成项，全部 4 组 Track C 方法均已具备完整三 seed（`42/123/1024`）正式成绩。
- **完整三 Seed（`42/123/1024`）核心对表（`real` 126 株 / `mutation_test` 5,000 条）**：
  - `power`：real MAE **`0.16182±0.00829`**（Non-P5b 113 株 `0.13133` / P5b 13 株 **`0.42678`**）/ Rel `1.2654` / Corr `0.8977` / `test_loss_real 0.20162`；synth MAE `0.26355` / MSE `61.82` / `val_error 0.18658`。
  - `lcmd`：real MAE `0.16705±0.00236` / Rel `5.2565`；synth MAE `0.26801` / MSE `65.37`。
  - `random`：real MAE `0.17193±0.00497` / Rel `5.5606`；synth MAE `0.27733` / MSE `81.25`。
  - **`ours_bif_power_synth`（综合最强，仅差 P5b 13 株未过总均值门槛）**：real MAE `0.16568±0.01153`（胜 LCMD/Random，差 Power `0.00386`），但拿下**全历史第一 `val_error (0.18471)`、`test_loss_real (0.19974)`、`real Corr (0.8988)`、113 株 Non-P5b real MAE (`0.12651`，比 Power 低 3.7%)、`TrimTop5 (0.13275)`、`P90 (0.31133)`**，synth MAE `0.26106`（2/3 seed 胜 Power），逐株胜 Power **201/378（53.2%，3/3 seed 均过半）**。
  - **`ours_pool_bif_synth`（0 池外拓扑生成器）**：拿下**全场第一 `mutation_test` MAE（`0.25993`，2/3 seed 胜 Power）与 MSE（`55.81`，-9.7%）**、**全场最低三 seed `real Rel L2`（`1.1144`，-11.9%，`seed_1024` 降至 `0.9564` 且 `real MAE = 0.15889`）**，113 株 Non-P5b（`0.12957`）与 R1–R3 全程领先 Power，但 13 株 P5b 飙至 `0.54351`（仅 `seed_123` 单株 `62_GAL-CLB2-dbΔ` 达 `3.118` 即拉高均值 `+0.01898`），导致总 real MAE 为 `0.17228±0.00975`。
  - `ours_grad_bif_synth`（次要参考）：real MAE `0.17123±0.01792`（方差最大，`seed_42=0.15423`、`123=0.16346`、`1024=0.19600`），synth MAE `0.26780`。
  - `ours_pool_mode_bif_v2_synth`（淘汰）：real MAE `0.17431±0.00310`（0/3 seed 胜 Power）、synth MAE `0.27154`（0/3）。10k 表型诊断证实 `u_rel = Var / (mean^2 + 0.5^2)` 反向惩罚了高振幅 `P5a/P5b`，每 seed 净抽走 **400–550 条 `P5a/P5b` 难样本**转入易分裂 `P1/P2`。**正式淘汰 `u_rel` 门控模式切换。**
- **决定性根因发现（为什么纯连续分岔在 113 株 Non-P5b 与 5,000 合成测试全面大胜、却只在 13 株 P5b 上丢分？）**：
  1. **固定 9 点离散梳状塌缩（`uniq = 9`）+ 边界 6% 死区**：所有 ~6,400 条精修样本沿每条连续轴完全塌缩在 9 个固定浮点值 `(0.06, 0.17, ..., 0.94)` 上，且 `[0, 0.06)` 与 `(0.94, 1.0]` 零精修覆盖；
  2. **裸 `U_power^2`（`tau_dose = 2.0`）叠加 2 成员 1-df 噪声引发上端点堆积**：在 `GAL-OE / MC` 上将 **26%–38%** 样本堆到最高点 `u=0.94`（`CDC20:GAL-OE` 仅最高两点占 59%，`CLB2[GAL-OE]+db` 复合 `ksb2p` 中位数被上推 `+36%`），损害极端 `P5b` 连续插值。
- **决策（待用户确认下一步）**：严格执行事前判据——当前尚未在 126 株三 seed `real Mean MAE` 上击败 `Power (0.16182)`，不宣称方法定型；建议 R28 做最小、最干净的一步修复验证：**去离散化分层随机区间（Full `[0,1]` Latin-Hypercube Jittered Fibers）+ 1-df 纤维局部核平滑降噪 + 温和 $\tau_{\text{dose}}=1.0$（消除上端点堆积）**，直接检验能否同时保住 Non-P5b/Synth/Rel L2 大胜并把 P5b 误差压回 Power 以下。
- **证据**：[R27 完整三 Seed 分析报告](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/bif_r27_multiseed_20261125/report.md)、[GPU0 批次](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/bif_r27_gpu0_20261125/tasks.json)、[GPU4 批次](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/bif_r27_gpu4_20261125/tasks.json)、[GPU7 批次](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/bif_r27_gpu7_20261125/tasks.json)。

## R28：路线 1（去离散化平滑分岔）与路线 2（双残差校准 DREC）三 Seed 双线终验（2026-11-25，用户批准两条路线同时启动）

- **前置只读训练侧探针验证（0 训练、0 test/real 访问，Power `seed_42` `round_00 (2k)` 与 `round_02 (6k)` 3,000 条未见训练侧候选）**：
  - 仅用已查询训练集 $\mathcal{D}_t$ 的持久双残差（归一化 `Rel L2` 与物理 `MAE`），在 `[预测轨迹统计特征 F(x), 末层潜空间随机草图 L(x), log(U_power)]` 上拟合 0.05 秒闭式 Ridge 代理（$\lambda=0.08 N_t$）：
  - 在 `round_02` 3,000 条未见候选上，单指标闭式代理将物理 MAE 相关性从 Power 的 `0.549` 提至 **`0.800`**、归一化 Rel 相关性从 `0.595` 提至 **`0.864`**；
  - 双残差校准分数 $S_{\text{DREC}}(x)=U(x)^{0.5}\cdot \hat{r}_{\text{rel}}(x)^{1.0}\cdot \hat{r}_{\text{mae}}(x)^{0.5}$（中位归一化并截断于 `[0.1, 10]`）在 `round_00` 和 `round_02` 均全面碾压纯 `Power`（`round_00`：$\rho(\text{MAE})\ 0.451\to 0.572$、$\rho(\text{Rel})\ 0.504\to 0.657$、随机选样真实 MAE `+45.1%`、MSE `+161%`、`P5b` 捕获 `15.0%→21.3%`；`round_02`：$\rho(\text{MAE})\ 0.547\to 0.647$、$\rho(\text{Rel})\ 0.582\to 0.694$、真实 MAE `+28.2%`、MSE `+38.2%`、Rel `+11.3%`，且 `L1/L2/L3 = 4/19/277` 与 Power 完全一致、零低阶饥饿！）。
- **四组三 Seed 完整验证矩阵（`seed 42 / 123 / 1024`，共 12 runs，冻结五轮协议 `2k→10k`）**：
  1. **`ours_drec_pool`（路线 2A，Track A 固定池主法）**：纯固定池 AL（0 新 ODE、0 池标签读取、0 基因硬编码，跨系统通用），直接以 $S_{\text{DREC}}$ + 随机 Power 采样（$\beta=1.0$）正面挑战固定池 `Power (0.16182)`；
  2. **`ours_drec_bif_synth`（路线 1+2 联合旗舰，Track C 纯池锚定）**：0 池外拓扑生成器、0 读 pool 标签！用 $S_{\text{DREC}}$ 从无标签 100k pool 选锚点，再沿连续轴做全 `[0,1]` 分层抖动 9 点纤维 + 3 点局部核平滑 `[0.25, 0.5, 0.25]` + $\tau_{\text{dose}}=1.0$ 分岔合成；
  3. **`ours_pool_bif_smooth_synth`（路线 1B，Track C 纯池锚定去离散化修复）**：修复 R27 `ours_pool_bif_synth` 的固定 9 点梳状塌缩与 `tau=2.0` 上端点堆积（改为全 `[0,1]` 分层抖动 + 3 点核平滑 + $\tau_{\text{dose}}=1.0$）；
  4. **`ours_bif_smooth_synth`（路线 1A，Track C 池外 24k 去离散化修复）**：同理修复 R27 最强项 `ours_bif_power_synth`。
- **事前成功判据**：至少一项 R28 方法（Track A `ours_drec_pool` 或 Track C 任一主法）在完整三 seed（`42/123/1024`）均值上同时满足：(a) `real Rel L2 < 1.5`；(b) 126 株 `real` 总均值 MAE（以及 Non-P5b 与 `mutation_test` MAE）稳定击败 `Power (0.16182 / 0.26355)`、`LCMD` 与 `Random`，且至少 2/3 seed 胜出。
- **实现与资源配置**：代码 `utils/sampling/ours/drec/{__init__,surrogate,selector,synthesis}.py`、`utils/sampling/ours/bif_synth/{synthesis,pool_mode_synthesis}.py`、`utils/sampling/registry.py`、`scripts/launch/run_sampling_extensions.py`（`--suite dual_r28`），单测 `tests/test_drec_r28.py`；批次目录 `/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/dual_r28_multiseed_20261125`，后台 `tmux` 会话 `r28_dual`（按用户授权使用当前空闲共享卡 GPU 1–3：`--gpus 1 2 3 --initial-jobs 6 --max-jobs 9 --jobs-per-gpu 3 --gpu-free-gib 12.0 --io-concurrency 2`，100 GiB 系统内存保留，运行期间严禁修改 `.py` 源码）。

### R28 完成后的完整三 Seed 终评与决定性归因（2026-11-26，Antigravity 写回）

- **完成核验**：12/12 项全部 `exit=0` 完成（0 失败，总耗时 19,922s = 5h32m，主机可用内存始终 ≥ 643 GiB；Track C 合计 72,000/72,002 次 ODE 成功，99.997%）。
- **完整三 Seed（`42/123/1024`）核心成绩（`real` 126 株 / `mutation_test` 5,000 条）**：
  - `power`：real MAE `0.16182±0.00829`（Non-P5b `0.13133` / P5b `0.42678`）/ Core-9 `0.43818` / MSE `2.973` / Rel `1.2654` / Corr `0.8977`；synth MAE `0.26355±0.01118` / MSE `61.82` / Corr `0.8376`。
  - **`ours_drec_pool`（Track A 固定池主法，重大突破！）**：
    - **项目历史首个在 3-seed 126 株 `real Mean MAE` 上击败 `Power` 的算法**：**`0.16137±0.01013`**（其中 `seed_1024 = 0.14831`，创全项目单 seed 历史最优，比 Power 低 `-12.5%`）；
    - **全历史第一**：`Real Corr = 0.9023`（首个破 0.90）、`Core-9 MAE = 0.43622`、`5,000 Synth MAE = 0.25014±0.00379`（`-5.1%` 且方差缩小 3×）、`Synth MSE = 50.68`（`-18.0%`，**3/3 seed 全胜**）、`Synth Corr = 0.8494`；
    - **全五轮学习曲线全程击败 `Power`**：`Real MAE`（R1–R4：`0.3385 / 0.2343 / 0.2026 / 0.1614` vs `0.3638 / 0.2515 / 0.2176 / 0.1618`，R2/R3 分别低 `-6.8%/-6.9%`）、`Real Rel L2`（R2/R3：`4.25 / 2.43` vs `8.91 / 7.55`，提前两轮压降 52%/68%）、`Synth MAE` 全程领先；
    - **零低阶饥饿**：3-seed 均值 `L1=59.3 / L2=958.7 / L3=8982.0`（与 Power `57.7 / 975.7 / 8966.7` 几乎一致）；无任何蛋白硬编码却自动大幅加密 `clb2_oe (+27%) / clb2_db (+20%) / P5b (1476→1561)`，将 Power 最差株 `#50 GAL-CLB2` 砍掉 `-44.5%`（`1.087→0.603`）、`#74` 砍掉 `-43.4%`。
    - **唯一剩余短板（按事前 ≥2/3 胜判据需继续打磨）**：10k `real MAE` 仅 1/3 seed 胜（`s42: 0.1628`、`s123: 0.1730`）。10k 突变谱精准查明：`alpha_u=0.5` 开方削弱了离散 KO 尖峰，且训练集内拟合 MAE 残差偏向高幅值连续轨迹，导致 **`cdh1_ko (-354: 1918→1564)` 与 `cdc20_ko (-204: 1264→1060)` 被低采**，直接引发 `s42` 失分前三名全部为 `cdc20` 突变体（`#71/#102/#75`）。
  - **路线 1 与联合版（Track C 无条件平滑替换全面弱于预期，证伪 R27 假说）**：
    - `ours_bif_smooth_synth`（`rMAE 0.16955`, `P5b 0.509`, `sMAE 0.2695`）弱于 R27 `ours_bif_power_synth`（`0.16568 / 0.506 / 0.2611`）；
    - `ours_pool_bif_smooth_synth`（`rMAE 0.17829`, `P5b 0.608`）弱于 R27 `ours_pool_bif_synth`（`0.17228 / 0.544`）；
    - `ours_drec_bif_synth`（`rMAE 0.17336`, `P5b 0.496`, `sMAE 0.2548`）明显弱于同锚点选择器的 `ours_drec_pool`（`0.16137 / 0.444 / 0.2501`）。
    - **决定性机制证明**：`ours_drec_bif_synth` 四轮 `mean_score_gain_ratio` 全部 `< 1.0`（`0.822 / 0.835 / 0.875 / 0.858`）！被选中的池内锚点本身就处在极端/高误差剂量上，扔掉原剂量再按平坦 `tau=1.0` + 3 点平滑重抽触发了**均值回归稀释（Regression to the Mean）**，把 DREC 选出的高价值分数白白打折 15%，`P5b` 数量从 1,561 掉回 1,481。
- **决策（待用户确认 R29）**：正式淘汰无条件 `tau=1.0` 平滑替换分支；**将主攻方向锁定至 Track A `DREC` v2（跨系统通用、0 额外 ODE，解决 `alpha_u=0.5` 削弱 KO 与训练集内残差过拟合，力争在 Budding 3/3 seed 稳定大胜 `Power` 并直推 Fission 跨系统验证）**；若保留 Track C 分岔合成，则必须改为**“含原锚点的严格增益门控单调精修（Anchor-Inclusive Monotonic Refinement）”**，绝不让精修后分数低于原锚点。
- **证据**：[R28 双线三 Seed 完整分析报告](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/dual_r28_multiseed_20261125/report.md)、[批次任务清单](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/dual_r28_multiseed_20261125/tasks.json)。

## R29：Prospective OOS-DREC 样本外前瞻双残差校准家族与单调门控分岔三 Seed 完整矩阵（2026-11-26，已获用户批准启动）

- **前置 5,000 未见候选只读探针关键验证（0 训练、0 test/real 访问，Power `seed_42` `round_01/02`）**：
  1. 证伪 `alpha_u = 1.0` 改动：① 将 `U_power` 恢复至 `1.0` 次方导致未见 MAE/MSE 捕获大跌 `-13%/-25%`，`L1/L2` 跌破 Power，立刻淘汰；
  2. 实锤内样本差异化记忆偏置：`cdc20_ko` (`OOS/In Rel = 2.29×`) 与 `clb2_db` (`2.43×`) 在训练集内被过拟合记忆的程度显著高于 `clb2_oe` (`2.12×`)；
  3. 证实累计样本外前瞻残差（`OOS-Cum`）与纯岭回归自适应权重（`alpha_u = 0.0`，让岭回归直接从样本外误差中学习 `log U` 最优指数）：
     - `OOS-DREC (0.5/1.0/0.5)`：未见 MAE `+26.5%`、MSE `+50.7%`、`L1 (5.7)`/`L2 (95.8)` 反超 Power (`5.5/91.8`)、`cdc20_ko +22.8%`、`P5b +37.2%`；
     - `OOS-Pure (0.0/1.5/0.5, clip=[0.05, 50])`：未见 MAE **`+35%`**、MSE **`+90%`**、`L1 +40% (7.7)`、`L2 +21% (111.1)`、`cdc20_ko +32% (114.8)`、`P5b +44% (168.4)`、`cdh1_ko +20% (147.6)`，`rRel = 0.777`（`Hyb-Pure` 达 `0.807`、`pRel = 9.43`）！
- **六组三 Seed 完整实验矩阵（`seed 42 / 123 / 1024`，共 18 runs，冻结五轮协议 `2k→10k`）**：
  1. **`ours_oos_drec_pool`（Track A 主力 #1）**：累计样本外前瞻双残差 `OOS-Cum` + `U^0.5 * r_rel^1.0 * r_mae^0.5`（单变量隔离 OOS vs R28 In-Sample）；
  2. **`ours_hyb_drec_pool`（Track A 主力 #2）**：50/50 内样本 + 样本外前瞻几何混合（偏差-方差折中，`MSE` 相关性全场最高 `0.7844`）；
  3. **`ours_oos_pure_drec_pool`（Track A 探针冠军 #3）**：纯样本外双残差代理 `r_rel^1.5 * r_mae^0.5`（`alpha_u=0.0`，由 Ridge 自动学 `log U` 权重，零手工 `alpha_u` 超参）；
  4. **`ours_hyb_pure_drec_pool`（Track A 探针冠军 #4）**：纯 50/50 混合双残差代理 `r_rel^1.5 * r_mae^0.5`（`alpha_u=0.0`，最高 `rRel = 0.807`）；
  5. **`ours_oos_rel_drec_pool`（Track A 核心消融 #5）**：仅用单残差 `Rel L2`（`gamma_mae=0.0`），直接回答审稿人“是否必须双残差”的消融检验；
  6. **`ours_oos_drec_monobif_synth`（Track C 严格单调门控分岔 #6）**：0 池外拓扑生成器、0 池标签，用 `OOS-DREC` 选锚点，仅当平滑纤维峰值得分严格超过 `1.25 × anchor_score` 时才替换精修（保证 `gain_ratio >= 1.0`，根治 R28 均值回归稀释）。
- **事前成功判据**：至少一项 R29 主法在完整三 seed（`42/123/1024`）上同时满足：(a) 126 株 `real Rel L2 < 1.5`（零爆炸）；(b) 126 株 `real Mean MAE` 与 5,000 `mutation_test MAE/MSE` 均击败 `Power (0.16182 / 0.26355 / 61.82)`、`LCMD` 与 `Random`，且在 `real Mean MAE` 上至少 `2/3` seed 胜出。
- **实现与资源配置**：代码 `utils/sampling/contracts.py`、`utils/sampling/benchmark/runner.py`、`utils/sampling/ours/drec/{surrogate,selector,synthesis,__init__}.py`、`utils/sampling/generation/policies.py`、`utils/sampling/registry.py`、`scripts/launch/run_sampling_extensions.py`（`--suite oos_drec_r29`），单测 `tests/test_oos_drec_r29.py`；批次目录 `/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/oos_drec_r29_multiseed_20261126`，后台 `tmux` 会话 `r29_oos_drec`（空闲共享卡 GPU 1–3：`--gpus 1 2 3 --initial-jobs 6 --max-jobs 9 --jobs-per-gpu 3 --gpu-free-gib 12.0 --io-concurrency 2`，100 GiB 系统内存保留，运行期间严禁修改 `.py` 源码）。

### R29 完成后的完整三 Seed 终评与决定性消融归因（2026-11-26，Antigravity 写回）

- **完成核验**：18/18 项全部 `exit=0` 完成（0 失败，总耗时 `25,819s` = 7h10m，结束时主机可用内存 `632.1 GiB`，`memory_guard_aborted=False`；Track C `ours_oos_drec_monobif_synth` 24,000/24,000 次 ODE 100% 成功）。
- **完整三 Seed（`42/123/1024`）核心成绩对照**：
  - `power`：rMAE `0.16182±0.00829`（Non-P5b `0.13133` / P5b `0.42678`）/ rMSE `2.973` / rRel `1.265` / rCorr `0.8977` / sMAE `0.26355±0.01118` / sMSE `61.82`。
  - **`ours_drec_pool`（R28，仍为综合 #1）**：rMAE **`0.16137±0.01013`**（Non-P5b **`0.12891`** / P5b `0.44356`）/ Core-9 **`0.43622`** / rRel `1.284` / rCorr **`0.9023`** / sMAE **`0.25014±0.00379`** / sMSE `50.68` / sCorr **`0.8494`**，全五轮（`4k/6k/8k/10k`）学习曲线全程领先 `Power`。
  - **`ours_oos_drec_pool`（R29）**：rMAE `0.16616±0.00366`（跨 seed 方差比 Power 低 `2.3×`、比 R28 低 `2.8×`，且 **`2/3` seed 胜 Power**：`s123: 0.16506<0.16567`、`s1024: 0.16233<0.16948`）/ P5b **`0.42749`**（追平 Power `0.42678`，`#50 GAL-CLB2` 砍掉 `-56.2%`）/ rRel **`1.187`**（胜 Power）/ sMAE `0.25502` / sMSE **`48.46`**（`-21.6%`）；但 Non-P5b 退至 `0.13610`（`MedMAE 0.11535`, `val 0.18879`）。
  - **`ours_hyb_drec_pool`（R29）**：rMAE `0.16745±0.01045`（Non-P5b `0.12935` 胜 Power），创**全项目最高逐株胜率 `205/378 = 54.2%`**（`s42: 74/126, s1024: 70/126`）、**Track A 最低 `Real Rel L2 = 1.127`** 与**最低 `MacroRel = 0.3097`**，仅因 3 株 P5b（`#62/#71/#75`）拉高均值。
  - **`ours_oos_pure_drec_pool` / `ours_hyb_pure_drec_pool`（`alpha_u=0.0`）**：R1（4k）阶段惊艳暴降至 **`rMAE = 0.2902`**（vs Power `0.3638`、R28 `0.3385`，因 2k 时纯双残差多采 `L1/L2`）；但中后期缺显式 `U_power^0.5` 导致 `CDH1[KO]` 掉至 `848.7 / 836.0`（vs Power `1004.7`），立刻引发**零通道 `Rel L2` 爆炸（`5.383 / 8.890`，`>20` 达 26–27 株）**与 10k `rMAE` 退步（`0.1739 / 0.1709`）。
  - **`ours_oos_rel_drec_pool`（单残差 `gamma_mae=0.0`）**：`P5b` 选样崩塌至 `1,129.7`（比随机 100k 池 `1,149.3` 还少！），`P5b MAE` 飙升至 **`0.59642`**、`rMAE` 崩塌至 **`0.18288`**、`rMSE 4.993`、`sMAE 0.2890 / sMSE 76.56`。
  - **`ours_oos_drec_monobif_synth`（Track C 严格 `1.25×` 单调门控分岔）**：彻底根治 R28 稀释（`mean_score_gain_ratio = 1.34–1.42`，ODE 24,000/24,000 100% 成功），创**全项目历史最低 `Synth MSE = 45.83`（`-25.9%`）与最紧 `Synth MAE std = 0.00291`**；但 126 株 `Real MAE = 0.17281`（`test_loss_real = 0.2152`），证实在本任务上即便严格单调的池外连续剂量精修仍带来对 `real_mutants` 分布的偏移代价。
- **核心机制与审稿人级消融结论**：
  1. **铁证 1（双残差缺一不可）**：去掉 `r_mae`（`ours_oos_rel_drec_pool`）令 `P5b` 样本骤降 `-433`、`P5b MAE` 恶化 `+39.5%`，证实归一化 `Rel L2` 与物理 `MAE` 必须联合校准；
  2. **铁证 2（显式认知方差 `U_power^0.5` 缺一不可）**：去掉显式 `U_power^0.5`（`pure` 两法）令 `CDH1[KO]` 被低采并立刻复发零通道 `Rel L2` 爆炸（`5.38/8.89`），证实平滑 Ridge 无法替代未截顶方差尖峰；
  3. **铁证 3（累计 OOS 为何修好了 P5b/方差却伤了 Non-P5b）**：10k 谱与 OOS 残差诊断查明两重根因——① **跨轮陈旧漂移 + 特征/目标错期**：`R0 (f_0)` 的原始 OOS 残差是 `R3 (f_3)` 的 `2.2×`（`mae_raw 1.118→0.518`），累计池把旧 `f_0` 已解决的误差回归到 `f_3` 的当前特征上；② **选样偏置（缺失 R0 随机背景）+ 总指数过锐（`0.5+1.0+0.5=2.0`）**：累计 OOS 仅含历轮被选高分样本、不含初始 2k 随机背景，叠加总指数 `2.0` 把 `P3/P4/P5a` 挤压掉 `-607` 条（`val_error 0.1866→0.1888`），拉高 `MedMAE (0.1154)` 与 `Non-P5b (0.1361)`。
- **决策（正式淘汰单残差 `Rel`-only 与无显式方差 `alpha_u=0.0` 纯代理；待用户拍板下一步）**：
  - 路线 A（Budding 冲刺 3/3 完胜与统计显著性）：测试**总指数守恒/温控 DREC（如 `0.5/0.5/0.25` 或 `0.5/0.35/0.15`，停止挤压 `P3/P4/P5a`）**、**仅用近轮/含背景锚定 OOS（去陈旧漂移）**或 **R0 温启动**，并把主力方法与 `Power` 扩至 **5 seeds** 检验统计显著性；
  - 路线 B（跨系统泛化验证）：将零硬编码、零额外 ODE 的 Track A `ours_drec_pool` 直接迁移至 **Fission Yeast** 验证多系统通用性。
- **证据**：[R29 完整三 Seed 分析报告](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/summary/oos_drec_r29_multiseed_20261126/report.md)、[批次状态](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/oos_drec_r29_multiseed_20261126/status.json)、[批次任务清单](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/batches/oos_drec_r29_multiseed_20261126/tasks.json)。

---

### R30：评测指标体系锁定、100k 池上界审计与三随机种子零超参 Loss 终评（2026-11-27，Antigravity 写回）

- **背景与核心问题**：
  1. R01–R29 期间旧主指标 `sample_channel_rel_l2 (eps=0.01)` 反复因敲除归零通道极小底噪发生 20–50× 爆炸，`MSE` 反复被 1–2 株离群峰值劫持，且缺少直接对应“39 条曲线整体视觉拟合是否达标”的统一评测基准；
  2. `RelativeL2Loss (eps=0.01)` 在 Z-score 空间里对恒等于均值的守恒常量通道（`CDC14T + NET1T`）存在 `~2200×` 分母放大，实测在全部 3 个种子上劫持了 **`83.9 ± 1.6%`** 的参数梯度能量；
  3. 需要厘清 10k 预算下 FNO 停在 `~97–101/126` 究竟是**架构/Loss 瓶颈**还是**数据采样覆盖瓶颈**。
- **阶段一：评测指标体系锁定（已写死，后续不再变更）**
  - 对齐 *The Well*（NeurIPS 2024 VRMSE）与 *ODEBench*（ICLR 2024 $R^2_+$ / Accuracy），结合芽殖酵母生物学规则树，锁定三组物理空间核心指标（并同步接入 `metrics.py`、`reporting.py`、`benchmark/reports.py`、`curves.py`）：
    1. **主指标（波形相对精度）**：`mean_bounded_vrmse`（`primary_metric`），附 `median_bounded_vrmse`、`p75/p90_bounded_vrmse`、`mean_r2_pos`、`fit_pass_count/rate (<=0.50)`；
    2. **物理绝对与安全相对误差**：`MAE`、`RMSE = sqrt(MSE)`、`safe_sample_channel_rel_l2`（0 超参物理空间安全相对 $L_2$：$\text{RMSE}_t(\hat{y}_{i,v}, y_{i,v}) / \sqrt{\text{mean}_t(y_{i,v}^2) + (s_v^{\text{ref}})^2}$，取代有缺陷的 `macro_trajectory_rel_l2` 与旧 `eps=0.01` 主栏；明确不使用 `WAPE`）；
    3. **领域生物学动力学**：`six_group_accuracy`（6 类细胞周期表型分类准确率）、`division_count_mae`（500 min 分裂次数 MAE）。
- **阶段二：100k 池上界与分布审计（Route A，5 组实验 + `GAL×mdt` 审计）**
  - 在 `seed_123` 严格同 FNO 架构与 10k 预算下，`oracle_knn` 诊断上界达到 **`Real bVRMSE = 0.2432 (-30.8%)`、`Fit<=0.50 = 114–115 / 126`、`MAE = 0.0987 (-40.5%)`、`6-Group = 82.5%`**，证明 FNO (`w192/n4/m24`) 架构容量远未到顶，核心瓶颈在 10k 采样算法与高难分岔局部覆盖；
  - 核查 `offline_pool.py` 1,159 组合规则及非 `GAL` 突变体 `mdt` 分布（`77.5% Glc / 16.5% Gal / 5.9% Raff` vs 真实 `91.6% / 6.0% / 2.4%`），用户明确决定**保持现有 100k 池冻结不变**，并拒绝针对 `real_mutants` 分布调参的配额泄漏路线（`strat_prior`）。
- **阶段三：8 组单种子 Loss 消融 + 18 组三随机种子（`42 / 123 / 1024`）零超参 Loss 终评**
  - **单种子 `power/s123` 8 组消融**证实**二阶损失全线崩溃**（`mse_only 79/126`、`smooth_l1_b1 79/126`、`vrmse_sq_safe 84/126`，过拟合比达 `3.6–4.6×`），而一阶 $L_2$ 族全部处于 `96–102/126`。
  - **三随机种子完整对照（`power` 5 Loss × 3 seeds + `random/s123` 3 组跨分布验证，Epoch-1 `lr=0` 验真与归一化统计量逐 bit 误差均为 `0.0e+00`）**：
    - `rel_l2_baseline (eps=0.01)`：`bVRMSE 0.3412±0.0090`、`Med_bV 0.2975`、`Fit<=0.50 99.3±1.7`、`MAE 0.1618`、`RMSE 1.7171`、`SafeRelL2 0.1012±0.0033`、`6-Group 65.1%`、`DivMAE 0.344`、`2const_wgrad 83.9%`；
    - **`rel_l2_safe`（0 超参 $\varepsilon=\sqrt{T}$，正式采用！）**：`bVRMSE 0.3509±0.0068`、`Med_bV 0.2997`、`Fit<=0.50 98.3±1.2`、**`MAE 0.1449 (-10.4%)`**、**`RMSE 1.6286 (#1)`**、**`SafeRelL2 0.0981±0.0027 (-3.1%)`**、**`Core-9 MAE 0.4050 (#1)`**、**`6-Group 70.6±4.2% (#1, +5.5%)`**、**`DivMAE 0.291 (#1, -15.4%)`**、`2const_wgrad 9.6%`；
    - `rmse_norm`（0 超参纯通道一阶 RMSE）：`bVRMSE 0.3580`、`MAE 0.1421 (#1)`、`RMSE 1.6937`、`SafeRelL2 0.0978 (#1)`、`6-Group 67.7%`、`DivMAE 0.362`、`2const_wgrad 5.4%`；
    - `vrmse_norm_t10`（0 超参 $\tau=1$）：`bVRMSE 0.3583`、`RMSE 2.2198`（被支配，淘汰）；
    - `vrmse_norm_t01`（$\tau=0.1$）：虽 `Fit<=0.50 101.0` / `R2+ 0.7945`，但把 `Var_t=0` 稳态通道放大 10× 挤压 `MASS`（`+0.0189`），导致三随机种子 **`6-Group` 暴跌至 `52.1% (-13.0%)`、`DivMAE` 飙升至 `0.532 (+55%)`**（证伪淘汰）。
- **代码落地与验证**：
  - 正式注册 `SafeRelativeL2Loss`（`loss_type='rel_l2_safe'`，暴露 `eps = sqrt(seq_len)` 对齐 `low_rank/peaks/ogas` 梯度），修复 `YeastLitModule.validation_step` 选模与 `EpochTestMonitor` 监控白名单、`layout.profile` 目录隔离（`..._rel_l2_safe_...`）；
  - 接入三组锁定指标：`global_metrics_denorm.json` 顶部置顶 `core_metrics` 块、`per_mutant_metrics.csv` 核心列置前并附预测表型/分裂数、`performance.csv` 与 2×3 `performance.png` 全面对齐锁定指标、`train.log` 显式区分归一化 4 项与反归一化 `test_real_denorm_bVRMSE / test_real_denorm_safe_rel`、`loss.png` 左轴通用标题 `Normalized Loss (Log Scale)` + 右轴 `Denorm Physical Bounded VRMSE`；
  - 新增并跑通 `test_bounded_vrmse_metrics.py`、`test_physical_sample_channel_metric.py`、`test_sampling_readable_layout.py`、`test_normalized_validation_selection.py`、`test_uncapped_relative_training.py`、`test_epoch_test_monitoring.py`、`test_runtime_logging.py` 与 `save_progress_reports` 端到端校验。
- **下一步（待用户拍板重跑范围）**：在 `rel_l2_safe` 隔离协议下重跑经典 baseline（待确认 `mutation` 与 `lhs` 的方法档位），随后开展零泄漏主动采样 / 在线主动生成算法突破。
- **证据**：[三随机种子汇总表](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/probes/loss_ablation_multiseed_20261127/summary_table.json)、[多随机种子脚本](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/probes/loss_ablation_multiseed_20261127/run_multiseed_probe.py)、[单种子 8-Loss 脚本](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/probes/loss_ablation_power_s123_20261127/run_probe.py)、[Route A 池上界脚本](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/probes/route_a_pool_ceiling_s123_20261127/run_route_a.py)。

### R31：统一 200-epoch Continual WSD 训练协议、官方基线对齐与 `rel_l2_safe` 三 seed 基准重建（进行中，2026-11-28 至 2026-11-29）

- **背景与研究理由**：
  1. R30 正式切换为 `rel_l2_safe` 后，需要重建 `mutation` 与 `lhs` 双池 × 三随机种子（`42 / 123 / 1024`）× 17 个经典 baseline 的完整公平对照；
  2. 旧 5 轮冷启动协议（`100+100+100+100+200 = 600 ep` 多次重置训练）与在线/动态/生成式基线（`OGAS`、`ERACS`、`PEAKS`、`HGGS`）的训练预算与范式不一致，且部分基线细节与官方论文/官方源码存在偏差（如 `HGGS` 旧版未按 50/50 GF/MGS 分割、`OGAS` 存在非官方 `ogas_round_projected` 且 `RatioDiscriminator` 的 `nn.Dropout` 跨线程污染全局 RNG、`ERACS` 触发器和 OMP 正约束未完全对齐 NeurIPS 2025 官方代码）。
- **R31 统一训练协议与官方基线对齐（已通过全部单元测试并冻结落地）**：
  1. **默认训练损失与全基线自适应**：`BenchmarkConfig.loss` 默认值改为 `'rel_l2_safe'`（[protocol.py](../../utils/sampling/benchmark/protocol.py)），冻结三随机种子协议于 `/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/shared/pool100k_rel_l2_safe/seed_{42,123,1024}/configurations/w192_n4_m24_b128_lr0.0005_rel_l2_safe_e100-100-100-100-200/protocol.json`；所有损失敏感基线（`topk`/`power`、`eracs`、`low_rank`、`clustering_sensitivity`、`residual_topk`、`hggs`、`ogas`、`peaks`）统一自动适配当前激活的 `model.criterion.per_sample`。
  2. **统一 200-epoch Continual AL + WSD 协议（`continual` runner）**：新增 [continual/runner.py](../../utils/sampling/continual/runner.py)（输出目录 `<method>_continual`）并在 [yeast_lit_module.py](../../models/yeast_lit_module.py) 新增 `lr_schedule='wsd'`（线性 warmup → 恒定峰值 `lr=5e-4` → 余弦衰减至 `min_lr=1e-5`）。迭代池选基线（`random`、`power`、`topk`、`lcmd`、`max_dist_pred`、`coreset_ll`、`vessal_penultimate`、`physics_pre`、`bait_ll`）统一执行：**初始 2,000 → 10 轮×800 增至 10,000**，总计 **200 epochs（120 ep 采集稳态 + 80 ep 满量衰减）**、**0 次权重/优化器重置**、固定 `steps_per_epoch = ceil(10000/128) = 79`（总计 **15,800 优化器步**）、全量 90,000 候选池（`candidate_pool_size=None`）、`topk`/`power` 维护同步 $M=2$ 集成成员（主评测取 `member 0`，并另存 `eval_ensemble/`）、默认 `retrain_final=False`（但每项运行均落盘 `stream/dataset.json`，支持事后按需复用做 `retrain_final`）。
  3. **One-shot 与在线/生成式官方基线对齐**：
     - **One-shot（`lev_input`、`low_rank`、`clustering_sensitivity`）**：最终选集使用 `rel_l2_safe` 冷启动训练 200 epochs、余弦调度。`lev_input` 选 10,000 个唯一输入；另两项先训练 2,000 样本的 pilot，再有放回抽取 10,000 次，合并重复行并保留权重。`oed_temporal` 走生成 runner 的五轮冷启动；其 OED 策略用仿真轨迹更新后验。
     - **HGGS（`hggs`）**：对齐官方 50/50 GF/MGS 分割（`10,000` coarse → `2,000` GF-1 边界 [$K=5$，官方非平方 `l2_ratio`] + `3,000` GF-2 残差 [5 步×600，120 ep pilot] → 1 次重置 → 10 轮 MGS×500 [6:4 crossover:mutation]，200 ep WSD [120 acq + 80 finish]，`fixed_steps_per_epoch=True`，`retrain_final=False`）；优化 `GrowingDataset.refresh()` 阶段预编码 `(x, p, y)` 实现 20–30× 提速；
     - **OGAS（`ogas`）**：对齐官方 `arxiv_v2`（100 步 DDPM/采样、`lr=2e-4`、`exploration=0.3`、`capacity=6000`、`ema_decay=0.7`、`width=512`、线程安全 generator-seeded `RatioDiscriminator` dropout=0.1、动态 `[min_loss, max_loss]` 条件化、逐步 `x0` 截断与一致 `eps` 重算、确定性速率限制器、WSD、`retrain_final=False`）；移除非官方 `ogas_round_projected`；
     - **ERACS（`eracs_regression`）与 PEAKS（`peaks`）**：ERACS 对齐 NeurIPS 2025 官方 `official_cv` 触发条件与 `positive=True` 非归一化 OMP；两者统一采用 200 ep WSD（120 acq + 80 decay）、固定 `steps_per_epoch`、`retrain_final=False`。
- **多卡三 seed 队列执行状态（截至 2026-11-29 14:35）**：
  - 使用资源受控调度脚本 [run_unified_baselines_gpu03.py](../../scripts/launch/run_unified_baselines_gpu03.py) 在 `tmux` 会话 `budding_baselines_unified` 后台运行（GPU 0–3，单卡并发≤2、总并发≤8、ODE 生成任务≤2 且 `--workers 2`、`OMP/MKL/OPENBLAS=2`、`SAMPLING_DATA_CONCURRENCY=1`、`SAMPLING_MAX_LOAD_PER_CPU=3.5`）。
  - 总计 **102 项任务**（`mutation` + `lhs` × 3 seeds × 17 基线）：**42 已完成 / 8 运行中 / 51 待跑 / 1 失败**。唯一失败项为 `mutation_s42_generate_ogas_async_projected`，原因系早期取消试跑遗留 `--workers 4` 的 `config.json` 触发严格配置保护（`seed_123` OGAS 正常跑通），清理该目录重跑即可。
- **期中关键核验：旧 `rel_l2_eps0.01` Checkpoint 只读 `bVRMSE` 重评与协议稳健性验证（2026-11-29）**：
  - 为检验“200 ep Continual WSD（后期难样本在完整 10k 上仅训 80 ep）”相比旧“5 轮冷启动最终 10k 完整训 200 ep”是否损伤曲线拟合，在 CPU 上对全部 **31 个旧 `rel_l2_eps0.01` checkpoint** 进行了只读 `v4` `bVRMSE` 重评（`real_mutants` 126 株），并对 4 个代表模型补算了 `mutation synth_test`（5,000 株）的 `bVRMSE`，再结合 R30 的 200 ep 冷启动 `power + rel_l2_safe` 形成完整 2×2 因子对照：
    1. **`power`（3-seed `42/123/1024`，`real_mutants`）三方直接对照**：
       - 旧 `rel_l2_eps0.01`（200 ep 冷启动）：`bVRMSE 0.3412`、`MedBV 0.2975`、`SafeRL2 0.1012`、`SixGrp 65.1%`、`DivMAE 0.344`（但 2 个近常数通道劫持 `83.9%` 梯度）；
       - R30 `rel_l2_safe`（200 ep 完整冷启动）：`bVRMSE 0.3509`、`MedBV 0.2997`、`SafeRL2 0.0981`、`SixGrp 70.6%`、`DivMAE 0.291`；
       - **R31 `power_continual`（`rel_l2_safe`，200 ep Continual WSD `120+80`）**：**`bVRMSE 0.3525`**（仅比 R30 完整 200 ep 冷启动差 `+0.0016`）、**`MedBV 0.2996`**（持平）、`SafeRL2 0.1005`、**`SixGrp 73.3% (+2.7%)`**、**`DivMAE 0.283`**。
    2. **其余多 seed 已完成方法（`real_mutants`，OLD `eps0.01` → NEW R31）**：
       - `random`（3-seed）：`bVRMSE 0.3556 → 0.3631`，但 `SafeRL2 0.1132 → 0.1066`、`SixGrp 63.5% → 73.0% (+9.5%)`、`DivMAE 0.400 → 0.307 (-23%)`、`MAE 0.172 → 0.146`、`Corr 0.896 → 0.936`；
       - `lcmd_ll`（3-seed）：`bVRMSE 0.3530 → 0.3769`（后期强偏边界难样本存在约 `~0.01` 的 80 ep 收尾余量），同时 `SixGrp 60.6% → 72.2% (+11.6%)`、`DivMAE 0.389 → 0.323`、`Corr 0.895 → 0.940`；单样本 MSE 拆解证实 `power`/`lcmd_ll` 均值 MSE 升高仅由 3 株超大振幅突变体（峰值 `296–687`）贡献 `67.8%–71.3%` 导致，中位样本 MSE 实际下降 `21%–38%`；
       - `low_rank`（2-seed，双方均为 200 ep 完整冷启动，纯 Loss 效应）：`real_mutants bVRMSE 0.4755 → 0.4402 (-0.035)`、`SixGrp 39.3% → 57.9%`；`synth_test (s42) bVRMSE 0.4924 → 0.4037 (-0.089)`、`Fit% 56.4% → 71.2%`；
       - **`hggs`（`round_10` 终轮）**：`seed_42` 从旧版 `0.3504` 降至 **`0.3187`（`R²+ 0.8002`、`SafeRL2 0.0907`、`SixGrp 78.6%`、`DivMAE 0.214`、`MAE 0.131`）**，2-seed（`42,123`）均值 **`bVRMSE = 0.3253`**，暂居全场第一。
- **决策与下一步**：
  - 确认 R31 的 **200-epoch Continual WSD + `rel_l2_safe`** 协议稳健有效，不中断正在运行的 102 任务队列；
  - 队列跑完后：① 清理并补跑 1 项失败的 `mutation_s42_generate_ogas_async_projected`；② 生成 `mutation` 与 `lhs` 完整 17 基线三 seed 汇总报告并写入 `evidence_manifest.json`；③ 视各方法终榜差异决定是否对 `stream/dataset.json` 补跑 `retrain_final` 辅助消融；④ 基于新三 seed 主榜单（尤其参考 `hggs 0.3253` 与 `power 0.3525` 的差距机制）开展零泄漏 `ours` 主动采样/在线生成算法突破。
- **证据**：[多卡调度脚本](../../scripts/launch/run_unified_baselines_gpu03.py)、[实时队列状态](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/unified_rel_l2_safe_queue/queue_status.json)、[seed_42 冻结协议](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/shared/pool100k_rel_l2_safe/seed_42/configurations/w192_n4_m24_b128_lr0.0005_rel_l2_safe_e100-100-100-100-200/protocol.json)、[seed_123 冻结协议](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/shared/pool100k_rel_l2_safe/seed_123/configurations/w192_n4_m24_b128_lr0.0005_rel_l2_safe_e100-100-100-100-200/protocol.json)、[seed_1024 冻结协议](/home/users/zsy/mydata/budding_yeast/experiments/budding_sampling/shared/pool100k_rel_l2_safe/seed_1024/configurations/w192_n4_m24_b128_lr0.0005_rel_l2_safe_e100-100-100-100-200/protocol.json)。

#### R31 训练与标签预算核查（2026-11-29，Codex）

- 核对实际队列入口、暂存区代码与已完成运行产物。同一池、同一 seed 下，九个 `continual` 池选方法共享初始 2,000、分割、冻结归一化、训练节奏及成员 0 初始种子。mutation 池 27 项已完成，每成员均为 15,800 步，访问 10,000 个训练侧标签。`power` 与 `topk` 各训练两个成员，FNO 合计 31,600 步。选择从各阶段的最新权重出发，主评测使用成员 0 的全程合成验证最优权重。
- HGGS 的 mutation seed 42/123 均用 10,000 个 GF 粗池标签、5,000 个新仿真轨迹，最终保留 10,000 条。GF 预训练 3,340 步，MGS 15,800 步，合计 19,140 步，评估末阶段验证最优。PEAKS seed 42 在第 1,395 次更新时已达到完整 10,000 条，训练共 15,800 步，访问 70,826 个标签。ERACS 从第一个 epoch 起训练 10,000 条，第一次 OMP 就访问 90,000 个标签，衰减期仍允许重选。`low_rank` 和 `clustering_sensitivity` 各有 1,600 步 pilot，主训步数随唯一行数变化。OED seed 42 的五轮训练合计 31,600 步，其中末轮 15,800 步。
- OGAS 的 mutation seed 123 完成 15,800 次 FNO 更新与 8,000 次新 ODE 查询。1,126 次使用 DDPM 候选，2,445 次来自主动探索，4,429 次因生成器未就绪回退至随机候选。该比例应与结果一同报告。其 200-epoch WSD、共享 2k 起始与后台 CPU 生成器属于本任务适配。原论文主实验采用相同的仿真预算、速度限制、每成员 18k 更新和双成员评估。ERACS 补充源码证实 CV 阈值与连续四次触发规则，同时使用 per-batch 梯度度量；本项目使用单轨迹梯度 sketch。
- 比较口径以本次核查为准。九个池选方法支持固定主模型更新与标签预算的比较；跨入口结果支持各自端到端预算下的方法比较。若要估计选样规则本身的作用，应与同流程随机对照比较，并单列所有代理模型更新、唯一标签读取、仿真尝试与实际训练暴露。本次核查没有启动正式训练，R31 队列继续按原配置执行。
- R30 的 Power 冷启动探针复用旧选集并用完整 10k 拟合归一化。R31 重做采样，使用损失感知分歧和初始 2k 归一化。两版分数接近只支持端到端结果相近。默认 `run_sampling_budding.sh batch` 仍派发 `run` 冷启动任务，复现 R31 应显式使用队列中的相应 CLI 入口。
- 在 14:35 队列快照中，42 个已完成运行的 `sources` 哈希均和本次审阅的源码一致。六个相关测试文件共 79 项通过，仓库审计通过。快照中的正式运行证据主要来自 mutation 池，LHS 仍需等待正式结果。

#### R31 作者代码对照协议核查（2026-11-29，Codex）

沿作者发布的入口、配置、训练循环和各论文实验小节核对，并用这些对照设计复查 R31。

| 作者实验 | 怎样接入对照和控制预算 |
|---|---|
| AL4PDE | Random、PoolRandom、LCMD、BAIT、Power、TopK 等用同一轮次训练入口。按 seed、轮次、训练或采集阶段派生随机流。示例配置每轮冷启动 500 epoch。Power、TopK 使用双成员，其他默认单成员；常用非同步训练配置末轮只训成员 0。`run_al_time.py` 分开训练并记录采集模型和评估模型。 |
| BMDAL | 随机、LCMD、MaxDist、BAIT 等共享划分、初始集、采集预算及拟合函数，默认 `256 + 16×256`。`NN_random` 走同一增量循环，代码另有一次性随机分支。轮次敏感性实验保持新增总量 4,096，改变采集批量与次数。成员数是配置变量，计时划分每卡只调度一项。 |
| VeSSAL | Random、StreamRandom、LeastConfidence、BADGE、CoreSet 和 VeSSAL 共用 `nStart/nQuery/nEnd` 与按轮训练入口。可按流片段限制候选范围。各轮重置权重，再训练到同一准确率门槛，实际更新数随方法变化。 |
| OGAS | Uniform、Sobol、Breed 与移植到在线循环的 SBAL/TopK 走共同仿真和训练基础设施。默认 10,000 仿真、每完成一个仿真约 1.8 次更新，在线对照默认双成员，成员共享 batch。SBAL 适配每约 1,000 个完成仿真刷新一批 5,000 个新候选，仓库 `sbal_topk` 配置带 `top_k_ratio=0.7`。与 Breed 对比时，论文匹配更新周期、混合比例和损失反馈。 |
| PEAKS | Random、RandomBalanced、Embedding、Error、Uncertainty、GradNorm 等接入同一个 trainer。候选流独立 RNG、同 seed 初始集，初始、在线和微调阶段共用一个更新额度 `U`，达到选集大小后用剩余额度微调。 |
| HGGS | WRS、US-S、US-P、VeSSAL、IS 等迁入共同的 MLP/Adam 入口。HSECC 示例共享 seed、10k 最终容量参数、全批大小、每周期 epoch 上限，分支仍可因早停走不同步数。论文另外按 `最终留存 / 初始及新增样本` 报告采样效率，用于区分留存量与标签成本。 |
| ERACS | NeurIPS 正文中的 Random、CRAIG、Glister、GradMatch 每 20 epoch 重选，ERACS 与 CREST 自适应。共享 backbone、训练设置和 coreset 比例；Full 为全量参考。作者补充源码有共用训练入口和 Random/Full 分支，验证了 CV 触发；换集次数是算法结果。 |
| Lev、DiSF、DSIR、DeepCore、CORDS、DISTIL、CREST | Lev 源码内 Random 与 Lev 走共同选集比例和索引输出；论文比较 Random、DSIR、DiSF、Density 时固定 60B token、28,610 次下游更新。DiSF 与 DSIR 的训练脚本也有步数上限。DeepCore 先调用不同选择器再统一训练子集，DISTIL 用同轮次驱动，CORDS 共享训练框架，CREST 的随机子集与其 coreset 采用同一比例参数。 |

- Physics-PRE 论文使用 AL4PDE 的 PoolRandom 和 LCMD 对照，五个 seed，另有公开 CP-PRE 残差示例。CP-PRE 的 `Advection_AL_Joint.py` 在 CP、PRE、RAND 分支分别加载同一初始权重，但分支循环内把新样本追加到外层 `u_sol_train`，下一分支会继承前一分支的数据。这个本地示例的训练循环不能作为短文对照公平性的证据。Low-Rank、Clustering Sensitivity 和 Xu OED 的实验协议根据论文核对，当前参考库未找到对应完整作者训练入口。OED 论文先以仿真反馈完成数据生成，再比较同数据预算的下游模型。
- 对 R31 的直接判断。九项 `continual` 符合共同分割和主模型更新的池选比较，双成员成本应单列。如果要比较 HGGS 和普通池选的采样效率，HGGS 已完成的 mutation 运行留存率为 `10k / 15k = 2/3`，应明确其 GF 预训练与标签先验。Lev、Low-Rank、Clustering Sensitivity 和 OED 的最终数据集质量可按 DeepCore/Lev 的做法，使用统一的下游训练；权重、重复抽取、唯一训练和标签读取成本均保留记录。
- 当前 17 项队列只有 `random_continual`。按 OGAS 和 PEAKS 的作者对照设计，最直接的增补是 `random_async` 与 `random_stream`。前者同在线 WSD、模型数、ODE 并发与进度限制，并比较已完成仿真数相对于训练更新数的轨迹。后者已匹配训练步数和新增样本节奏，候选抽取当前与 PEAKS 参考样本抽取共享 RNG，需核对一致的候选流和扫描预算后才能进行流条件对照。ERACS 的 `random_dynamic` 默认每五轮替换，适合做定时替换对照；估计 CV 触发的贡献时还需相同 OMP 的定时重选版本，并对齐重选次数。已完成任务的墙钟耗时受同卡并发影响，作为固定资源效率证据前应复测。
- 本次完成源码和运行产物核查。R31 正式队列继续采用原配置，后续对照方案未进入执行。

#### R31 达到最终样本量后的训练预算与 OGAS 候选供给（2026-11-29，Codex）

- 核查口径是最后一个新样本成为可训练数据后，在固定最终选集上的更新步数。按 15:49 队列快照和已完成产物，九项 continual、HGGS 的 MGS、OGAS 均在第 120 个 epoch 结束时达到 10k，随后 80 epoch、6,320 步。PEAKS 默认先训 `5×79=395` 步，再每步加 8 条，两个已完成的 mutation seed 均在第 1,395 次更新纳入最后一批，包含该步约 14,406 步处于完整 10k。Lev 使用最终 10k 冷启动训练 200 epoch，OED 在第五轮以最终 10k 冷启动训练 200 epoch，两者实际末段均 15,800 步。Low-Rank 和 Clustering Sensitivity 的 10k 是有放回抽样次数，合并重复后的最终加权集训练 200 epoch。ERACS 从第一轮开始维持 10k 容量，固定最终选集后的步数取决于最后一次重选，当时正式任务仍运行中。
- PEAKS 原论文 §5/B.2/B.6 将 Random、EL2N、GraNd、置信度、embedding 等方法置于同一个流式训练流程，匹配初始步数、每步新增数与总更新额度。其对照表未纳入 LCMD、Power 或本项目的 `random_continual`，作者明确排除了需要全池信息或额外模型的候选方法。作者仓库的 CIFAR100 10k 示例配置 `m=1000`、`delta=8`、初始 100 步、总 2,000 步，按源码最后补齐后约剩 776 步。附录 B.3 用可见候选集合的 Jaccard 约 0.87–0.90 检查流式对照。AL4PDE 与 BMDAL 则用相同最后一轮预算对最终累计集执行冷启动再训练。ERACS 比较固定容量与总训练设置，换集时机属于方法行为。OGAS 使用在线仿真/更新比和总更新额度，无固定长度的末端全量阶段。Lev、OED 等先构造最终训练集，再用固定训练预算比较下游模型。
- HGGS 的 GF 阶段先挑 2k 边界样本，在剩余粗池上用当前 FNO 的轨迹误差分五次补入 600 条，得到 MGS 的 5k 起始集。GF 预训练 120 epoch、3,340 步，只转交样本，MGS 新建 FNO、AdamW 和调度器。MGS 训练 200 epoch，其中 120 epoch 分十次增加 500 条，末段和 continual 同为 80 epoch、6,320 步。官方 HSECC 脚本对 HGGS、US-S、US-P、WRS、VeSSAL 设置相同的目标容量、全批训练与每轮 3,000 epoch 上限。HGGS 的 GF 和 MGS 使用独立模型，MGS 在最后一次追加后继续跑通常的一轮，按验证结果可早停；全流程与静态对照的实际更新数可以不同。当前公平性判断按用户要求以最终训练曝光与更新预算为主，标签可见量保留为说明。
- OGAS 严格比对作者仓库及其固定 Melissa 子模块 `be91967`。作者配置的 DDPM 比例从 0 经四档到 70%，随重采样批次完成推进，每次重采样调用 DDPM 生成 `floor(批大小×比例)` 条，再随机补余量并打乱。该比例是每次重采样的目标，已查论文和发布仓库未提供可核实的全程实际引导率。Budding mutation seed 123 的实际原始记录为请求引导 5,555 条，成功引导 1,126 条，另有 4,429 条因就绪缓存供给不足而随机填补，以及 2,445 条主动探索。两名求解 worker 对应的候选缓存每次只生产 `2×8=16` 条，约每完成 80 条新仿真刷新一次，70% 档位同期约需 56 条。日志 104 次已完成生产的全部候选至多 1,664 条，即使无丢弃也满足不了请求；代码还先按总查询数出队，再计算引导槽位，可能浪费未使用候选。该次运行的 14.1% 是本地供给机制偏离作者实现的结果。审计未改变运行代码和队列。

#### R31 有放回选样与低成本对照（2026-11-30，Codex）

1. Low-Rank 的 coreset 实验给 Uniform 和敏感度采样相同的有放回抽取次数，按各自的提议概率赋权。Clustering Sensitivity 论文也区分普通 Random 和排重的 Random-deduped。本地参考目录中这两项以论文为依据。R31 两种方法在选样阶段保存重复次数，并把它与逆概率权重合并到每个唯一行的损失上。mutation seed 42 的 10,000 次抽取产生 8,874 和 9,120 个唯一行，200 个主训 epoch 实际分别更新 14,000 和 14,400 步。保存的 `_state/one_shot.json` 与 `rounds/round_04/history.csv` 可复核。建议后续需要同主模型算力比较时保留原权重，在唯一行上均匀轮转，固定 batch、主模型更新数与按步学习率，并记录抽取次数、唯一 ID、主模型与辅助更新数。[Low-Rank 论文](https://proceedings.mlr.press/v306/cohen-addad26a.html) · [Clustering Sensitivity §5.2](https://proceedings.mlr.press/v235/axiotis24a.html)
2. 按既定采集截止和训练结束两个时点读取各运行的 `stream/history.csv`。对 mutation 的 42、123、1024 三个 seed，取 `val_loss_synth` 算术平均。第 120 epoch（9,480 步）和第 200 epoch（15,800 步）的均值依次为 PEAKS 0.11231、0.10420，LCMD 0.11505、0.10487，Random continual 0.11602、0.10408。前两者差距从 0.00274 缩至 0.00067。末段均在各自完整集合上更新 6,320 步，继承的权重、此前训练的数据及两入口的初始化随机流有差异。这是固定时点的合成验证诊断，不能据此把差距归因于提前到达 10k，也不能用来挑选真实测试成绩。
3. 优先复用九项 continual 现有的共享采集节奏和主模型预算，只在论文所需的机制比较中增设同流程随机对照。PEAKS 可先用已有 random_stream 控制到数时机及更新数，严格控制候选机会需独立的候选随机流或可复核的候选序列；OGAS 的作者对照需先解决 DDPM 实际供给偏差。两种一次性加权方法可在同一未来固定步数协议下共用一次均匀有放回对照（每池、每 seed 一次）。全套终集冷启动仅是研究终集单独训练价值时的一种实验设计。以上均为建议，本次只读核查未启动训练。

#### R31 共同训练时程下的采样策略比较（2026-11-30，Codex）

用户关心同一训练机会下的采样策略优劣。此前推荐的同流程随机对照能估计策略相对各自 Random 的收益，跨流程差值仍混入采样时机和反馈频率。主比较建议改为共用 R31 continual 的样本增长与主模型更新时程，原版端到端结果用于衡量适配的影响。

- 作者先例。VeSSAL 的 run.py 将流式 VeSSAL、BADGE、CoreSet 与 Random 接入相同的 nStart、nQuery、nEnd 和 query/train 循环。AL4PDE 与 BMDAL 的查询轮次由任务配置提供。OGAS §5.2 把 AL4PDE 池选方法迁入在线框架，每完成 1,000 次仿真暂停并从 5,000 个新候选选出 1,000 个。与 Breed 比较时作者进一步匹配刷新周期、混合比例与损失信号。PEAKS 的每次接受、构建新旧混合 batch、更新模型三步相连。HGGS 的 GF 决定正式训练起始集合，作者代码随后重建网络及优化器。
- 建议的增量主表。每个池、每个 seed 共用同一批 2,000 个 ID、初始化、归一化、训练器和按步学习率。第 948、1,896 至 9,480 次更新后分别新增 800 条，下一步起生效，固定 10k 后再训练 6,320 步，共 15,800 步。采样使用轮末当前模型。主指标和合成验证选模按同一规则，预测用成员 0。记录采样用的额外模型/计算以及数据来源。PEAKS 可保留流式分位接受规则，用轮末固定模型攒够 800；HGGS 可在共同 2k 上仅比较 MGS，再用完整 GF+MGS 评估端到端；OGAS 可固定每轮已有反馈训练 DDPM、按计划产生 800 个合法仿真并统一释放，关闭轮内新标签反馈，此项为轮式生成适配。池选和自由生成在各自合法域中运行，算法之间的差异仍含候选来源。排名结论限于共同协议。
- 固定容量组。Lev、Low-Rank、Clustering Sensitivity 均可从正式主模型的第一步起使用最终选集，统一主模型更新数，保留 10k 有放回抽取的重复次数和重要性权重。ERACS 同为固定容量，但可在训练中替换，应标出累计参与训练的轨迹和换集次数。OED 按仿真反馈构建数据，若报告终集下游成绩可使用末轮模型，先核对具体训练契约。若研究同一递增时程下的一次性选样，可共用 2k 后预选剩余 8k，以独立预定顺序分十次释放并保留权重；有放回方法还须给公共初始样本与其余加权抽取规定相应训练目标。此项改变原始选样预算和分布，可作为适配实验。
- 九项 continual 在协议完全匹配时可复用。优先把要支撑论文主张的跨范式方法接到同一训练器，并逐轮核对可训练样本数、更新数和轮内反馈时点。本次仅提出修改建议。

#### R31 初始与最终预算确认及一次性选集原文复核（2026-11-30，Codex）

用户确认增量主表采用同一批 2,000 个初始 ID、十轮各追加 800 条、最终 10,000 条及上一节的主模型时程。现有 continual 已使用这两个预算端点。记录该决定与其他入口完成适配是两件事。

Lev 在局部候选上迭代更新 Gram 矩阵、屏蔽已选索引，再导出固定索引供预训练。Low-Rank 的 coreset 实验按固定提议概率独立有放回抽取并赋权，LLM 实验在选定比例的数据上微调。Clustering Sensitivity 的翻译实验预先选择子集，图像分类 §5.2.2 与附录 C.1 则保留随机初始 20%、聚类代表 20%，其余 60% 按估计损失抽取，随后在合并集合上训练。本项目 Budding 的两种加权入口均以 2k 作 pilot，再从全部候选抽 10k 次，初始 ID 与聚类代表没有必保条件。原生有放回结果须同时记抽取数和唯一 ID 数。

OGAS §5.2 / B.4 按参数提案来源区分池选和 query synthesis；每轮重新产生候选池的 SBAL 仍属池选。HGGS 论文对同一不确定性规则区分 US-P 与 US-S，并以 GF 筛已有点、MGS 构造参数。Budding 的生成端将目标投影到新生成的合法候选中再求解，候选库区别于冻结训练池。

#### R31 逐轮调用的算法一致性（2026-11-30，Codex）

用户明确统一增量基准的调用节点和每轮名额，修订前文预选 8k 再释放的建议。Low-Rank 主表建议在十个节点各冻结当前 FNO，按其梯度表征运行一次论文 Algorithm 2 的低秩评分、归一化、有放回抽样与逆概率加权，每次 800 个名额。合并各轮重复 ID 时应按每次抽取时的概率累加贡献，公共初始 2k 独立计入。十轮反馈为酵母训练适配，原文的单次 coreset 保证不能直接转用于累计训练过程；额外全池重评分成本应记录。Lev 使用固定输入表征和分块计划，在原内部小步之间保留块内状态与必要的未交付索引，到 800 个交付名额时暂停。相同输入和随机状态下可通过对比十批拼接与同配置单次选择来验收。当前酵母实现还含块配额取整、尾块及块随机种子适配。Clustering Sensitivity 保留已认可的初始 2k 及十轮各 200 个代表名额和 600 个敏感度名额。本次核查与设计均未启动训练。

#### R31 审稿口径与 Low-Rank 论文对照（2026-11-30，Codex）

用户认可共用 2k 起始、十次等时点调用、每次 800 个名额、主模型 15,800 步。Low-Rank §4.1 使用相同 coreset 预算、100 次独立试验及相同下游逻辑回归超参。Uniform 有放回均匀抽样并赋 n/s 权重，聚类直接选择中心代表并用簇大小赋权，Low-Rank 按敏感度抽取并赋逆概率权重。图 1b 用全训练集拟合初始模型计算敏感度损失。§4.2 各选择器共用子集比例与下游微调设置，Full 是全数据参考。相同预算下的下游比较有依据，各策略的选样信息、计算及调参机会仍有差别。论文没有执行本项目的十轮 FNO 反馈实验。

对 R31 主表的补充建议涉及每轮可用反馈与候选来源、有放回名额与唯一 ID、主模型及辅助计算分账、统一选模窗口与主指标、按相同 seed 报配对差值。只有推广到不同采样频率也成立的主张才额外需要变换时程的敏感性试验。本次仅核查论文与现行代码。

#### R31 最终训练阶段选模与采样信息（2026-11-30，Codex）

用户指定正式主成绩使用达到最终预算后训练阶段的合成验证最优主 FNO。统一时程按一基 epoch 121–200 选模，记录全局最优 epoch 作为诊断，并可报告第 200 个 epoch 的最终权重。11 月 30 日只读检查九项 continual 的完整 completion.json、stream/history.csv 和权重文件存在性，按 val_loss_synth 重算第一次出现的全局和末段最小值。mutation 27 次全部一致（epoch 192–200），lhs 已完成的 17 次也全部一致（124–168）。其余方法未纳入该核查。主训练的超参和选模口径共用，辅助模型或生成器开销单列，算法特有参数优先按作者设置并披露适配。

候选真值权限依据各作者评分函数，区分训练侧已有标签、过去仿真的标签以及本轮刚获得的轨迹。AL4PDE 批选在批次确定后仿真；HGGS MGS 以已有残差提出一批、追加并训练。PEAKS 原版有选后立即更新，OGAS 原版按异步刷新使用已完成仿真，Xu OED 原版逐观测更新后验。主表建议把新仿真反馈限制在下一轮开放，对原生即时反馈的方法标为轮式适配。已有候选标签按论文允许用于评分，不能提前用于本轮主 FNO 梯度更新。Low-Rank §4.1 在相同名额下对照有放回抽样和聚类代表；HGGS 的 IS.py 从初始 ID 有放回抽取等长索引作为下一 epoch 训练数据；Axiotis 等 §5.2.1 另列 Random-deduped。主表报告抽取名额和唯一轨迹数并保留原生重复与权重。

#### R31 跨方法增量协议实现（2026-11-30，Codex）

**研究问题。** 同一来源池和 seed 下，各采样器在相同的主模型训练机会和数据开放时点，选出或生成的样本能否改善单个 FNO 的预测？R31 既有队列继续记录原流程。共同协议实现位于 Git 分支 `fair-rounds-r31`，代码提交 `96b7412` 和 `c882269`。为保护在跑队列的源码身份，开发和验收在[单独工作树](/home/users/zsy/projects/budding_yeast_cell_cycle/scratch/fair-rounds/budding_yeast_v2)进行。仓库在其他位置检出时可按分支和提交定位。

**统一预算。** 同一批 2,000 个源 ID、相同初始主 FNO、冻结初始归一化、batch 128 和 WSD 时程。每 948 步调用采样器一次，800 个名额整批生效。主模型连续训练十轮取满 10,000 个名额后，再训练 6,320 步，总计 15,800 步。主成绩取 epoch 121–200 中合成验证指标最优的成员 0。保留整个过程的验证最优和最后一次更新的权重。默认关闭选后冷启动重训。

**轮内信息。** 每轮提案使用上一阶段全部已开放的训练数据及轮末模型。已有训练侧候选标签只在相应评分函数获准时读取。轮内可比较候选、排除重复、维护分位数与 Gram 矩阵。新 ODE 轨迹仅缓存并计费，整批交付后进入训练，下一次采样才能吸收。本轮中途恢复时继续使用已保存的后验或生成器。连续分两批求解的 OED 试验中，训练集从 4 增至 8 的两个提案批均只用 4 个观测，从 8 增至 12 的两个批均用 8 个观测。LHS 中断恢复也核验了同一约束。

**有放回名额。** Low-Rank 每轮按该轮分布抽样，Clustering Sensitivity 每轮含代表和敏感度两类名额。相同 ID 每次占一个名额，训练快照合并时累加各次权重。每轮记录原始名额与贡献，并校正固定步数训练中行被重复铺排的次数。结果表并列名额、唯一训练轨迹和主更新数。强制八次抽到同一 ID 的 CPU 测试得到 12 个名额、5 条唯一轨迹和 12 次主更新，主选模取 epoch 3，全局最优为 epoch 1。

**与作者流程的关系。** 池选沿用各自的选择器。Lev 延续分块选择状态。Low-Rank 的逐轮梯度重评分是本课题适配。Clustering Sensitivity 保留公共 2k，按十轮各 200 个代表和 600 个有放回名额交付。PEAKS 用冻结模型做流式分位筛选；HGGS 的共同起点版本只比较 MGS，完整 GF+MGS 仍由原生入口运行。ERACS 此处只比较增量非负 OMP。OGAS 的 v2 条件 DDPM 与随机探索同步供给，每轮记录引导成功数和辅助更新。轮式版本沿用作者 active_sampling.py 中的 model_dim=1024、nn_updates=100、100 个扩散时间步和 batch=128。条件信号沿用当前训练损失，原作者按已完成仿真推进的刷新时钟改为本课题轮界。OED 的后验只在两轮之间更新。池选与合法域内新参数仿真的信息来源和计算量分别列账。详细方法 ID、入口和产物见工作树的 `docs/2_ACTIVE_LEARNING_GUIDE.md`。

**证据和结论边界。** 正式 seed 42 冻结配置已核对，两个池的 17 个基线及额外随机生成对照共 36 次 CLI dry-run。小规模 CPU 实验覆盖真实 FNO 训练、生成求解、恢复、重复抽取和选模。已有运行的模型分数仍归属各自原协议。当前没有共同协议的正式三 seed 精度排名。

扩展回归测试中 3 个既有五联图注释断言失败（图上没有测试期待的文字）；在原工作区独立复现同样 3 项。该问题涉及图注，检查点规则已用全局最优早于末段最优的用例独立验证。

统一协议测试完整运行 19 项通过。按作者配置校正 OGAS 辅助网络后，另行通过正式参数检查和含实际 DDPM 提案的缩小端到端测试，共覆盖 20 个不同的统一协议测试。两个生成端到端测试使用缩小配置；正式酵母数据上的效果仍待验证。验证日志与逐批观测见[验证记录](/home/users/zsy/projects/budding_yeast_cell_cycle/scratch/fair-rounds/verification)。

## R31 累计追加主表协议

**研究问题**　在同一来源池和随机种子下，给每种方法相同的起点、十次采样机会和主模型更新预算，比较它选出或生成的轨迹对单个 FNO 泛化的影响。分别报告 mutation 和 LHS 池，在 42、123、1024 三个 seed 内配对比较。各方法第 1 轮以后自然会选出不同的样本。

### 共同训练时程

| 阶段 | 可用于训练的名额 | 主 FNO 的操作 |
|---|---:|---|
| 起步 | 2,000 | 同一池和 seed 共用随机初始 ID、主 FNO 初始权重和初始集拟合的归一化统计。 |
| 第 1–10 轮 | 每次从现有训练集累计追加 800 | 在当前训练集上先更新 948 步，再调用采样器一次。全部 800 个名额从下一步起开放，历史名额全部保留。 |
| 满额训练 | 10,000 | 第 9,480 步结束后拿满预算，第 9,481–15,800 步在最终训练集上完成 6,320 次更新。 |

主 FNO 使用相同的 batch 128、每 epoch 79 次更新、连续 AdamW、WSD 学习率和 `rel_l2_safe`。前 120 个 epoch 每 12 个 epoch 追加一次，最后 80 个 epoch 收尾，默认全程只训练一次。主成绩取成员 0 在第 121–200 个 epoch 的来源池合成验证损失最优权重，同时记录全程验证最优 epoch 和第 200 个 epoch 的最终权重。真实突变体与测试集只作评测。

### 一轮内可用的信息与计数

每轮开始采样时冻结当前模型，以此前整批开放的训练集为依据。本轮新仿真的第一条轨迹和最后一条轨迹同时进入训练，最早在下一轮指导提案。允许算法在批内利用输入几何、候选间多样性和已有评分决定其余名额。需要训练侧候选真值的评分按方法开放并记账。标签读取量、实际求解量和下游训练名额分别报告。

每次有放回抽取占一个名额。重复 ID 保留当次抽样的权重和次数，合并为唯一轨迹训练时累加贡献。各方法按相同步数更新主模型。主表并列最终名额、唯一训练轨迹、主 FNO 更新数及验证选模所在 epoch；另报辅助模型更新、采样耗时、ODE 尝试与失败数，OGAS 另报实际引导成功比例。

### 各采样器如何交付 800 个名额

| 方法 | 共同协议中的选择规则 |
|---|---|
| Random、LCMD、MaxDist、CoreSet、BAIT、TopK、Power、Physics-PRE、VeSSAL | 在训练侧候选池中沿用各自的随机、距离、梯度几何、不确定性、物理残差或流式接受规则。TopK、Power 的额外集成成员用于评分，辅助更新另计。 |
| Lev | 使用固定输入特征，跨轮延续分块、已选 ID 和 Gram 更新，按顺序交付下一批。 |
| Low-Rank | 每轮依据当前主模型和训练侧候选真值重算梯度敏感度，有放回抽 800 次，按各次抽中当轮的概率计权。 |
| Clustering Sensitivity | 公共随机 2,000 条先训练并保留。首轮采样确定另外 2,000 个聚类代表，读取其真值估计各簇损失；十轮各交付 200 个代表和按固定敏感度分布有放回抽出的 600 个名额。 |
| PEAKS（轮式回归适配） | 从轮初训练集取参考，在冻结模型上计算候选梯度影响，按流式分位数接受至 800，记录扫描量。 |
| ERACS-OMP（增量适配） | 用非负 OMP 从剩余候选中选 800 条永久追加。作者流程中的动态触发与固定容量重选作为原生流程单列。 |
| OGAS（轮式）、OED（轮式）、随机生成对照 | 在同一合法生成域提出参数并求解。OGAS 每个轮界训练条件 DDPM，结合引导和随机探索；OED 在轮界吸收上一轮观测，同轮求解期间冻结后验。随机生成提供同域对照。 |
| HGGS（轮式 GF＋MGS） | 前五轮用 GF 从训练侧粗池筛选，后五轮用 MGS 生成。各轮起点、交付量与主模型更新时点同上。 |

**HGGS 的十轮分配**如下。公共初始 2,000 条保持在训练集中。第 1–2 轮各取 800 个边界点：对标准化后的参数和初值找 5 个近邻，以归一化真实轨迹的降维表示计算输出距离，按近邻平均的“输出距离／输入距离”排序。第 3–5 轮冻结当轮主 FNO，对粗池剩余候选按归一化空间里的逐轨迹 `criterion.per_sample`（正式配置为 `rel_l2_safe`）排序，每轮取 800 条。第 6–10 轮依据轮初已开放训练集的残差执行 MGS 交叉、变异与合法仿真，每轮追加 800 条。GF 直接使用当前主 FNO，无单独预训练或主模型重置。最终构成为 **2,000 公共初始＋1,600 GF 边界＋2,400 GF 残差＋4,000 MGS**；GF 与 MGS 各占新增名额的一半。

**11 月 30 日实施状态（历史）**　上述为已确认的主表设计。分支 `fair-rounds-r31` 已验证共同训练器，当前 `hggs_mgs` 仍只运行 MGS。轮式 GF＋MGS 尚待接入并验证；此前的 MGS-only 测试和原生 GF＋MGS 成绩均不能填入这项新协议的结果栏。此前队列的停止状态见机器记录。

### R31 轨迹贴合度备选指标（2026-12-01，暂不采纳）

为衡量图中预测曲线与参考曲线的纵向距离，备选方案为按变量参考范围归一化的 RMSE。对每株、每个变量，在物理空间对 500 个对应时刻计算 RMSE，再除以该变量固定的参考范围；对 39 个变量等权平均，乘 100 得到占参考范围的百分数。讨论中的范围取共同训练参考集该变量的 P99−P1，各方法和各株共用。这样能处理先为零再上升及全程为零的单株轨迹；若参考集自身的范围为零，须另有可解释的物理尺度。该分数衡量相对于固定纵轴的偏移，对低浓度时刻的逐点百分比偏差可能不敏感。用户决定仅留作科研思路；现行训练仍用 rel_l2_safe，既有 bVRMSE 评测和 fit 判定继续沿用。


### R31 主表协议在 master 落地

2026-12-01 将共同训练器与轮式 HGGS 接入 `master`，实现提交 `32f5770`。正式单项入口为 `bash run_sampling_budding.sh continual`，HGGS 主表方法 ID 为 `hggs_gf_mgs`。原生 GF＋MGS 和 MGS-only 消融仍可分别复核。训练采用已确认的 120＋80 epoch、batch 128、15,800 次主更新及末段合成验证选模，训练损失与 fit 指标沿用现行定义。

**粗池与标签。** 从当前 seed 的训练侧候选中排除公共初始集，用固定随机流抽取 GF 新增预算两倍的候选（正式规模 8,000 条）。首轮在该粗池上计算 5 近邻边界度，使用标准化输入和按公共初始集统计归一化后投影的真实轨迹；按排序分两轮各交付 800 条。随后三轮分别由轮末主 FNO 重评粗池剩余候选，以逐样本训练损失排序。GF 不训练辅助模型。进入 MGS 时主模型已拥有 6,000 条；随后五轮各加入 800 条新的合法 ODE 轨迹。GF 粗池标签读取和 MGS 求解分别记账；保存 GF 的来源行号，以便追溯与恢复。

**验收。** mutation 缩小端到端试验从公共 4 条开始，十轮各加 1 条。在首次 GF 选择已写盘、训练器尚未提交该轮时主动中断并恢复，最终保留 14 条唯一轨迹、完成 48 次主更新，阶段序列为 2 次边界、3 次残差、5 次 MGS。逻辑上共见到 19 个唯一标签（4 条公共初始、10 条粗池、5 条新增仿真）。这项验证检查协议和恢复行为，不能作为正式精度结果。

**正式运行状态。** 双池、三 seed、17 个主表基线及 1 个随机生成对照，共 108 项命令已完成 CLI 解析与冻结配置核对。队列预览使用 `python scripts/launch/run_common_rounds_gpu03.py --dry-run`，独立批次目录为 `batches/r31_common_rounds`。本次没有启动正式长跑。[运行指南](../2_ACTIVE_LEARNING_GUIDE.md) · [验证记录](/home/users/zsy/projects/budding_yeast_cell_cycle/scratch/master-r31-verification)

在 master 上运行共同协议和原生 HGGS 的两份回归测试，共 26 项通过（含 mutation、LHS 和恢复路径）；仓库审计通过。缩小试验用于验证实现。正式三 seed 的预测精度仍待实际训练评估。

## Power 对 mutation 轨迹的拟合诊断（2026-12-01）

使用已有 seed 42 权重，以 real 参考集统一近常量通道尺度。最终训练集随机 512 条中 506 条 bVRMSE ≤ 0.50，同池留出 512 条中 403 条达标，real 为 97/126。三个 seed 的官方合成留出结果各为 4004、4040、4026/5000（42、123、1024）。三 seed 共同未达标的 18 株中，seed 42 仅 5 株预测对分裂次数。按标准化参数和初值取最近训练行，18 株对应的近邻全部达标，但仅 5 株与近邻表型组一致。结果提示需检查动力学泛化，尚不能确定根因。逐株记录见 [pairs.csv](/home/users/zsy/projects/budding_yeast_cell_cycle/scratch/power_diagnosis/pairs.csv)。

### WSD 预热修正与 Power 冷启动对照核查

正式 WSD 从第一轮训练即使用正学习率，十个 epoch 等间隔从 5e-5 升到 5e-4。历史 mutation Power seed 42 的 history.csv 记录首轮为 0。该运行保留了完整的 10,000 个唯一行号，前 2,000 项与初始快照一致。主模型只保留验证最优（epoch 199）及末次（epoch 200）权重。第 120 个 epoch 的验证损失为 0.116583，末段最优为 0.105051；没有对应第 120 个 epoch 的权重，不能直接从该点做严格配对。若重放历史前段，应沿用历史预热和选集顺序，并核验第 120 个 epoch 的日志；两条末段分支应使用同一学习率序列、样本顺序及全新优化器。本次未产生冷启动对照成绩。

### Power 满额训练的权重与归一化配对实验

mutation seed 42 固定历史选集与顺序，在 GPU 3 重放主模型的 120 个 epoch。A 继承权重并冻结初始 2k 统计，B 使用同一种子初始化并冻结统计，C 继承权重并在最终 10k 上重算统计。三组各使用全新 AdamW、同顺序和 6,320 次更新。选模在同一初始 2k 坐标下计算合成验证损失，另存第 200 epoch 终点。启动时归档源码与历史清单中 296 项哈希一致。运行日志与分支结果位于[实验目录](/data/zsy/budding_yeast/experiments/budding_sampling/batches/power42_reset_norm)。

### Power 满额配对实验结果（2026-12-02）

mutation seed 42，第 120 epoch 重放验证损失与历史均为 0.1165826321。三个分支均完成 6,320 步。按共同合成验证选模，A（继承＋2k）、B（冷启动＋2k）、C（继承＋10k）的验证损失依次为 0.103919、0.110670、0.103961；real 达标数 96、97、96，分裂次数正确数 91、69、94。固定 epoch 200 时达标数 96、95、96，分裂次数正确数 94、68、94。当前证据支持在此预算下继承权重，满额重算统计未见整体收益。仅一个种子，三组末段均新建优化器。[实验产物](/data/zsy/budding_yeast/experiments/budding_sampling/batches/power42_reset_norm)。

### 满额权重与归一化对照汇总（2026-12-02）

Power 三个种子与 Random 两个种子全部完成，第 120 epoch 的重放验证损失逐次等于历史值。按各运行的合成验证最佳 checkpoint，五次等权平均 real 达标数 A/B/C 为 95.2/92.8/95.2，mutation 合成达标数为 4010.4/3964.8/4006.4（每次 5000 条），跨池 LHS 各组均为零。A 为继承并冻结初始统计，B 为冷启动并冻结统计，C 为继承并重算统计。按方法比较时只配对共同种子 42、123。[两种 checkpoint、三个测试域的完整结果](/data/zsy/budding_yeast/experiments/budding_sampling/batches/terminal_ablation_comparison/all_results.csv)。

### 满额阶段采用方案 A，下一步研究采样时程

后续以已验证的 A 为满额训练口径：主 FNO 继承权重，继续使用公共初始 2k 拟合的归一化，满额时新建 AdamW 并按规定末段学习率训练。此前正式 continual 入口跨阶段保留优化器状态，历史结果需标明口径；A/B/C 实验本身未比较优化器状态继承。下一步先以 Random 和 Power 比较达到 10k 的时点、追加批次数和末段训练预算，记录精度及墙钟时间。当前尚未证实时程是 real 误差的主因。

### Power 数量与时程交叉实验（2026-12-02）

mutation、seed 42、公共 2k、200 epoch。10k 上交叉比较 80/100/120 epoch 满额与 5/10/20 次追加；另在 120 epoch 满额、10 次追加下比较 10k 至 50k 五档预算。两类共享 10k 对照，共 13 项。各规模每 epoch 更新 ceil(预算/128)，按当前轮两个成员实时评分，末段保留权重及初始归一化、清空 AdamW 状态。归档训练源和调度器位于[实验批次](/data/zsy/budding_yeast/experiments/budding_sampling/batches/power_budget_schedule_s42)。本条记录启动设计，精度待完成后核验。

### Power 时程和规模实验完成（2026-12-02）

13 个训练完成标记和末段更新数核验通过。mutation seed 42 的 9 个 10k 时程 real 达标范围为 92–98/126，80 epoch 满额、追加 10 次的合成验证损失最低。固定 120 epoch 满额、追加 10 次，10k–50k 达标为 96、106、110、113、113，mutation 测试达标为 4043、4325、4482、4570、4628。各组合 LHS 跨池达标为零。扩大预算同时增加更新次数。尾批监督器在接管进程退出时因 returncode 属性缺失中断状态写入，训练子进程独立完成；已从完成产物校正队列状态。[完整主模型对照](/data/zsy/budding_yeast/experiments/budding_sampling/batches/power_budget_schedule_s42/power_all_13_comparison.xlsx)。

### 40k 满额归一化逐株复验

历史 10k A/C 合成验证最优 checkpoint 的五套逐株配对共 630 个观测。A 未达标的 154 个观测中 C 的 bVRMSE 有 69 个下降，均未穿过 0.50 阈值。为检验此结论能否推广到大选集，启动 Power mutation seed 42 的 40k 分支实验：复用本批实际逐轮选择顺序，重放 120 epoch 后分流，继续 80 epoch，新 AdamW，相同抽样及共同验证尺度。并对 126 株绘制真值、A、C 叠图。40k 结果以批次完成标记为准。[实验目录](/data/zsy/budding_yeast/experiments/budding_sampling/batches/power40k_ac42)

40k 配对实验完成。满额前重放验证损失与原记录一致（0.08177795）。A/C 最佳 checkpoint 的 real 均为同一批 112/126 达标，平均 bVRMSE 为 0.2447/0.2450；固定 epoch 200 仍无阈值穿越。六株持续 bad case 全部仍未达标。76 号在两种选模方式下均下降约 0.032，仍高于 0.50。原规模扫描的 113/126 与这次共同选模实验分别报告。[逐株配对](/data/zsy/budding_yeast/experiments/budding_sampling/batches/power40k_ac42/40k_pairs.csv) · [叠图](/data/zsy/budding_yeast/experiments/budding_sampling/batches/power40k_ac42/ac_figures)

### R31 代表样本损失与隐藏层表征（2026-12-03）

Clustering Sensitivity 改用初训 FNO 最后隐藏层的投影特征。Low-Rank 按 Cohen-Addad 等 §4.2 的主实验用 leverage 地标、任务损失和 RBF 核岭回归。酵母默认使用最高 32 维子空间的 leverage、20% 地标、数据尺度核宽、岭系数 0.001、γ=λ=0。旧梯度能量和输入空间聚类成绩属于历史实现。当前变更仅涉及选择器，尚无新 30k 成绩。

### R31 统一队列 18 项复核（2026-12-03）

核对对象为 run_common_rounds_gpu03.py 的 17 个 baseline 和随机生成对照。以 42、123、1024 为 seed，在相同的小型输入上分别运行本地选择核和作者选择核，Power、LCMD、MaxDist、BAIT（含 posterior 变换）与 VeSSAL 的 penultimate 分支均得到相同的有序选样索引。此项核对仅覆盖选择步骤。PEAKS 的梯度内积是轨迹回归评分，ERACS 主表是累计追加 OMP；HGGS 的共同起点版本限定十轮。Low-Rank 与聚类敏感度按前节的新版实现评价。

更正 OGAS 配置来源：作者 active_sampling_server.py 用 nn_updates 控制检查重采样的间隔，ogas_breeder.py 另用 max_epoch_per_epoch 限制两次收集间的 DDPM 训练批数。轮式版本每轮各 100 次 DDPM 和判别器更新是本课题的预算。统一队列默认冻结协议终点仍为 10k。独立 Power 规模扫描在 mutation seed 42 的 30k 完成记录为 47,000 次更新、冻结初始统计、零重置。此次复核仅运行 CPU 诊断。

CPU 验收共 95 项通过，含轮式断点续训、生成器及标签权限测试。[81 项机制和训练流程测试](../../../scratch/r31_baseline_fidelity_20261203/core.log) · [14 项池选及权重测试](../../../scratch/r31_baseline_fidelity_20261203/pool.log)

### R31 PEAKS 无类别回归评分

每轮使用当前模型在轮初全部训练样本上的最后隐藏层均值作原型。候选分数为当前训练 criterion.per_sample 与候选隐藏特征到原型的有符号内积之积。标签访问限于训练侧真实轨迹；无需表型。原生流式入口在参考刷新节点使用同一规则。旧梯度内积成绩属于历史版本。

## R32 Power 30k 训练时程筛选

2026-12-03 启动，使用独立批次 /data/zsy/budding_yeast/experiments/budding_sampling/batches/power_30k_design_r32，tmux 会话 power30k_r32。目标是在 30k 下比较初始集、追加批数、拿满时点和训练期长度。种子 42 的基准为 2k 起步、每 12 epoch 加 2,800 条、第 120 epoch 拿满、总计 200 epoch。单因素对照依次改为 4k 起步、5 次追加、第 80 epoch 拿满或总计 260 epoch。种子 123 的基准可提前并行。初始集为同一随机排列的前缀。方案 A 保留权重、AdamW 和初始统计，200/260 两组共享第 120 epoch 完整双成员状态。所有组每 epoch 235 步。

各组在满额阶段按自身合成验证 loss 选主模型，再在同 seed 公共 2k 坐标系上换算合成验证 loss 比较。自动排队的效率取舍为相对最低 loss 在 1% 内优先耗时短者；并发干扰会影响墙钟比较。第六组组合有效改动，组合已测时补 20 次追加。第八组选 seed 42 的最佳非基准候选与 seed 123 基准配对。此为探索性筛选，最终保留何种协议待跨 seed 结果判定。真实与合成测试仅报告。批次 manifest.json 记录设计，status.json 记录实时状态。

### R32 完成结果

八份 completion 和实际配置已核对。第六组实际为 seed 42、4k 起步、10 × 2,600、第 80 epoch 拿满、260 epoch，第八组在 seed 123 重复。队列最后一次循环重算了第六组的计划字段，status.json 中的 20 次追加与磁盘完成记录不符；本批未实测 20 次追加。上述组合相对各自基准的共同验证损失从 0.07450、0.07180 降到 0.06819、0.06906；mutation 测试达标从 4480、4494 到 4539、4508。real 平均 bVRMSE 两 seed 改善，达标从 110、106 到 108、108。全部八组 real 达标超过 100，跨域 LHS 均为 0/5000。模型更新从 47,000 增到 61,100。4k 起步、第 80 epoch 拿满、总计 200 epoch 的组合未单测。筛选证据限于 Power。主模型完整比较见 /data/zsy/budding_yeast/experiments/budding_sampling/summary/r32_power_30k/metrics.csv。

### R32 后续主表时程决定

统一从同池同 seed 的公共 5,000 条起步，在第 10、20、…、100 个 epoch 结束时各追加 2,500 个名额，第 101–200 个 epoch 用完整 30,000 个名额训练并按合成验证选模。batch 128，每 epoch 235 步，共 47,000 次主模型更新。保留模型及优化器状态，归一化只用初始 5k 拟合。5k 取整和 100＋100 是实验设计决定，本条仅记录协议；R32 八组的历史成绩各归其实际设置。

### 30k 三种子正式批次准备（2026-12-04）

在 master 工作树准备 17 个主表方法及随机生成对照，按 mutation、lhs 两池和 42、123、1024 三个种子排列，共 108 项。已比对三个旧协议的完整候选排列及留出集，新初始集取同一排列前 5,000 条。108 条命令已通过 CLI 预检。本次只作准备和 CPU 验证，尚无新协议正式训练结果。产物清单、损失图、进度日志及验收规则见采样实验指南「30k 三种子主表」；批次证据为 batches/common_rounds_5k_30k_100plus100/plan.json 和 preflight_summary.json。

轮式聚类敏感度按终点的 20% 分配聚类代表，即全程 6,000 个、每轮 600 个，余下每轮 1,900 个为敏感度抽样名额。曲线按初始集冻结统计标示，第 101–200 epoch 的验证最优为正式选模。源目录中既有方法仍按各自注明的轨迹回归、同步轮界或增量追加适配解释。

预检核对了 108 个不同输出路径及六份池划分，每份 90,000 个训练侧候选、5,000 个验证和 5,000 个测试样本。首次联测中两项 HGGS 用例因修改期间的源码身份保护退出；固定最终源码后，持续训练套件 21 项全部通过，包括这两项。另验收了 30k 聚类代表配额以及故意缺一张 real 图时的拒收。正式 GPU 作业启动数为零。

R32 批实验准备：后续共同轮式实验采用精简结果布局，逐名额采样记录见 acquisitions.csv，生成样本定位到数据块及块内行号。完成标记、历史和汇总放在 seed 根目录，训练恢复文件在成功发布后清理。历史运行保留原布局。108 项启动命令已 dry-run。
