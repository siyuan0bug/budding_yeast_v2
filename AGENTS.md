# 开发与仓库治理规则

本文件定义当前开发规则，不记录实验进度、历史排行榜或逐次排障流水账。
用户的明确指令优先。更改目录和接口前先检查调用方、数据引用及当前运行任务。
历史版本规则均保留于 Git 提交历史，不作为当前操作依据。

科研任务跨会话/跨平台接手时，按所属创新路线先读对应接手入口（路线一采样算法：`docs/sampling/research/README.md`，编号 `R01+`；路线二神经算子：`docs/operators/research/README.md`，编号 `M01+`）及其指向的唯一研究记录/当前状态，核对真实运行状态后再行动。两条路线账本彼此独立，互不串台；新研究和结束结果须同步写回对应路线的研究编号、状态、证据与决策，禁止只留在聊天或平台私有memory；交接记录不替代用户授权，也不能成为重启已停止分支的依据。

## 1. 项目与运行环境

- 项目：酵母ODE参数、实际初值和查询时间到多变量完整轨迹的预测，以及训练样本选择/生成。
- 仓库：`/home/users/zsy/projects/budding_yeast_cell_cycle/budding_yeast_v2`。
- Python：`/home/users/zsy/.conda/envs/neuralop/bin/python`（neuralop）。
- `PYTHONPATH`必须包含`/home/users/zsy/projects/budding_yeast_cell_cycle`；库内使用`budding_yeast_v2.`绝对导入。
- 当前入口：`train.py`、`eval.py`、`tune.py`；批量入口为`run_pipeline.sh`、`run_tune.sh`、`run_sampling_budding.sh`、`run_sampling_fission.sh`。
- 不能因入口改名就宣称Fission支持了Budding新协议；各系统支持范围须实际验证。

## 2. 文件归属与依赖方向

| 内容 | 唯一职责位置 |
|---|---|
| 模型及注册 | `models/baselines/`、`models/ours/`、`models/yeast_lit_module.py` |
| 数据规则、ODE、编码、数据读取 | `data/` |
| 可复用训练、损失、评测、采样、物理及资源服务 | `utils/`对应子模块 |
| 批量调度入口 | `scripts/launch/` |
| 可复用科学分析CLI | `scripts/analysis/` |
| 独立评测CLI | `scripts/eval/` |
| 迁移、清理、仓库审计CLI | `scripts/maintenance/` |
| 正式单元/集成/回归测试代码 | `tests/` |
| 一次性探针、临时调试及其临时输出 | `scratch/`或`scratch/probes/` |
| 公共底座说明（数据、损失、评测、生成契约、Fission 扩展） | `docs/shared/` |
| 路线一（采样算法）指南、基线、榜单及独立科研账本 | `docs/sampling/`、`docs/sampling/research/`（`R01+`） |
| 路线二（神经算子）指南、榜单、历史档案及独立科研账本 | `docs/operators/`、`docs/operators/notes/`、`docs/operators/research/`（`M01+`） |

- `scripts/`中的正式工具也是需要维护和验证的代码，不是随意存放脚本的垃圾箱。
- 层次不同：入口/调度器可以调用scripts CLI；scripts调用utils/data/models。train.py、eval.py、models/data/utils不得反向导入scripts作为公共运行库。
- 多处需要的函数必须抽到合适的运行库，不能互相import分析脚本，也不能复制训练/归一化/评测循环。
- 每个正式工具提供参数解析、明确输入输出，导入时不得启动任务；子进程创建须在main guard下并有异常清理。
- 不得使用concurrent.py、asyncio.py、multiprocessing.py等遮蔽标准库的临时文件名。
- 禁止在仓库根目录创建临时Python、CSV、报告、日志、NPZ、权重或分析目录。根目录analysis/不再作为合法输出位置。
- scripts只存代码和必要的小型说明/固定测试资源，不保存运行生成的轨迹、权重、图片、报告或日志。
- 正式工具和正式测试应纳入版本管理；仅临时输出、缓存、大数据和scratch忽略。不得用忽略整个源码目录代替产物治理。

## 3. 输出目录与实验身份

数据根：`/home/users/zsy/mydata/budding_yeast`。项目父目录mydata是该路径的别名。

- 完整候选池：`offline_pools/`，只保存一份原始轨迹；不得为各算法复制累计训练轨迹。
- 当前Budding采样结果：`experiments/budding_sampling/<model>/<mutation或lhs>/<method>/<profile>/seed_<主seed>/`。
- 路径统一调用`utils/sampling/layout.py`；禁止为动态、生成、修复、ours再设平行结果根，禁止将哈希作为主要可读目录名称。
- `batches/`只放任务清单、状态、资源/启动日志和维护审计，不作为各实验正式评测目录。
- `shared/pool100k/seed_<主seed>/`放共享划分、初始样本ID、协议、输入缓存及seed记录。
- `summary/`放跨实验CSV、JSON、图和报告；单项结果、loss图、train.log、checkpoint放对应模型/算法实验目录。
- 旧eval_result/、train_result/、tune_results/及根archive中的实验产物，治理时迁往外部`experiments/`，按来源分类，禁止覆盖现有结果。
- 旧实验归档位于外部`experiments/archive/`；迁移、重定位、校验更新和删除须留审计，确认引用有效后才能去掉旧链接。
- 外部数据/结果/备份不提交Git。不得静默覆盖不同数据、源码或配置身份的同名实验。
- 模型/轨迹本身不因目录迁移改变数值；路径元数据变化时保留原记录并更新相应引用校验。

## 4. 归档即退役

- 归档内容保留，不因整理擅自删除。代码归档与实验结果归档必须区分。
- 一旦代码标为archive/retired，当前生产入口、运行库、注册表、默认配置和兼容层不得再导入、转发或执行它。
- 禁止用兼容shim或动态加载暗中继续调用归档实现。
- 若当前流程仍需要其中功能，先把必要功能迁入正确的在役模块并测试，再替换所有调用；退役归档原件不作为依赖。
- 旧checkpoint需要的序列化兼容由在役适配器承担，不得借此重新启用完整归档工作流；不能支持时明确报错说明范围。
- 在役在线服务位于utils/sampling/online；train.py、公共契约和兼容映射必须指向该位置。utils/archive/online原件保留且不再作为运行依赖，禁止重新接回。
- 用户明确要求保留的data/根目录原始代码是保护例外，不能借“去冗余”修改或删除。

## 5. 文档维护

- README只保留安装、常用命令和导航；AGENTS只保留开发规则及必要的存量问题提示。
- 文档按公共底座与两条并行科研线组织：`docs/shared/` 放共用数据/损失/契约，`docs/sampling/` 放采样算法指南、榜单与账本，`docs/operators/` 放神经算子指南、榜单、历史技术档案（`notes/`）与账本；早期过程记录留在 Git 历史。
- 对现行规则进行原位更新，不用每天追加状态公告让新旧规则并存。
- 每次实验的完整结果和排障流水放对应结果/批次目录；主题指南只更新结论、条件和报告链接。
- 跨平台科研知识、假设/决策主记录、当前状态和证据索引按路线分别维护于 `docs/sampling/research/`（`R01+`）与 `docs/operators/research/`（`M01+`）并纳入版本管理；原始运行指标、权重、轨迹、图片及自动生成的详细数值报告留在外部实验目录，通过文档链接引用。禁止在平台memory或外部summary再留第二份可编辑“当前研究状态”。
- 必须同步更新受影响的文档：数据/损失/评测→`docs/shared/`，采样流程与结果→`docs/sampling/`，模型架构与算子结果→`docs/operators/`。
- 删除重复文档前先核对是否含独立信息；不能将所有旧文档无差别塞进另一个archive来代替整理。
- 不编造结果、收敛、论文来源或跨系统支持；区分已实现、功能验证、正式实验和研究设想。

## 6. 科学契约与数据隔离

- 未获明确授权，不改变Budding/Fission的突变类型/分布、初值、ODE、事件、参数顺序、标签及仿真政策。
- Budding模型接口默认(B,39,2,T)与(B,141)，返回(B,39,T)；其他系统按其真实维度适配，禁止写死Budding维度冒充通用。
- 参数顺序来自原生PARAM_KEYS；物理参数/初值精度与模型float32输入分开管理，不能把float64候选直接送入float32模型。
- 统一使用data/normalization.py，禁止消费者偷偷更换逆变换；严格加载checkpoint保存的统计、拆分及预处理契约。
- 当前pool生成seed固定42；实验主seed控制独立的split/initial/model/selection随机流。普通同协议方法共享划分与初始集；原生流程例外单列。
- 切分、归一化拟合、采样和模型选择不得使用测试/real真值；允许完整训练侧标签的方法须明确访问条件与成本。
- 模型选择用来源池合成验证集；当前默认`rel_l2_safe`（零超参安全相对 L2，详见 `docs/shared/LOSSES_AND_PHYSICS_CONSTRAINTS.md`），不可根据real成绩挑epoch或seed，不得与历史 `rel_l2_eps0.01` 混排。
- 连续原生训练与普通逐轮refit须按各自明确协议处理，不能一刀切重置优化器或重拟合统计。
- baseline独立实现在项目中，不能运行时import外部baselines/sampling参考仓库；保留原方法机制并如实记录任务适配。
- 不给标准模型baseline加入其原方法没有的图先验、参数调制等机制；模型注册和输入输出契约保持一致。
- SC-FNO需要匹配数据及归一化的灵敏度监督；没有该监督不能冒名运行。
- 数据累计快照保存源引用/行号/必要权重，新增轨迹分块只写一次，生成失败按既定政策补足预算并计费。

## 7. 服务器与执行规则

- 正式长训练按用户授权范围启动；不得将状态检查或dry-run变成训练启动。
- 有在运行且记录sources身份的实验时，禁止热改其身份范围内源码；先停止/切换或等待结束，保留原运行证据。
- W&B只离线存本地，不上传云端。
- GPU4～7为独占卡，每卡最多一个GPU进程；共享卡也必须遵守本轮授权卡号和资源约束。
- 按系统有效剩余内存控制准入，保留约100GiB底线；不重新引入固定自有PSS配额。CPU、加载I/O、重评分并发分别约束。
- 只终止本任务拥有的进程组；线程/进程池必须有界提交、超时和退出清理，禁止递归启动。
- 仿真硬超时、无完成结果看门狗和重试沿用生产政策（既有5秒底层/35秒父级保护，不得在整理时移除或修改）。
- 训练中有限的大loss与NaN/Inf区分；最终原始预测、解码输出和指标必须有限，不得通过截断把Inf伪装成正常结果。
- 日志统一写各实验train.log；关键阶段带时间戳，不给每行重复加时间戳。

## 8. 验证与治理执行顺序

1. 盘点：区分代码、产物、在役功能、退役备份，建立引用清单；不得仅按文件名认定可删。
2. 迁出产物：代码与输出分离，核对清单、路径、计数和必要哈希。
3. 文档整理：更新当前规范、导航和链接，移出历史公告。
4. 代码退役：替换必要运行依赖、核对旧序列化兼容，再断开archive引用；保留归档原件。
5. 验证：运行改动涉及的测试、CLI帮助/dry-run；涉及训练接口时验证模型加载、一次前向及恢复。不能只靠py_compile宣称流程可用。
6. 留痕：记录修改/迁移范围、验证结果、未完成事项，不把待治理事项写成已经完成。
7. 交付前运行`python scripts/maintenance/audit_repository.py`，目录、在役依赖和现行导航必须通过；不能把有违规的结果称为治理完成。

不得把测试输出当成正式研究成绩，不得虚报“全量验证”。执行任何删除前必须确认已获授权的具体范围及活跃依赖。
