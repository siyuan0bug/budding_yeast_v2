# M04 九类一次性轨迹基线与 FNO 容量对照

2026-12-27。适用范围为固定时域的 Budding，141 个参数、39 个已知初值、500 个归一化时间点，输出 39×500。未启动正式训练，未按性能调参。2026-12-22 的十项清单作为历史候选保留。

## 入口与复核

在仓库根目录、neuralop 环境下使用。训练入口为 `train.py --baseline_profile paper_v1 --model <下表注册名> --dataset_name <已冻结数据集>`。配置自动固定 `one_time`、`rel_l2_safe`、`al_strategy none` 和下表结构，冲突参数会报错。宽度等设置见 `models/baselines/__init__.py::PAPER_V1`。默认 legacy 保留旧模型语义。显式指定输出目录时使用新目录。旧权重没有 profile 字段时按 legacy 加载。正式对比不可混用。正式协议标识为 `paper_v1_lhs51_wsd_amp`，写入 protocol.json、config.json 和 updates.json。早期 paper_v1 冒烟记录没有这个标识，不能并入新结果。

训练集打乱使用独立同种子 generator。拟合期间只向验证回调提供合成验证集，按 val_loss_synth 选权重，禁用真实样本可视化。通用日志中未计算的测试字段可能显示 NaN。不同样本的实际时长若不同，当前归一化时间输入不足，需先统一增加时长信息。

|注册名|固定结构和迁移范围|实标量数|
|---|---|---:|
|mlp|逐时刻拼接初值、参数和时间，352 宽，4 隐层|450599|
|deeponet|96 宽，4 隐层，96 基，trunk 末 GELU，branch 线性末层，分变量系数及偏置|445959|
|fedonet|96 宽，4 隐层，96 基，ReLU，线性末层，固定 64 个高斯频率，σ=10，随检查点保存|458112|
|fno|宽 192，4 层，单边 24 bin，右补 8|7290791|
|fno（显式 --width 48，目录 fno_48）|宽 48，4 层，单边 24 bin，右补 8，每个中间块一次 GELU|471815|
|laplace_no|宽 32，16 极点，1 PR，共享等距网格，保留作者瞬态通道收缩，取消旧版指数截断|81671|
|transolver|128 宽，4 层，4 头，32 slices，以时间为一维查询域，每点广播完整条件|433719|
|hp_fnox|4 层，每变量宽 12，468→32→468，24 bin，128 基，无补边，共享超网络读各自初值、参数、时间|543383|
|saot|96 宽，4 层，4 头，Haar，filter 关，线性层截断正态初始化|433287|
|coevol_no|96 宽，6 层，4 头，32 latents，s_exact，QKV 无偏置，无末归一化，DropPath 0→0.1，96→384→39 读出|578055|

实标量按复数参数乘二，包含注册但在某分支未使用的参数，固定 buffer 不计。Laplace NO 保持作者单层。FEDONet 使用作者构造器的频率数，原 notebook 也有 512 频率实验。两种 DeepONet 激活不同，不能单独归因于嵌入。hpFNOx 是时间域一次性迁移，联合归一化变量、时间和基维，仿射仅按基学习，避免 499.2 万个位置参数。保留低秩谱瓶颈，未复刻双场历史滚动。CoEvol-NO 的动量沿网络层传播，s_exact 下 eta_x 不参与更新与作者一致。

## 容量匹配提案

**2026-12-27 讨论，尚未采用。** 上表与[模型注册表](../../models/baselines/__init__.py#L40)仍采用 Laplace NO 宽 32。以下建议只涉及未来固定数据的架构对比。当前 LHS51 采样与已有 FNO-192 结果不变。

建议预先约定每个模型约 50 万个实标量参数（40 万至 60 万）。这是本项目的比较设计，不是会议要求。不同架构的宽度分别控制隐藏通道、注意力维度或基函数数量，统一宽度不能保证参数量接近。按参数量确定候选，不用验证或测试成绩选宽度。

| 比较用途 | 建议配置与依据 |
|---|---|
| 容量匹配组 | FNO-48、Laplace NO-80 和上表其余七类，约 43.3 万至 57.8 万参数。原创模型参加同组时也应报告是否在预算内。 |
| 大容量参照 | 保留 FNO-192，单列 729 万参数，固定数据从头训练。不同容量的结果不能单独证明架构优势。 |
| 紧凑参照 | 当前 Laplace NO-32 有 81,671 个参数。如只运行十项，提案用宽 80 替换它，不增加实验数量。 |

[原论文附录 A 表 A.1](../../../papers/baselines/neuralmodel/Cao%20等%20-%202023%20-%20LNO%20Laplace%20Neural%20Operator%20for%20Solving%20Differential%20Equations.pdf)中一维 ODE 实验宽度为 4。[作者 Duffing 实现](../../../baselines/neural_model/Laplace-Neural-Operator/1D_Duffing_c0/main.py#L131)使用单层 PR、16 个极点。项目将 181 维输入投影至 32 维，可能形成瓶颈，尚无欠拟合证据。提案保留单层 PR、16 个极点、瞬态收缩及 FP32，仅增宽至 80，对应 446,039 个参数。

宽 80 的 CPU 同权重检查使用作者 Duffing 计算和适配的输入输出层，输出最大绝对差为 0，输入及参数梯度相对最大模误差分别约 3.68e-8 和 2.91e-9。该检查不证明精度提升。单个 500×80×80×16 的 complex64 张量约 391 MiB，不能由此推算整网峰值。采用前需复核 batch 128 的 GPU 显存及数值稳定性。下方显存记录只覆盖宽 32。正式对比同时报告参数量、显存、训练时间和推理耗时。

## 正式入口与训练公平性

从仓库根目录预览计划，预览不读取训练数据、不建实验目录、不占用 GPU。

```bash
bash run_pipeline.sh --paper-v1 --dataset /path/to/frozen.npz
```

- 仅显式追加 `--run --gpu <授权卡号>` 会执行。本轮授权只用于合成验证。
- 正式批量入口使用 PAPER_CONFIGS，9 类 10 配置 × 种子 42、123、1024，单卡串行。固定划分后恰好 30000 条训练数据，每轮打乱遍历，再从独立随机排列取 80 条补足。各配置同种子同顺序。每轮 235 个完整 batch，每批 128，200 轮共 47000 次更新。禁用梯度累积。固定数据从头训练，使用 log1p 和训练集统计量，不复用逐轮采样结果。
- AdamW，权重衰减 1e-4，梯度裁剪 1。WSD 前 10 轮从 5e-5 线性升到 5e-4，保持至第 100 轮，后 100 轮余弦衰减至下限 1e-5。沿用 LHS51 的索引，第 101 轮仍为峰值，第 200 轮实际约 1.01209e-5。与四份 LHS51 history.csv 逐轮比较最大绝对差为 0。未比较两种调度的预测误差。
- CUDA 训练使用 BF16 mixed，Laplace NO 整网 32-true。保留局部 FP32 保护和 FP32 损失计算，关闭 TF32。CPU 和独立评测使用 FP32。直接调用 train.py 可用于小规模合成检查，正式预算由批量入口核验。
- 默认根目录为 EXP_ROOT 下的 operators，路径包含数据集、协议、batch、模型、种子。正式入口拒绝已存在的输出目录，任一进程失败就中止且保留现场，禁止 OOM 自动改 batch。新入口不依赖脚本内的 W&B 密钥，W&B 仅离线使用。
- config.json 记录数据集契约、实际划分顺序和归一化统计量的组合指纹 data_identity。updates.json 记录优化器调用、正学习率步数、全局步数、计划步数和合成验证最佳权重路径。正学习率步数不保证每个参数都改变。批处理核对同种子数据指纹和预算，等待全部模型选定检查点后才调用 eval.py。不同种子可能有不同数据划分，固定样本对照须提供冻结划分。

## CPU 验收

训练不依赖外部作者仓库。对照测试需要上级目录的 baselines/neural_model/ 和作者依赖。本机已在 scratch/paper_v1_deps 隔离准备 timm 0.9.16 和 einops 0.8.1。新环境若缺这两个包可在已有 PyTorch、torchvision 等依赖下执行 `python -m pip install --no-deps --target scratch/paper_v1_deps timm==0.9.16 einops==0.8.1`。

```bash
export PYTHONPATH="$PWD/..:$PWD/scratch/paper_v1_deps:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 WANDB_MODE=offline
python scripts/analysis/audit_baseline_alignment.py --paper --require-ready --output scratch/m04_lhs51/gate.json
python -m pytest -q tests/test_standard_baselines.py tests/test_new_neural_baselines.py tests/test_paper_baselines.py tests/test_baseline_cli_chain.py -k 'not hpo and not downstream'
```

- `--paper` 仅输出清单和来源差异。加 `--require-ready` 校验 21 份作者文件的 SHA256，运行九项契约、旧检查点兼容、人工数据 Lightning 单步及作者源码计算对照。即使过滤展示名单也检查整组。ready 仅对应这些检查。源文件索引见 `models/baselines/_upstream/paper_v1_sources.json`。
- `tests/test_paper_baselines.py` 覆盖 39×500、未来状态槽污染、CPU FP32/BF16 损失与梯度、重载一致性。MLP 核查独立逐点公式。`tests/test_baseline_cli_chain.py` 另用 32 点人工数据验证生产构造器和真实 Lightning 检查点。
- `tests/check_paper_upstream.py` 逐张量比较最大绝对差，阈值为 2e−5 + 2e−4 × 参考张量最大模。随机投影检查梯度。DeepONet 核查单变量同权重输出。FEDONet 直接运行作者五层标量网络，并独立验证四层多输出收缩。FNO 对照官方谱核和单 GELU 堆叠。Transolver、SAOT 对照打包输入。CoEvol 先对照同读出下的训练和推理，再调用原始标量 OperatorNet，将两边残差 LayerScale 暂设为 0.35 验证随机深度。SAOT 和 CoEvol 在权重映射之前单独核查初始化。Laplace 对照作者 PR 和适配输入输出层，未证明原瞬态公式的物理正确性。
- hpFNOx 双场 128 点、共享仿射参数的同权重对照覆盖四层、局部路径、调制与输出头，输出最大差 1.41e−7，24 个配对参数张量梯度最大差 2.48e−7。39 变量在联合归一化前独立核查第一个谱层，其余 38 个初值均检出非零导数。未证明 39 变量谱压缩无损。Laplace 输出差为零，参数梯度最大绝对差 0.03125，按全组最大模归一化约 7.28e−9，仍需监控训练稳定性。
- 严格验收 30 项通过，另执行同权重作者代码对照。四组定向回归共 151 项通过，排除 HPO 与 downstream，专项测试已包含在内。额外用人工 32 点数据执行一次 CPU Laplace NO 的 train.py 单步和 eval.py 重载，实际记录 1 次正学习率更新。
- 评审发现的 CPU 精度问题可由 `tests/test_paper_baselines.py` 回归验证。固定输入和目标，模型种子 42、123、1024。在外层开启 BF16 后，Laplace NO 的输出与全部参数梯度仍与 FP32 逐元素相同。

## Batch 128 合成显存验证

在授权卡 0–3 中选择空闲显存最多的 RTX A6000 GPU 2，初始空闲 26448 MiB，单进程分配器限制 16384 MiB。种子 42，输入 141 参数、39 初值和 500 个查询点，每项两步前向、损失、反向、裁剪和 AdamW 更新。含优化器状态，未计完整 Lightning 训练、数据管线及评估开销。仅验证可执行性。原始记录与一次性脚本在 scratch/m04_lhs51/gpu.jsonl 和 gpu.py。

|配置|峰值分配 MiB|峰值预留 MiB|
|---|---:|---:|
|mlp|480.6|612|
|deeponet|212.1|238|
|fedonet|225.3|252|
|fno|907.8|1096|
|laplace_no|593.8|728|
|transolver|1412.4|1506|
|hp_fnox|9473.7|10122|
|saot|1841.0|2090|
|coevol_no|3149.0|3402|
|fno_48|282.9|384|

## 历史 Batch 32 精度检查（FNO 宽 48）

以下是 NVIDIA RTX A6000 上单进程测试结果，设备号 2，PyTorch 2.7.1+cu118，CUDA 分配器上限为整卡的 16%。每项使用同一批人工输入，batch 32、39×500、141 参数，种子 42。先 FP32 前向反向，再用同一随机状态、目标和损失打开外层 BF16，比较预测与所有参数梯度。复梯度展开实部和虚部。显存为 FP32 的 torch.cuda.max_memory_allocated，未计优化器状态、训练器、其他进程或完整训练开销。

|入口|峰值分配 MiB|预测相对差|梯度余弦|
|---|---:|---:|---:|
|mlp|259.0|0.002651|0.999998|
|deeponet|95.9|0.004692|0.999996|
|fedonet|86.7|0.004053|0.999977|
|fno|102.2|0.003056|0.999996|
|laplace_no|489.4|0.000000|1.000000|
|transolver|466.8|0.006457|0.999982|
|hp_fnox|2642.4|0.006158|0.999975|
|saot|667.4|0.005606|0.999990|
|coevol_no|825.1|0.004448|0.999992|

Laplace NO 另在种子 123 和 1024 复核，三个种子均为输出差 0，梯度余弦约 1。外层 BF16 对其他模型仅作诊断，这是先前全 FP32 方案的记录。上述数据不能推断完整训练峰值显存、吞吐、稳定性或模型准确率。未启动正式实验。

独立验证工具为 `scripts/analysis/check_paper_precision.py`。默认使用 CPU。GPU 模式要求 CUDA_VISIBLE_DEVICES 仅暴露一个已授权设备，当前默认 FNO 宽度已改为 192。通过 `--device cuda --batch-size 32 --memory-fraction 0.16` 复核。原始结果在本机 `scratch/m04_fix/{gate,precision,gpu2,gpu2lap}.json`。
