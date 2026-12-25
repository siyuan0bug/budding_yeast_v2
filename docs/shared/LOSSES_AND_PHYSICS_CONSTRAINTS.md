# 损失、模型选择与评测

## 1. 训练损失：R30+ 默认 `rel_l2_safe`（零超参安全相对 $L_2$）与历史 `rel_l2`

损失实现位于 `utils/training/losses.py`，在 `log1p + Z-score` 归一化空间（记归一化轨迹为 $u_{b,v}(t) = (z_{b,v}(t) - \mu_v^{\text{train}}) / \sigma_v^{\text{train}}$）上逐样本、逐通道沿时间计算。

### 1.1 R30+ 正式默认：`rel_l2_safe`（`SafeRelativeL2Loss`，0 超参）

$$
\mathcal{L}_{\text{rel-L2-safe}} = \frac{1}{BV}\sum_{b,v}\frac{\|\hat{u}_{b,v} - u_{b,v}\|_2}{\sqrt{\|u_{b,v}\|_2^2 + T}} = \frac{1}{BV}\sum_{b,v}\frac{\text{RMSE}_t(\hat{u}_{b,v}, u_{b,v})}{\sqrt{\text{mean}_t(u_{b,v}^2) + 1}}
$$

- **零超参数、零魔术保护项**：在 Z-score 空间 $\mathbb{E}[\text{mean}_t(u^2)] = 1$，分母 `+ 1` 等价于还原到 `log1p` 空间的 $+(\sigma_v^{\text{train}})^2$；分子使用 PyTorch 原生零点次梯度安全的 `torch.linalg.vector_norm`，无需数值 $\varepsilon$。
- **解决核心病灶**：将守恒常量通道（`CDC14T + NET1T`）的参数梯度占比从 `83.9%` 压回 `9.6%`，在三随机种子（`42/123/1024`）实测中取得综合最优平衡（`RMSE 1.6286`、`SafeRelL2 0.0981`、`MAE 0.1449`、`Core-9 MAE 0.4050`、`6-Group 70.6%`、`Division MAE 0.291`）。
- **目录与协议隔离**：当前 30k 主实验归档至 `protocol_5k_30k_100plus100/fno/<pool>/<method>_continual_rounds/w192_n4_m24_b128_lr0.0005_rel_l2_safe_e10-200/seed_<seed>`（历史 10k R30+ 运行位于 `..._rel_l2_safe_e100-100-100-100-200`）；严禁将 `rel_l2_safe` 与历史 `rel_l2_eps0.01` 成绩混排。
- **验证选模与选样器对齐**：`YeastLitModule.validation_step` 按同款 `rel_l2_safe` 计算 `val_loss_synth` 选择 best checkpoint（持续协议下主评测 `model.ckpt` 取后 `100` ep 余弦退火窗口内 `val_loss_synth` 最优权重，严禁使用真实突变体或测试集挑模）；`SafeRelativeL2Loss.eps` 暴露等效梯度尺度 $\sqrt{T}$，保证梯度对齐选样器自动匹配真实训练损失导数。按 2026-12-22 会议纪要约定，论文公式表达采用右侧 `mean_t + 1` 无超参形式，不在论文公式分母中保留代码层工程 `+ T`。

### 1.2 历史 R01–R29 协议：`rel_l2`（`RelativeL2Loss`，`eps = 0.01`）

$$
\mathcal{L}_{\text{rel-L2}} = \frac{1}{BV}\sum_{b,v}\frac{\|\hat{u}_{b,v} - u_{b,v}\|_2}{\sqrt{\|u_{b,v}\|_2^2 + 0.01^2}}
$$

保留用于历史 R01–R29 实验复现与对照。注：在中心化 Z-score 空间里，当通道轨迹恒等于训练集均值（$u \equiv 0$）时，分母退化至 `0.01`，会放大该通道梯度（实测 `CDC14T/NET1T` 占走 `83.9%` 参数梯度能量）。

---

## 2. 锁定评测指标体系（物理空间，R30 正式定案）

所有评测均在**反归一化后的真实物理浓度空间**（`utils/evaluation/metrics.py`，版本号 `metric_version = physical_bvrmse_safe_rel_l2_v4`，输出 schema `v6`）执行，分为三组通用指标和芽殖酵母专用指标。

2026-12-26 更新了[采样汇总](../../utils/sampling/benchmark/reports.py)。每个已评测队列在 `performance.csv` 各占一行，包含四个归一化误差、有效通道 R² 和七个样本 NRMSE 统计量。逐样本 CSV 单独记录四个归一化误差，队列统计以全局 JSON 的 `trajectory_metrics` 为准。持续训练只报告一个终点时无 `performance.png` 学习曲线。旧模型补写范围见[采样指南](../sampling/GUIDE.md)。

1. **主指标：波形相对精度（对齐 *The Well* NeurIPS 2024 + *ODEBench* ICLR 2024）**
   - **`mean_bounded_vrmse`**（`primary_metric`）：对每样本 $i$、每变量 $v$，
     $$\text{bVRMSE}_{i,v} = \min\!\left(\frac{\text{RMSE}_t(\hat{y}_{i,v}, y_{i,v})}{\sigma_{i,v}},\; 1.0\right)$$
     当 $\text{Var}_t(y_{i,v}) > 10^{-10}$ 时 $\sigma_{i,v} = \text{Std}_t(y_{i,v})$；绝对平线（$\text{Var}_t \le 10^{-10}$）回退到测试集通道参考尺度 $s_v^{\text{ref}}$（`channel_reference_scales`：跨样本波动变量取全局标准差，全局守恒常量取全局 RMS）。
   - 配套统计：**`median_bounded_vrmse`**、**`p75_bounded_vrmse`**、**`p90_bounded_vrmse`**、**`mean_r2_pos`**（$R^2_+ = \text{mean}_{i,v}(1 - \text{bVRMSE}_{i,v}^2)$）、**`fit_pass_count` / `fit_pass_rate`**（达标阈值 `bVRMSE <= 0.50`，等价 $R^2_+ \ge 0.75$）。
2. **物理绝对与安全相对误差（不含 `WAPE`，不再以旧 `macro_trajectory_rel_l2` 或 `eps=0.01` `sample_channel_rel_l2` 作为主指标）**
   - **`MAE`**：全部 39 变量平均绝对误差；
   - **`RMSE`**：$\sqrt{\text{MSE}}$，真实浓度量纲均方根误差；
   - **`safe_sample_channel_rel_l2`**（0 超参物理安全相对 $L_2$，同时报告 `median_safe_rel_l2`、`p90_safe_rel_l2`）：
     $$\text{SafeRelL2}_{i,v}^{\text{phys}} = \frac{\text{RMSE}_t(\hat{y}_{i,v}, y_{i,v})}{\sqrt{\text{mean}_t(y_{i,v}^2) + (s_v^{\text{ref}})^2}}$$
     尺度不变且彻底消除敲除归零通道除以 `0.01` 的爆炸问题。
3. **测试集通道线性归一化误差（2026-12-24 增补，`NMSE / NRMSE / NMAE / NMaxE / R²`）**
   - **设计依据**：实测 `real_mutants (126)`、`lhs_test (5,000)`、`mutation_test (5,000)` 的 `39` 个蛋白通道标准差跨度达 $1.6\times 10^4$–$3.1\times 10^4\times$（如 `F5P` $\sigma \approx 0.0027$–$0.0033$ vs 最大通道 $45.5$–$103.8$），且全集下 `Var <= 1e-10` 通道数为 `0`（仅单样本内部存在约 `10%` 稳态平直通道）。因此评测必须在物理预测反归一化后线性消除量级偏差（不套 `log1p`，避免高浓度尖峰误差被对数压缩）。
   - **零泄漏独立归一化口径**：在 `eval.py`、`reporting.py`、`metrics.py` 中，每个测试队列（`real_mutants`、`lhs_test`、`mutation_test`）**各自独立**基于自身真实轨迹 $Y_{\text{test}}$ 冻结 `channel_reference_scales` $s_v^{\text{ref}}$（变化通道取测试集 $\text{Std}_{i,t}(y_{i,v,t})$；仅单样本/退化常数子集触发全局 $\text{RMS}_v \to 1.0$ 保护），所有对比方法在同一测试集内严格共用同一组 $s_v^{\text{ref}}$。
   - **输出指标**（等价于以 $s_v^{\text{ref}}$ 线性 Z-score 化后的无量纲误差 $\hat{p}-\hat{y}=(p-y)/s_v^{\text{ref}}$，同步输出至 `all_39_vars`/`all_16_vars`、`core_9_vars`、`core_metrics` 与逐样本 CSV）：
     - **`NMSE`**：$\text{mean}_{i,v,t}\big((\hat{p}_{i,v,t}-\hat{y}_{i,v,t})^2\big)$（全动态通道即 $\text{mean}_v(\text{MSE}_v / \text{Var}_v)$）；
     - **`NRMSE`**：全局 $\sqrt{\text{NMSE}}$，另在 `summarize` 和 `trajectory_metrics` 报告样本级分布 **`mean_sample_nrmse`**、**`median_sample_nrmse`**、**`p90_sample_nrmse`**、**`p95_sample_nrmse`**、**`worst_10pct_mean_nrmse`**、**`max_sample_nrmse`**、**`std_sample_nrmse`**；
     - **`NMAE`**（$\text{mean}_{i,v,t}|\hat{p}_{i,v,t}-\hat{y}_{i,v,t}|$）与 **`NMaxE`**（$\text{mean}_{i,v}\max_t |\hat{p}_{i,v,t}-\hat{y}_{i,v,t}|$，捕获脉冲尖峰误差）；
     - **`valid_channel_r2`**（`channel_r2_metrics`）：对齐 `valid_channel_correlation` 排除 $\text{Var}_{i,t} \le 10^{-10}$ 常数通道并计数 `undefined_r2_channels`，计算全局通道平均 $R^2 = 1 - \text{MSE}_v / \text{Var}_v$（Budding 另输出 `core_9_valid_channel_r2`）。
4. **芽殖酵母领域生物学动力学指标**（`pattern_groups.py` 物理规则树，仅用于 `budding`）
   - **`six_group_accuracy`**：6 类细胞周期表型（`P1/P2/P3/P4/P5a/P5b`）预测轨迹与真实轨迹标签一致率（附 6×6 混淆矩阵 `six_group_confusion`）；
   - **`division_count_mae`**：500 分钟窗口内观测细胞分裂次数（`MASS` 跳变计数）的平均绝对误差。

*(注：按 2026-12-22 会议纪要与 2026-12-24 评测升级定案，论文主表以测试集通道线性归一化指标 **`NMSE / NRMSE / NMAE`**、尾部 **`p90 / worst_10pct_mean_nrmse`**、稳健波形指标 **`bVRMSE`** 及 **`valid_channel_r2 / Correlation`** 为核心客观依据；物理原值 `MAE / MSE` 及领域 `six_group_accuracy / division_count_mae / core_9_vars` 作辅助对比与诊断。)*

---

## 3. 归一化、选模与数值约束

- 普通冷启动各轮按累计合成训练集严格重拟合 `log1p + Z-score` 统计量（`TRAIN_FIT_SCOPE`）；`real_mutants` 和测试集严禁参与归一化拟合、checkpoint 选择或选样。
- 同轮 best checkpoint 按来源池合成验证集的归一化训练损失（`val_loss_synth`）选择；跨轮与跨方法统一比较物理空间评测指标。
- 原始预测、逆变换和指标必须全部有限，不得通过解码 clamp 掩盖 `Inf/NaN`。
- 事件 ODE 不能跨跳变直接差分；PRE 使用预测轨迹识别并屏蔽可能事件邻域，不读取未选候选真实事件。
