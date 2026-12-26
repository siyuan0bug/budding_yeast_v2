# 拟采用的神经网络 Baseline 清单（2026-12-22）

本文件记录本轮从 [papers/baselines/neuralmodel](../../../../papers/baselines/neuralmodel) 选定的 **8 篇论文（对应 10 个注册入口）**，作为后续神经算子横向对比的默认基线子集。

`models/baselines/` 目录目前共注册 **25 个**标准实现；为避免对比矩阵过于庞杂，本轮仅选用下表列出的 **10 个入口**。其余 15 个实现保留在仓库中作为兼容与历史参考，不作为本轮必跑基线。

## 1. 选定清单（8 篇论文 → 10 个入口）

参数量按默认配置 `V=39, P=141, width=64, n_blocks=4, modes=24, T=500` 统计（复数参数 `numel()` 按 1 计）。

| 论文 | 官方源码目录（`baselines/neural_model/`） | 注册名（`--model`） | 实现文件 | 参数量 | 状态 | 采样隐特征接口 |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- |
| Li et al., 2021 — **FNO** | `neuraloperator` | `fno` | `models/baselines/fno.py` | `434,855` | 已有，沿用 | 支持 `return_features=True` 与 `gradient_bank` |
| Lu et al., 2021 — **DeepONet** | `deeponet` | `deeponet` | `models/baselines/deeponet.py` | `203,111` | 已有，沿用 | —（branch/trunk 内积结构） |
| Hao et al., 2023 — **GNOT** | `GNOT` | `gnot` | `models/baselines/gnot.py` + `_upstream/gnot.py` | `1,039,407` | 已有，沿用（已对齐 `mmgpt.py`） | —（异构注意力/专家） |
| Cao et al., 2023 — **LNO (Laplace)** | `Laplace-Neural-Operator` | `laplace_no` | `models/baselines/laplace_no.py` | `828,071` | 2026-12-22 新增 | 支持 `return_features=True` |
| Jing et al., ICLR 2026 — **hpFNOx** | `hpFNOx` | `fnox` | `models/baselines/hp_fnox.py` | `103,335` | 2026-12-22 新增（纯频域耦合） | 支持 `return_features=True` |
| Jing et al., ICLR 2026 — **hpFNOx** | `hpFNOx` | `hp_fnox` | `models/baselines/hp_fnox.py` | `107,911` | 2026-12-22 新增（耦合 + shift，旗舰） | 支持 `return_features=True` |
| Jing et al., ICLR 2026 — **hpFNOx** | `hpFNOx` | `hp_fnoc` | `models/baselines/hp_fnox.py` | `471,463` | 2026-12-22 新增（多通道 FNO + shift） | 支持 `return_features=True` 与 `gradient_bank` |
| Zhou et al., AAAI 2026 — **SAOT** | `SAOT` | `saot` | `models/baselines/saot.py` + `_upstream/saot.py` | `202,855` | 2026-12-22 新增（Fourier + Haar Wavelet + 门控） | 支持 `return_features=True` |
| Zeng et al., ICML 2026 — **CoEvol-NO** | `CoEvol-NO` | `coevol_no` | `models/baselines/coevol_no.py` + `_upstream/coevol_no.py` | `167,079` | 2026-12-22 新增（默认 `s_exact` 解析梯度） | 支持 `return_features=True` |
| Lee et al., ICLR 2026 — **KANO** | `KANO` | `kano` | `models/baselines/kano.py` | `134,823` | 2026-12-22 新增（$O(N^2)$ 等价分解 PDO + KAN 符号网） | 支持 `return_features=True` |

> **统一 Python 选单**：
> ```python
> SELECTED_NEURAL_BASELINES = (
>     "fno", "deeponet", "gnot", "laplace_no",
>     "fnox", "hp_fnox", "hp_fnoc",
>     "saot", "coevol_no", "kano",
> )
> ```

## 2. 命名区分与重命名记录

- **原 `lno` → `latent_no`**（[latent_no.py](../../../models/baselines/latent_no.py)，`200,199` 参数，已补充 `return_features=True`）：原文件实现的是 Wang & Wang 的 **Latent Neural Operator**（PhCA），**不是**本轮选定的 Cao et al. (2023) **Laplace Neural Operator**（`laplace_no`）。已删除旧 `lno.py` 并将注册名改为 `latent_no`，避免混淆；**`latent_no` 不属于上表 8 篇拟采用论文**。
- **`models/ours/hp_fno.py` (`hp_fno`) 与 `models/ours/hyper_fno.py` (`hyper_fno`)** 保持不变；标准基线 `hpFNOx` 家族使用独立名称 `fnox` / `hp_fnox` / `hp_fnoc`。

## 3. `hpFNOx` 拓展体取舍说明

- **纳入**：
  - `fnox`：`P1 + L2 + G_coupled + Q2c (w/ LayerNorm)`，用于与 `fno`（等价 `pFNOm`）对比，单独隔离频域跨变量耦合收益。
  - `hp_fnox`：论文主力旗舰，叠加轻量线性超网络每层加性 shift $s_\ell(t, P)$。
  - `hp_fnoc`：在标准 `fno` 上仅增加每层加性 shift，单独隔离超网络调制收益；保留 `project` 卷积输出头以兼容采样 `gradient_bank`。
- **未纳入**：
  - `FNOm` / `MWTc` / `DONc` / `U-Netc`（仓库已有 `fno` / `mwt` / `deeponet` / `unet`）。
  - `CFNO` / `CMWNO`（仅面向 2 变量系统，原论文在 4 变量实验中也已排除）。
  - 无约束 `Scale + shift`（原论文 Table 10 显示训练不稳定）。
  - `ortho` 正交基正则损失（属于损失修改，会破坏统一 `rel_l2_safe` 对比协议）。
- **大变量数（`V=39`）适配**：官方 2 变量实现将 `V * W` 展平后送入全连接复线性层；`hp_fnox.py` 使用紧凑的每变量宽度 `var_width` 与频域瓶颈 `spectral_dim`，使 `fnox` / `hp_fnox` 与标准 `fno` 保持可比参数量。

## 4. 关键适配与验证状态

- **运行依赖与隔离**：所有新模型运行时均不 `import` 外部 `baselines/neural_model/`；来源说明已同步至 [SOURCES.md](../../../models/baselines/licenses/SOURCES.md) 和 [audit_baseline_alignment.py](../../../scripts/analysis/audit_baseline_alignment.py)。
- **输入输出与精度**：统一遵循 `(B, V, 2, T) + (B, P) -> (B, V, T)`，已覆盖 Budding `(39, 141, 500)` 与 Fission `(16, 58, 300)`；FFT/复数/小波/PC 解析梯度均在 `float32`/`float64` 下计算以兼容 `bf16` autocast。
- **已验证（2026-12-22）**：
  - `pytest tests/test_standard_baselines.py tests/test_new_neural_baselines.py -q`：**`84 passed, 5 skipped`**（覆盖形状、梯度、严格重载、`return_features`、Fission 契约、BF16 autocast、`SAOT` 奇数长度、`KANO` 与朴素 $O(N^3)$ 定义等价性、`CoEvol-NO` 解析梯度与 autograd 等价性）。
  - `python scripts/maintenance/audit_repository.py`：`{"ok": true, "issues": []}`。
- **未执行**：尚未在 `offline_pools/` 或 30k COMPASS 数据集上启动正式多随机种子 `rel_l2_safe` 训练 benchmark；本清单不代表性能排名。
