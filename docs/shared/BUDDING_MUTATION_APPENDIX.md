# 附录 A：芽殖酵母细胞周期 ODE 系统的突变模块、参数映射与组合采样协议

本附录依据 `budding_yeast_v2/data/systems/budding/` 当前生产实现（目录版本 `real_supported_composites_19_modules_2026_11_12_934ada328586`）整理，完整刻画芽殖酵母（*Saccharomyces cerevisiae*）细胞周期 ODE 系统的突变模块集合、参数与初值重写算子、强度分布、同基因复合与跨基因兼容性约束、多模块组合采样机制以及防泄漏碰撞校验流程。本文仅描述当前生效代码；历史注释或旧文档与现行实现不一致之处统一列于 **A.8**。

---

## A.1 系统边界、符号定义与基准契约

1. **规范动力学模型（Canonical ODE）**：底层生物学引擎基于 Chen (2004) 模型（[`parameters.py`](file:///home/users/zsy/projects/budding_yeast_cell_cycle/budding_yeast_v2/data/systems/budding/parameters.py)、[`simulation.py`](file:///home/users/zsy/projects/budding_yeast_cell_cycle/budding_yeast_v2/data/systems/budding/simulation.py)、[`specification.py`](file:///home/users/zsy/projects/budding_yeast_cell_cycle/budding_yeast_v2/data/systems/budding/specification.py)），包含 **39** 个状态变量、**138** 个 ODE 动力学/环境参数（`get_default_params()`）及 **3** 个额外导出初值别名（`init_CDH1T`、`init_CDH1`、`init_BUB2`），导出参数向量 `PARAM_KEYS` 共 **141** 维（字典序排列）。仿真时间区间为 $t \in [0, 210]\,\text{min}$，均匀插值至 **500** 个时间步。
2. **真实测试基准与合成设计空间严格分离**：真实突变体基准（[`real_mutants.py`](file:///home/users/zsy/projects/budding_yeast_cell_cycle/budding_yeast_v2/data/systems/budding/real_mutants.py)）固定包含 **126** 个规范基因型（编号 `#1`–`#124`，含 `#2.1/#2.2` 与 `#61.1/#61.2`，以及四模块组合 `#42` 与时序诱导 `#104`），独立于合成突变目录；合成采样策略严格限定扰动阶数 $L \in \{1, 2, 3\}$（环境变量 `MDT` 不计入 $L$）。
3. **有效作用参数子空间**：全部激活 `(module, mode)` 对的 `TOUCH` 并集共 **55** 个键，其中 **51** 个位于 141 维 `PARAM_KEYS` 中（其余 **90** 维在突变设计空间中固定为野生型 WT 值），另有 **4** 个属于非 `PARAM_KEYS` 的初始化/事件联动别名（`init_Tem1`、`init_Cdc15`、`Vi20`、`kbub2`）。
4. **核心记号**：突变模块记为 $g$，等位基因模式记为 $m$，单模块突变对记为 $g[m]$，允许的同基因复合等位基因记为 $g[m_1+m_2]$，无量纲缩放/剂量或绝对赋值参数记为 $\alpha$，细胞质量倍增时间（碳源环境）记为 `mdt`（默认葡萄糖 `Glc`: $90.0$；半乳糖 `Gal`: $150.0$；棉子糖 `Raff`: $160.0$）。

```mermaid
flowchart LR
    A["层级配额与模块选择\n(L in {1,2,3}, 不计 MDT)"] --> B["等位基因模式分配\n与白名单复合扩展"]
    B --> C["参数足迹冲突消解\n(TOUCH 互斥 / 至多 30 次重抽)"]
    C --> D["强度采样\n(PRNG 或 Sobol 反 CDF)"]
    D --> E["参数/初值重写与碳源设定\n(GAL -> mdt=150)"]
    E --> F["真实突变体碰撞检测\n(179 维 tol + f32 输入键)"]
    F -->|未碰撞| G["精确阶数校验\n(module_count == L)"]
    F -->|碰撞| H["固定模块/环境救援\n(70% KO 弱化 / 30% 单等位重抽)"]
    H --> G
    G --> I["BDF 紧容差仿真与验收\n(rtol=1e-8, atol=1e-10)"]
```

---

## A.2 突变模块目录与等位基因模式分类

### A.2.1 激活模块（19 个遗传模块 + 1 个环境模块）

[`catalog.py`](file:///home/users/zsy/projects/budding_yeast_cell_cycle/budding_yeast_v2/data/systems/budding/catalog.py) 在当前版本中激活 **20** 个 `BINDING_GROUPS` 条目（含 **19** 个遗传模块与 **1** 个环境模块 `MDT`），合计 **65** 个激活 `(g, m)` 对（其中遗传模块 **64** 个、`MDT[MDT]` **1** 个）。下表列出各模块的角色、归一化先验权重 `P_bio_G`、可用模式，以及 `class` 加权（默认主臂）与 Table-S5 原始权重（`s5` 对照臂）下的模式概率。

| 组号 | 模块 $g$ | 角色 | `P_bio_G`（归一化） | 激活模式数 | 激活模式（`class` 概率 / `s5` 原始权重） |
| :--- | :--- | :--- | :---: | :---: | :--- |
| G1 | `CLN2` | `dose` | 0.0620 | 4 | `KO` (0.275 / 0.667), `GAL-OE` (0.275 / 0.211), `MC` (0.275 / 0.030), `ts` (0.176 / 0.092) |
| G2 | `CLN3` | `dose` | 0.0372 | 3 | `KO` (0.333 / 0.853), `GAL-OE` (0.333 / 0.113), `MC` (0.333 / 0.034) |
| G3 | `CLB2` | `dose` | 0.0744 | 7 | `KO` (0.167 / 0.090), `GAL-OE` (0.167 / 0.310), `MC` (0.167 / 0.075), `GAL-MC` (0.167 / 0.075), `ts` (0.107 / 0.035), `db` (0.119 / 0.310), `pLOF` (0.107 / 0.150)\* |
| G4 | `CLB5` | `dose` | 0.0496 | 4 | `KO` (0.269 / 0.370), `GAL-OE` (0.269 / 0.280), `MC` (0.269 / 0.070), `db` (0.192 / 0.280) |
| G5 | `SIC1` | `dose` | 0.0620 | 5 | `KO` (0.226 / 0.440), `GAL-OE` (0.226 / 0.350), `MC` (0.226 / 0.070), `db` (0.161 / 0.040), `PM` (0.161 / 0.100) |
| G6 | `CDC6` | `dose` | 0.0372 | 4 | `KO` (0.275 / 0.625), `GAL-OE` (0.275 / 0.125), `MC` (0.275 / 0.125), `DAmP` (0.176 / 0.125) |
| G7 | `BCK2` | `dose` | 0.0434 | 2 | `KO` (0.500 / 0.800), `MC` (0.500 / 0.200) |
| G8 | `SWI5` | `dose` | 0.0372 | 2 | `KO` (0.500 / 0.800), `GAL-OE` (0.500 / 0.200) |
| G9 | `CDC20` | `dose` | 0.0744 | 6 | `KO` (0.203 / 0.105), `GAL-OE` (0.203 / 0.160), `MC` (0.203 / 0.055), `ts` (0.130 / 0.055), `APC-A` (0.130 / 0.570), `DAmP` (0.130 / 0.055) |
| G10 | `CDH1` | `dose` | 0.0744 | 2 | `KO` (0.903 / 0.962), `CA` (0.097 / 0.038) |
| G11 | `CDC14` | `enzyme` | 0.0620 | 4 | `ts` (0.196 / 0.571), `GAL-OE` (0.304 / 0.143), `MC` (0.304 / 0.143), `DAmP` (0.196 / 0.143) |
| G12 | `NET1` | `enzyme` | 0.0434 | 4 | `TAB6-1` (0.045 / 0.375), `GAL-OE` (0.418 / 0.125), `ts` (0.269 / 0.375), `DAmP` (0.269 / 0.125) |
| G13 | `TEM1` | `enzyme` | 0.0434 | 4 | `KO` (0.275 / 0.250), `GAL-OE` (0.275 / 0.250), `MC` (0.275 / 0.250), `ts` (0.176 / 0.250) |
| G14 | `CDC15` | `enzyme` | 0.0434 | 4 | `KO` (0.275 / 0.250), `GAL-OE` (0.275 / 0.250), `MC` (0.275 / 0.250), `ts` (0.176 / 0.250) |
| G16 | `PDS1` | `dose` | 0.0496 | 3 | `KO` (0.368 / 0.430), `GAL-OE` (0.368 / 0.270), `db` (0.263 / 0.300) |
| G17 | `ESP1` | `enzyme` | 0.0434 | 2 | `ts` (0.391 / 0.750), `GAL-OE` (0.609 / 0.250) |
| G18 | `MAD2` | `event` | 0.0397 | 1 | `CSL` (1.000 / 1.000) |
| G19 | `BUB2` | `event` | 0.0397 | 1 | `CKO` (1.000 / 1.000) |
| G22 | `APC_Core` | `enzyme` | 0.0434 | 2 | `APC-A` (0.500 / 0.900), `ts` (0.500 / 0.100) |
| G24 | `MDT` | `event` | 0.0397 | 1 | `MDT` (1.000 / 1.000) |

\*注：`CLB2` 的原始 `s5` 权重和为 $1.045$，运行时在 `_sample_mode()` 中自动归一化；`pure_random` / `al_pool` / `offline_pool` 不使用 `P_bio_G` 或上述模式权重（见 **A.6**）。

### A.2.2 已停用模块（3 个模块，7 个 `(g, m)` 对）

因 126 个规范真实基因型均未靶向以下 3 个功能模块，目录将其移入 `DISABLED_BINDING_GROUPS`，全部采样器与 `require_mutation()` 门控均禁止抽取（但对应生化状态变量仍保留于 ODE 方程中）：

| 组号 | 模块 $g$ | 原定义模式 | 原关联参数 |
| :--- | :--- | :--- | :--- |
| G15 | `PPX` | `KO`, `GAL-OE`, `ts`, `db` | `ksppx`, `kdppxpp`, `kppnetpp` |
| G20 | `SBF_MBF` | `KO` | `kasbf`, `ksn2pp`, `ksb5pp` |
| G21 | `Mcm1` | `ts`, `KO` | `kamcm` |

### A.2.3 模式语义大类与权重方案（`MODE_CLASS` / `mode_freq`）

共 **15** 种模式标签被划分为 **6** 个语义大类，在启用 `_sample_mode()` 的图/结构采样器中支持四种模式权重臂（[`samplers/common.py`](file:///home/users/zsy/projects/budding_yeast_cell_cycle/budding_yeast_v2/data/systems/budding/samplers/common.py)）：`class`（默认，按大类配额 `MODE_CLASS_QUOTA` 赋权）、`role`（按角色亲和矩阵 `ROLE_AFFINITY` 赋权，仅 `dose`/`enzyme`/`tf`）、`flat`（模块内模式均匀）和 `s5`（Table-S5 拟合权重对照臂）。

| 语义大类 | 包含模式 | 激活 `(g, m)` 对数 | `MODE_CLASS_QUOTA` | `ROLE_AFFINITY` (`dose` / `enzyme` / `tf`) |
| :--- | :--- | :---: | :---: | :---: |
| `loss` | `KO` | 13 | 0.28 | 2.0 / 2.0 / 2.0 |
| `expression` | `GAL-OE`, `GAL-MC`, `MC` | 26 | 0.28 | 2.0 / 1.0 / 1.0 |
| `activity` | `ts`, `DAmP`, `pLOF`, `APC-A` | 16 | 0.18 | 1.0 / 2.0 / 1.0 |
| `stability` | `db`, `PM` | 5 | 0.20 | 2.0 / 1.0 / 1.0 |
| `structure` | `CA` | 1 | 0.03 | 1.0 / 1.0 / 2.0 |
| `event` | `CSL`, `CKO`, `TAB6-1`, `MDT` | 4 | 0.03 | 1.0 / 1.0 / 1.0 |

（历史 `pDEL` 分支仍留在 `apply_gene_mutation()` 中，但已不在任何激活模块的 `modes` 列表中。）

---

## A.3 逐（模块，模式）参数修改与初值/事件联动

默认生产配置采用 `mutant_aware` profile（[`mutations/mutant_aware.py`](file:///home/users/zsy/projects/budding_yeast_cell_cycle/budding_yeast_v2/data/systems/budding/mutations/mutant_aware.py)）。按赋值语义分为五类：
- **精确归零（Hard Closure）**：包括 `KO` 与 **8** 个 `EXACT_ZERO_TARGETS` 对（表内标 $\dagger$）。后者在 `mutant_aware` 分布与赋值函数两端均强制写为 $0.0$，即便外部调用方传入非零 $\alpha$ 也会被覆盖；且仅关闭反应速率，不抹除 `CDC20`/`CDC15`/`APC_Core` 的蛋白初态。
- **绝对赋值（`GAL-OE`）**：将 $\alpha$ 直接写入外源诱导合成项或总蛋白守恒量（而非乘以 WT 值）。`CLN2[GAL-OE]` 额外将内源 `ksn2pp` 置零。
- **离散拷贝放大（`MC` / `GAL-MC`）**：`MC` 将目标合成或总量参数乘以整数拷贝数 $\alpha = c$；`CLB2[GAL-MC]` 设为 `ksb2p = 0.12 × c`。
- **相对残余缩放（`ts`, `DAmP`, `pLOF`, `db`, `TAB6-1`）**：将受影响的 WT 速率乘以残余系数 $\alpha$（或 $f$）。
- **结构/检查点/环境特例**：`CA`、`PM`、`CSL`、`CKO`、`MDT` 及 `init_*` 别名。

### A.3.1 全量 65 个激活 `(g, m)` 对参数映射表

| 模块 $g$ | 模式 $m$ | 修改参数（WT 基线值） | 赋值公式 / 规则（`mutant_aware`） | 初值 / 事件联动说明 |
| :--- | :--- | :--- | :--- | :--- |
| `CLN2` | `KO` | `ksn2pp` (0.15) | `ksn2pp = 0` | — |
| `CLN2` | `GAL-OE` | `ksn2p` (0), `ksn2pp` (0.15) | `ksn2p = α`, `ksn2pp = 0` | 强设 `mdt = 150` |
| `CLN2` | `MC` | `ksn2pp` (0.15) | `ksn2pp = 0.15 · α` | — |
| `CLN2` | `ts` | `ksn2p` (0), `ksn2pp` (0.15) | `ksn2p = 0`, `ksn2pp = 0.15 · α` | — |
| `CLN3` | `KO` | `C0` (0.4) | `C0 = 0` | — |
| `CLN3` | `GAL-OE` | `C0` (0.4) | `C0 = α` | 强设 `mdt = 150` |
| `CLN3` | `MC` | `C0` (0.4) | `C0 = 0.4 · α` | — |
| `CLB2` | `KO` | `ksb2p` (0.001), `ksb2pp` (0.04) | 均为 `0` | — |
| `CLB2` | `GAL-OE` | `ksb2p` (0.001) | `ksb2p = α` | 强设 `mdt = 150` |
| `CLB2` | `GAL-MC` | `ksb2p` (0.001) | `ksb2p = 0.12 · α` ($\alpha \in \{2,\dots,10\}$) | 强设 `mdt = 150` |
| `CLB2` | `MC` | `ksb2p` (0.001), `ksb2pp` (0.04) | 各乘 $\alpha$ | — |
| `CLB2` | `ts` | `ksb2p` (0.001), `ksb2pp` (0.04) | 各乘 $\alpha$ | — |
| `CLB2` | `db` | `kdb2P` (0.15), `kdb2pp` (0.4) | `kdb2P = 0`, `kdb2pp = 0.4 · α` | — |
| `CLB2` | `pLOF` | `ksb2p` (0.001), `ksb2pp` (0.04) | 各乘 $\alpha$ | — |
| `CLB5` | `KO` | `ksb5p` (0.0008), `ksb5pp` (0.005) | 均为 `0` | — |
| `CLB5` | `GAL-OE` | `ksb5p` (0.0008) | `ksb5p = α` | 强设 `mdt = 150` |
| `CLB5` | `MC` | `ksb5p` (0.0008), `ksb5pp` (0.005) | 各乘 $\alpha$ | — |
| `CLB5` | `db` $\dagger$ | `kdb5pp` (0.16) | `kdb5pp = 0` | — |
| `SIC1` | `KO` | `ksc1p` (0.012), `ksc1pp` (0.12) | 均为 `0` | — |
| `SIC1` | `GAL-OE` | `ksc1p` (0.012) | `ksc1p = α` | 强设 `mdt = 150` |
| `SIC1` | `MC` | `ksc1p` (0.012), `ksc1pp` (0.12) | 各乘 $\alpha$ | — |
| `SIC1` | `db` $\dagger$ | `kd3c1` (1.0) | `kd3c1 = 0` | — |
| `SIC1` | `PM` | `kd2c1` (1.0), `kd3c1` (1.0) | 均为 `0` | — |
| `CDC6` | `KO` | `ksf6p` (0.024), `ksf6pp` (0.12), `ksf6ppp` (0.004) | 均为 `0` | — |
| `CDC6` | `GAL-OE` | `ksf6p` (0.024) | `ksf6p = α` | 强设 `mdt = 150` |
| `CDC6` | `MC` | `ksf6p`, `ksf6pp`, `ksf6ppp` | 各乘 $\alpha$ | — |
| `CDC6` | `DAmP` | `ksf6p`, `ksf6pp`, `ksf6ppp` | 各乘 $\alpha$ | — |
| `BCK2` | `KO` | `B0` (0.054) | `B0 = 0` | — |
| `BCK2` | `MC` | `B0` (0.054) | `B0 = 0.054 · α` | — |
| `SWI5` | `KO` | `ksswip` (0.005), `ksswipp` (0.08) | 均为 `0` | — |
| `SWI5` | `GAL-OE` | `ksswip` (0.005) | `ksswip = α` | 强设 `mdt = 150` |
| `CDC20` | `KO` | `ks20p` (0.006), `ks20pp` (0.6) | 均为 `0` | 保留蛋白初态自然衰减 |
| `CDC20` | `GAL-OE` | `ks20p` (0.006) | `ks20p = α` | 强设 `mdt = 150` |
| `CDC20` | `MC` | `ks20p` (0.006), `ks20pp` (0.6) | 各乘 $\alpha$ | — |
| `CDC20` | `ts` $\dagger$ | `ks20p` (0.006), `ks20pp` (0.6) | 均为 `0` | 不改蛋白初态 |
| `CDC20` | `APC-A` $\dagger$ | `ka20pp` (0.2) | `ka20pp = 0` | — |
| `CDC20` | `DAmP` | `ks20p` (0.006), `ks20pp` (0.6) | 各乘 $\alpha$ | — |
| `CDH1` | `KO` | `kscdh` (0.01), `init_CDH1T` (1.0), `init_CDH1` (0.9304992) | 均为 `0` | 直接改写 `y0[CDH1T] = y0[CDH1] = 0` |
| `CDH1` | `CA` | `kicdhpp` (0.08), `kscdh` (0.01) | `kicdhpp = 0`, `kscdh = 0.03` | — |
| `CDC14` | `ts` | 分支 1（p=0.5）：`ks14` (0.2)；<br>分支 2（p=0.5）：`ks14`, `kppc1` (4.0), `kppf6` (4.0), `kaswi` (2.0), `kacdhpp` (0.8) | 分支 1：`ks14 = 0.2 · U(0, 0.01)`；<br>分支 2：`ks14 = 0.2`，其余 4 项各乘 $\alpha$ | 分支随机性使用调用方 `rng`（Sobol 池内取坐标流） |
| `CDC14` | `GAL-OE` | `ks14` (0.2) | `ks14 = α` | 强设 `mdt = 150` |
| `CDC14` | `MC` | `ks14` (0.2) | `ks14 = 0.2 · α` | — |
| `CDC14` | `DAmP` | `ks14` (0.2) | `ks14 = 0.2 · α` | — |
| `NET1` | `TAB6-1` | `kasrent` (200.0), `kasrentp` (1.0) | 内部另抽 $f \sim \operatorname{LogU}(0.025, 0.1)$，两项各乘 $f$ | 忽略传入的 $\alpha$ |
| `NET1` | `GAL-OE` | `ksnet` (0.084) | `ksnet = α` | 强设 `mdt = 150` |
| `NET1` | `ts` | `kasrent` (200.0), `kasrentp` (1.0) | 各乘 $\alpha$ | — |
| `NET1` | `DAmP` | `ksnet` (0.084) | `ksnet = 0.084 · α` | — |
| `TEM1` | `KO` | `Tem1T` (1.0), `ka15pp` (1.0), `init_Tem1`\* | 均为 `0` | `prepare_initial_conditions` 见 `Tem1T == 0` 强置 `y0[TEM1] = 0` |
| `TEM1` | `GAL-OE` | `Tem1T` (1.0) | `Tem1T = α` | 强设 `mdt = 150` |
| `TEM1` | `MC` | `Tem1T` (1.0) | `Tem1T = 1.0 · α` | — |
| `TEM1` | `ts` | `Tem1T` (1.0), `ka15pp` (1.0), `init_Tem1`\* | `Tem1T = 0`, `init_Tem1 = 0`, `ka15pp = 1.0 · α` | 同上，置 `y0[TEM1] = 0` |
| `CDC15` | `KO` | `Cdc15T` (1.0), `kkpnetpp` (0.6), `init_Cdc15`\* | 均为 `0` | `prepare_initial_conditions` 见 `Cdc15T == 0` 强置 `y0[CDC15] = 0` |
| `CDC15` | `GAL-OE` | `Cdc15T` (1.0) | `Cdc15T = α` | 强设 `mdt = 150` |
| `CDC15` | `MC` | `Cdc15T` (1.0) | `Cdc15T = 1.0 · α` | — |
| `CDC15` | `ts` $\dagger$ | `kkpnetpp` (0.6) | `kkpnetpp = 0` | 不改蛋白初态 |
| `PDS1` | `KO` | `ks1pdspp` (0.03), `ks2pdspp` (0.055) | 均为 `0` | 保留蛋白初态 |
| `PDS1` | `GAL-OE` | `kspdsp` (0.0) | `kspdsp = α` | 强设 `mdt = 150` |
| `PDS1` | `db` $\dagger$ | `kd2pdspp` (0.2), `kd3pdspp` (0.04) | 均为 `0` | — |
| `ESP1` | `ts` | `kasesp` (50.0), `kdiesp` (0.5) | 各乘 $\alpha$ | — |
| `ESP1` | `GAL-OE` | `ESP1T` (1.0) | `ESP1T = α` | 强设 `mdt = 150` |
| `MAD2` | `CSL` | `Vi20_active` (8.0), `Vi20`\* | 均为 `0.01` | 触发 `is_mad2_ko=True`，事件 3 复位 `y0[Vi20]=0.01` |
| `BUB2` | `CKO` | `BUB2_active` (1.0), `init_BUB2` (0.2), `kbub2`\* | 均为 `0` | 触发 `is_bub2_ko=True`，`y0[BUB2]=0` 且事件 3/4 复位为 `0` |
| `APC_Core` | `APC-A` $\dagger$ | `ka20pp` (0.2) | `ka20pp = 0` | — |
| `APC_Core` | `ts` $\dagger$ | `ks20p`, `ks20pp`, `kscdh`, `init_CDH1T`, `init_CDH1` | 均为 `0` | 改写 `y0[CDH1T] = y0[CDH1] = 0` |
| `MDT` | `MDT` | `mdt` (90.0) | `choice([90, 150, 160], p=[0.75, 0.18, 0.07])` | 若存在 `GAL-OE`/`GAL-MC`，会被统一覆写为 `150.0` |

\*注：`init_Tem1`、`init_Cdc15`、`Vi20`、`kbub2` 不在 141 维 `PARAM_KEYS` 中，由 [`simulation.py`](file:///home/users/zsy/projects/budding_yeast_cell_cycle/budding_yeast_v2/data/systems/budding/simulation.py) 的 `prepare_initial_conditions()` 直接消费并作用于状态初值或事件复位标志。`WT` 基线态中 `y0[TEM1] = 0.9038969`、`y0[CDC15] = 0.6565329`、`y0[Vi20] = 0.01`、`y0[CDH1T] = 1.0`、`y0[CDH1] = 0.9304992`、`y0[BUB2] = 0.2`。

### A.3.2 `mutant_aware`（默认）与历史 `mass` Profile 的全部差异

经对全部 65 个激活对的程序化逐项比对，两个 profile 仅在以下条目上存在差异：

| 差异项 | `mutant_aware`（当前默认） | `mass`（历史兼容） |
| :--- | :--- | :--- |
| `CDC20[ts]` | `EXACT_ZERO_TARGETS`，强制 `ks20p = ks20pp = 0` | 按 `α` 缩放：`p_wt · α` |
| `CDC14[ts]` 分支 1（50%） | `ks14 = p_wt['ks14'] · U(0, 0.01)` | `ks14 = 0.0` |
| `MC` 强度分布 | 离散整数 $c \in \{2,\dots,c_{\max}(g)\}$，$P(c) \propto 1/c$ | 连续 $\operatorname{LogU}(2, c_{\max}(g))$ |
| `CLN2[GAL-OE]` 范围 | $\operatorname{LogU}(0.06, 0.30)$ | $\operatorname{LogU}(0.03, 0.30)$ |
| 其余 7 个 `EXACT_ZERO_TARGETS` 对 | 分布端与赋值端均固定 `0.0` | 分布端抽取遗留数值，但赋值端仍写为 `0.0`（`quantiles.py` 保留 `exact_zero=False` 兼容接口） |
| `MDT[MDT]` 采样概率 | `p = [0.75, 0.18, 0.07]` | 均匀随机抽 `[90, 150, 160]` |

---

## A.4 突变强度分布、反累积分布映射与碳源耦合

[`distributions/ranges.py`](file:///home/users/zsy/projects/budding_yeast_cell_cycle/budding_yeast_v2/data/systems/budding/distributions/ranges.py) 与 [`distributions/mutant_aware.py`](file:///home/users/zsy/projects/budding_yeast_cell_cycle/budding_yeast_v2/data/systems/budding/distributions/mutant_aware.py) 定义了参数强度分布，[`distributions/quantiles.py`](file:///home/users/zsy/projects/budding_yeast_cell_cycle/budding_yeast_v2/data/systems/budding/distributions/quantiles.py) 提供 Sobol 准随机反 CDF 映射（统一先将概率坐标裁剪至 $[10^{-6}, 1 - 10^{-6}]$）。其中 $\operatorname{LogU}(a, b)$ 表示 $\alpha = 10^{U(\log_{10} a,\, \log_{10} b)}$。

### A.4.1 各模式强度分布

| 模式 | 适用模块 | 分布律（`mutant_aware`） | 备注 |
| :--- | :--- | :--- | :--- |
| `GAL-MC` | `CLB2` | 离散整数 $c \in \{2,\dots,10\}$，$P(c) \propto 1/c$ | `ksb2p = 0.12 · c ∈ [0.24, 1.20]` |
| `MC` | 11 个模块 | 离散整数 $c \in \{2,\dots,c_{\max}(g)\}$，$P(c) \propto 1/c$ | `CLN3/CLB2`: 8；`CLN2/CLB5/CDC14/TEM1/CDC15`: 10；`CDC6/BCK2`: 15；`SIC1`: 20；`CDC20`: 30 |
| `DAmP` | `CDC6`, `CDC20`, `CDC14`, `NET1` | $\mathrm{clip}(\mathcal{N}(0.20, 0.05^2),\, 0.05,\, 0.40)$ | 裁剪而非截断重抽 |
| `pLOF` | `CLB2` | $\mathcal{U}(0.10, 0.50)$ | — |
| `ts` | `CDC14` | $\mathcal{U}(0.05, 0.35)$ | 仅用于分支 2；分支 1 另有 `U(0, 0.01)` |
| `ts` | `TEM1`, `ESP1` | $\operatorname{LogU}(0.001, 0.004)$ | `TEM1 ka15pp ∈ [0.001, 0.004]`；`ESP1 kasesp ∈ [0.05, 0.2]`, `kdiesp ∈ [0.0005, 0.002]` |
| `ts` | `NET1` | $\operatorname{LogU}(0.025, 0.10)$ | `kasrent ∈ [5.0, 20.0]`, `kasrentp ∈ [0.025, 0.10]` |
| `ts` | `CDC20`, `CDC15`, `APC_Core` | 固定 `0.0`（`EXACT_ZERO_TARGETS`） | 见 A.3.1 |
| `ts` | `CLN2`, `CLB2` | $0.20 \cdot \mathrm{Beta}(0.5, 2.0)$ | 支撑 $(0, 0.20]$，均值 $0.04$ |
| `db` | `CLB2` | $\operatorname{LogU}(0.017/0.4,\, 0.068/0.4) = \operatorname{LogU}(0.0425, 0.17)$ | 对应 `kdb2pp ∈ [0.017, 0.068]`，同时 `kdb2P = 0` |
| `db` | `CLB5`, `SIC1`, `PDS1` | 固定 `0.0`（`EXACT_ZERO_TARGETS`） | — |
| `TAB6-1` | `NET1` | $f \sim \operatorname{LogU}(0.025, 0.10)$ | 在 `apply_gene_mutation()` 内部采样 |

### A.4.2 14 个激活 `GAL-OE` 模块的绝对赋值区间

| 模块 $g$ | 目标参数 | WT 值 | $\operatorname{LogU}$ 区间 | 相对 WT 倍率 |
| :--- | :--- | :---: | :---: | :---: |
| `CLN2` | `ksn2p`（另 `ksn2pp=0`） | 0 | $[0.06, 0.30]$ | 组成型替代 |
| `CLN3` | `C0` | 0.4 | $[1.0, 5.0]$ | $2.50\times\text{–}12.50\times$ |
| `CLB2` | `ksb2p` | 0.001 | $[0.002, 0.60]$ | $2.00\times\text{–}600.00\times$ |
| `CLB5` | `ksb5p` | 0.0008 | $[0.004, 0.03]$ | $5.00\times\text{–}37.50\times$ |
| `SIC1` | `ksc1p` | 0.012 | $[0.03, 0.36]$ | $2.50\times\text{–}30.00\times$ |
| `CDC6` | `ksf6p` | 0.024 | $[0.10, 0.60]$ | $4.17\times\text{–}25.00\times$ |
| `SWI5` | `ksswip` | 0.005 | $[0.02, 0.10]$ | $4.00\times\text{–}20.00\times$ |
| `CDC20` | `ks20p` | 0.006 | $[0.50, 12.0]$ | $83.33\times\text{–}2000.00\times$ |
| `CDC14` | `ks14` | 0.2 | $[0.30, 1.20]$ | $1.50\times\text{–}6.00\times$ |
| `NET1` | `ksnet` | 0.084 | $[0.15, 0.60]$ | $1.79\times\text{–}7.14\times$ |
| `TEM1` | `Tem1T` | 1.0 | $[2.0, 8.0]$ | $2.00\times\text{–}8.00\times$ |
| `CDC15` | `Cdc15T` | 1.0 | $[3.0, 20.0]$ | $3.00\times\text{–}20.00\times$ |
| `PDS1` | `kspdsp` | 0 | $[0.02, 0.25]$ | 组成型新增 |
| `ESP1` | `ESP1T` | 1.0 | $[1.5, 6.0]$ | $1.50\times\text{–}6.00\times$ |

### A.4.3 碳源环境（`mdt`）耦合规则与无结构对照 `LHS-Matched-51`

- **有 `GAL-OE` 或 `GAL-MC`**：一律强制 `mdt = 150.0`（半乳糖培养条件）。
- **无 `GAL` 模式且未被 `MDT` 修改**：
  - `random`、`random_ko_interval`、`mass`、`gibbs`、`gibbs_sobol`、`kdpp`、`kdpp_curvature`、`motif`、`twins`：`mdt ∈ {90.0, 150.0, 160.0}`，概率为 **`(0.75, 0.18, 0.07)`**。
  - `pool`（`sobol.py`）、`al_pool.py`、`offline_pool.py`（`--kind mutation`）：概率为 **`(0.80, 0.15, 0.05)`**。
- **独立混合边缘对照 `LHS-Matched-51`（[`lhs.py`](file:///home/users/zsy/projects/budding_yeast_cell_cycle/budding_yeast_v2/data/systems/budding/lhs.py)）**：用于在无模块耦合先验下进行对照消融。该设计将 90 个非活跃列固定为 WT，在 51 个活跃参数列上采用概率空间拉丁超立方采样（`scipy.stats.qmc.LatinHypercube`）并通过全混合边缘分布的广义反 CDF（原子质量匹配 + 54 步二分）映射回物理值；其中两对必配初态/事件参数共享完整概率坐标（`init_CDH1T ↔ init_CDH1`、`BUB2_active ↔ init_BUB2`），故实际独立坐标为 **49** 维。

---

## A.5 同基因复合白名单、兼容性约束与组合空间规模

1. **同基因复合突变白名单（`COMPOSITE_REAL_EVIDENCE`）**：仅当真实基因型中存在直接先例时，才允许同一遗传模块叠加两种模式；目前共 **4** 组，均为 **`GAL-OE + db`**：
   - `CLB2[GAL-OE+db]`（证据：`#62`；注 `#50` 由独立模式 `CLB2[GAL-MC]` 表达）
   - `CLB5[GAL-OE+db]`（证据：`#72`）
   - `SIC1[GAL-OE+db]`（证据：`#29`）
   - `PDS1[GAL-OE+db]`（证据：`#83`, `#84`）
   加上 64 个单一遗传 `(g, m)` 对，19 个遗传模块共提供 **68** 个合法单模块等位基因选项。
2. **跨基因参数足迹互斥（`TOUCH` Disjointness）**：任意两项修改 $(g_1, m_1)$ 与 $(g_2, m_2)$ 必须满足 `TOUCH(g1, m1) ∩ TOUCH(g2, m2) = ∅`。当前全部跨基因共享参数仅 **6** 个（均围绕 `APC_Core` 与 `CDC20`/`CDH1`）：`ka20pp`、`ks20p`、`ks20pp`、`kscdh`、`init_CDH1T`、`init_CDH1`，由此精确产生 **8** 组非法的二阶组合：
   - `APC_Core[APC-A]` × `CDC20[APC-A]`（共享 `ka20pp`）
   - `APC_Core[ts]` × `CDC20[{DAmP, GAL-OE, KO, MC, ts}]`（共享 `ks20p` / `ks20pp`）
   - `APC_Core[ts]` × `CDH1[{CA, KO}]`（共享 `kscdh` / `init_CDH1T` / `init_CDH1`）
3. **冲突消解与严格阶数校验**：`_resolve_conflicts()`（[`samplers/common.py`](file:///home/users/zsy/projects/budding_yeast_cell_cycle/budding_yeast_v2/data/systems/budding/samplers/common.py)）对冲突对至多执行 **30** 次模式重抽（优先重抽 $i$，无干净选项则重抽 $j$，仍失败则删除 $i$ 并重新扫描剩余列表以防暴露次生冲突）。随后 [`sampling_policy.py`](file:///home/users/zsy/projects/budding_yeast_cell_cycle/budding_yeast_v2/data/systems/sampling_policy.py) 的 `valid_candidate()` 严格要求：非真实样本必须满足 $1 \le L \le 3$、去重遗传模块数 `module_count == L`（不含 `MDT`）、无非法/违背 `EXACT_ZERO_TARGETS` 或复合白名单的条目；若冲突消解导致模块数减少，则外层拒绝并重抽直至满足目标阶数 $L$。
4. **L1–L3 精确组合空间枚举**（由 [`quotas.py`](file:///home/users/zsy/projects/budding_yeast_cell_cycle/budding_yeast_v2/data/systems/budding/quotas.py) 的 `enumerate_combinations()` 统计，不含 `MDT`）：

| 阶数 $L$ | 模块集合数 $\binom{19}{L}$ | 可行模块集合数 | 合法等位基因组合（含复合 / 不含复合） | 被拒绝冲突组合（含复合 / 不含复合） | 仅含离散/固定强度单元数 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 19 | 19 | 68 / 64 | 0 / 0 | 25 |
| 2 | 171 | 171 | 2,152 / 1,909 | 8 / 8 | 284 |
| 3 | 969 | 969 | 42,120 / 35,270 | 478 / 446 | 1,953 |
| **合计** | **1,159** | **1,159** | **44,340 / 37,243** | **486 / 454** | **2,262** |

---

## A.6 模块组合机制与采样策略汇总

### A.6.1 激活调控模块图（供结构感知策略使用）

[`topology.py`](file:///home/users/zsy/projects/budding_yeast_cell_cycle/budding_yeast_v2/data/systems/budding/topology.py) 将原始模块图投影至当前激活的 20 个节点后，保留 **33** 条有向符号边（`10` 条激活 `+`，`23` 条抑制 `-`）：
- **孤立节点（deg = 0）**：`BCK2`、`MDT`。
- **高连接枢纽（`HUBS_DEG3`，无向度 $\ge 3$，共 10 个）**：`CDH1` (7), `CLB2` (6), `CDC20` (5), `SIC1` (5), `APC_Core` (4), `CDC14` (4), `CDC6` (4), `CLB5` (4), `PDS1` (4), `SWI5` (3)。
- **二阶无序模块对分类（共 $\binom{20}{2}=190$ 对）**：`C-A`（直接负边、共享正出边或图距 $\le 1$）**31** 对；`C-B`（图距 2–3）**76** 对；`C-D`（图距 $\ge 4$ 或不连通）**83** 对；汇合输入对 `CONVERGENT_PAIRS`（共享任意出边靶点）**25** 对。
- **33 条边清单**：
  - 激活边（10）：`CLB2→CDC20`, `CDC14→CDH1`, `CDC14→SIC1`, `CDC14→CDC6`, `SWI5→SIC1`, `SWI5→CDC6`, `CDC15→NET1`, `TEM1→CDC15`, `CDC20→APC_Core`, `CDH1→APC_Core`。
  - 抑制边（23）：`CDC20⊣CLB2`, `CDC20⊣CLB5`, `CDC20⊣PDS1`, `CDH1⊣CLB2`, `CDH1⊣PDS1`, `CLB2⊣CDH1`, `CLB5⊣CDH1`, `CLN2⊣CDH1`, `CLN3⊣CDH1`, `SIC1⊣CLB2`, `SIC1⊣CLB5`, `CDC6⊣CLB2`, `CDC6⊣CLB5`, `NET1⊣CDC14`, `BUB2⊣TEM1`, `MAD2⊣CDC20`, `PDS1⊣ESP1`, `APC_Core⊣CLB2`, `APC_Core⊣PDS1`, `CLB2⊣SWI5`, `CLB2⊣SIC1`, `CLB5⊣SIC1`, `CLN2⊣SIC1`。

### A.6.2 各类采样器的组合与配额规则对比

全局默认层级配额（[`sampling_policy.py`](file:///home/users/zsy/projects/budding_yeast_cell_cycle/budding_yeast_v2/data/systems/sampling_policy.py)）：静态数据集 `STATIC_RATIOS = (0.10, 0.40, 0.50)`；候选池 `POOL_RATIOS = (0.05, 0.40, 0.55)`（部分专用池生成路径会覆写该比例，见下表）。

| 配方 / 模块 | 层级分布 | 模块组合规则 | 模式选择与复合扩展 | 强度分布 | 关键机制 / 备注 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `budding_random` / `_ko_interval` ([`samplers/random.py`](file:///home/users/zsy/projects/budding_yeast_cell_cycle/budding_yeast_v2/data/systems/budding/samplers/random.py)) | `STATIC_RATIOS` | 无放回均匀抽 $L$ 个模块（含 `MDT`） | 排序后均匀抽模式；`COMPOSITE_ELIGIBLE` 25% 触发 `expand_composites()` | PRNG（`_ko_interval` 将 `KO` 参数改为 $U(0, 10^{-4})$） | 零图先验，单条 `RandomState` 流；冲突重抽默认走 `class` 权重 |
| `offline_pool` `--kind mutation` ([`offline_pool.py`](file:///home/users/zsy/projects/budding_yeast_cell_cycle/budding_yeast_v2/data/systems/budding/offline_pool.py)) | 自然均匀（无预设 L1/L2/L3 比例） | 在 **1,159** 个合法遗传模块集合（不含 `MDT`）上均匀抽取 | 在该集合的全部合法完整等位基因列表（含 4 组 `GAL-OE+db`）上均匀抽取；**不使用** `expand_composites` | PRNG（非 `GAL` 时 `mdt` 概率 `(0.80, 0.15, 0.05)`） | 主动采样主候选池生成器；SQLite 全局去重（float64 签名 + float32 输入键） |
| `budding_pool`（`parameter_only`）([`al_pool.py`](file:///home/users/zsy/projects/budding_yeast_cell_cycle/budding_yeast_v2/data/systems/budding/al_pool.py)) | `waterfill_quotas` 均衡决定 | 对 1,159 个模块集合按**容量上限注水等额分配**（离散有限集合精确枚举容量） | 集合内向当前计数最少的等位基因单元均衡填充 | 有限单元精确加权枚举；连续单元用 16 维扰动 Sobol | 每块含独立 `SeedSequence` 流；若非 `parameter_only` 则退回 `samplers/sobol.py` |
| `budding_mutant_aware` ([`samplers/mass.py`](file:///home/users/zsy/projects/budding_yeast_cell_cycle/budding_yeast_v2/data/systems/budding/samplers/mass.py)) | `STATIC_RATIOS` | `L1`: 轮转打乱的 `(g,m)` 网格；`L2/L3`: **50%** i.i.d. 均匀 + **50%** 图结构配额：`L2` 为 `{C-A:0.30, C-B:0.30, C-C:0.15, C-D:0.25}`；`L3` 为 `{convergent:0.30, cascade:0.25, star:0.25, antag_core:0.15, orthogonal:0.05}` | 默认 `class` 权重（`L1` 非 `flat` 时重抽模式）；`convergent` 有 60% 概率用“双输入偏 LoF、第 3 效应子偏 GoF (60%)”启发式；25% `expand_composites()` | PRNG | `v2` 无泄漏结构感知采样器（`GENE_WEIGHT_ARM='uniform'`）；`C-C`/`star` 枢纽含 `HUBS_DEG3 + ['MDT']` |
| `budding_gibbs` / `gibbs_sobol` ([`samplers/gibbs.py`](file:///home/users/zsy/projects/budding_yeast_cell_cycle/budding_yeast_v2/data/systems/budding/samplers/gibbs.py), [`samplers/sobol.py`](file:///home/users/zsy/projects/budding_yeast_cell_cycle/budding_yeast_v2/data/systems/budding/samplers/sobol.py)) | `STATIC_RATIOS` | `L1`: 轮转网格；`L2/L3`: 精确遍历 $\binom{N}{L}$，按 pairwise 能量 $W_{ij} = \frac{1}{\max(d_{ij},0.5)} + \lambda_{\text{edge}} E_{ij} + \lambda_{\text{fanin}} F_{ij}$ 取 $P(S) \propto \exp(\bar{W}_S / T)$（默认 $T=0.8, \lambda_{\text{edge}}=1.0, \lambda_{\text{fanin}}=1.5$） | `_sample_mode()` + 25% `expand_composites()` | PRNG / 16 维扰动 Sobol 反 CDF | `d_{ij}` 为无向最短路（不连通设 10.0） |
| `budding_kdpp` / `kdpp_curvature` ([`samplers/kdpp.py`](file:///home/users/zsy/projects/budding_yeast_cell_cycle/budding_yeast_v2/data/systems/budding/samplers/kdpp.py)) | `STATIC_RATIOS`（后者 `queue_multiplier=1.35`） | `L1`: 轮转网格；`L2/L3`: 图扩散核 $K=\exp(-\tau L_{\text{norm}})$（$\tau=0.5$）构造相似度矩阵 $S$ 与质量权重 $q$（无向版 $q_i=(d_i+1)^{0.15}$；有向版含 2/3 环与入/出度），精确采样 $k$-DPP | `_sample_mode()` + 25% `expand_composites()` | PRNG | `kdpp_curvature` 额外对低曲率平坦轨迹（`<0.01`）仅以 `flat_prob=0.20` 保留 |
| `budding_motif` ([`samplers/motif.py`](file:///home/users/zsy/projects/budding_yeast_cell_cycle/budding_yeast_v2/data/systems/budding/samplers/motif.py)) | `STATIC_RATIOS` | `L1`: 轮转网格；`L2`: 直接边 ∪ 9 组 `PARALLEL_DISTAL_PAIRS`；`L3`: 无向模块图上的连通三元诱导子图 | 45% 偏 `KO`，25% 偏衰减/事件模式，其余偏 GoF | PRNG | 内部虽有 `L4`/`L5` 代码，但公共管线限制 $L \in \{1,2,3\}$ |
| `budding_bams` ([`samplers/bams.py`](file:///home/users/zsy/projects/budding_yeast_cell_cycle/budding_yeast_v2/data/systems/budding/samplers/bams.py)) | `STATIC_RATIOS` | `L1`: 轮转网格；`L2`: `{antag:0.35, cascade:0.35, convergent:0.20, random:0.10}`；`L3`: 有向符号前沿扩展（`FluxWalk`） | 沿边符号传播极性（60% 概率选择补偿极性）+ 25% `expand_composites()` | PRNG + 可选 3 步对数尺度二分（探测分裂/阻滞阈值，可 `--no-bisection` 关闭） | 细化后重写结果仍须通过真实碰撞校验 |
| 诊断与历史配方（[`recipes.py`](file:///home/users/zsy/projects/budding_yeast_cell_cycle/budding_yeast_v2/data/systems/budding/recipes.py)） | `STATIC_RATIOS` | `budding_mass`（遗留 8 类救援模板）、`budding_mass_random(_dist)`（按 `P_bio_G` 与 `s5` 抽样）、`budding_twins`（配对对照 `mutant_aware` vs `mass`）、`budding_ko_mirror`（`KO` 改为小区间）、`budding_bams_ablation`（硬零 vs 弱化配对）、`budding_wt_blind`（QSS 账本分箱） | 各按自身诊断合同执行 | 见对应模块 | 均不作为当前主主动采样基准的默认候选池规则 |

---

## A.7 真实突变体防泄漏校验、碰撞救援与数值验收

1. **双层碰撞判据（[`real_mutants.py`](file:///home/users/zsy/projects/budding_yeast_cell_cycle/budding_yeast_v2/data/systems/budding/real_mutants.py)）**：每个合成候选构造 **179** 维 `effective_inputs` 向量（138 个默认/ODE 参数 + 39 维真实初态 `y0` + 事件复位值 `reset_bub2` + 时序诱导标志 `is_mutant_104`），并与 126 个真实突变体逐一比对，满足以下**任一**条件即判定为碰撞并拒收/救援：
   - **float64 数值容差匹配**：全部 179 维均满足 $|x_j - r_j| \le 10^{-8} + 10^{-5} |r_j|$；
   - **float32 模型可见输入键碰撞**：将 `PARAM_KEYS`（141 维）与 `y0`（39 维）拼为 180 维 `<f4`（归一化 `-0.0` → `+0.0`）后计算 SHA-256，与任一真实样本一致。
2. **固定模块与环境的碰撞救援（[`samplers/rescue.py`](file:///home/users/zsy/projects/budding_yeast_cell_cycle/budding_yeast_v2/data/systems/budding/samplers/rescue.py)）**：在常规采样路径中，一旦碰撞则启动最多 **30** 次 `rescue_budding()`（不修改模块集合、不修改 `mdt`、不扰动其余基因剂量）：
   - **70% 分支（KO 弱化）**：从候选的 `KO` 模块中选一个支持 `{DAmP, ts, pLOF}` 的模块，清空其完整 `TOUCH` 足迹后按弱化模式重赋强度；
   - **30% 分支（或无可用弱化时的回退）**：在非 `MDT` 模块上重抽原模式强度或替换为同一模块另一兼容模式；
   - 若 30 次均无法消除碰撞（或 `offline_pool` 的 `lhs` 臂发生碰撞），则丢弃该候选并在同一层 $L$ 重新抽样。
3. **数值求解与验收标准（[`simulation.py`](file:///home/users/zsy/projects/budding_yeast_cell_cycle/budding_yeast_v2/data/systems/budding/simulation.py)、[`solver_policy.py`](file:///home/users/zsy/projects/budding_yeast_cell_cycle/budding_yeast_v2/data/systems/budding/solver_policy.py)）**：采用 `scipy.integrate.solve_ivp(..., method='BDF')`，初试容差 `rtol=1e-8, atol=1e-10`，触发重算阈值时以 `rtol=1e-10, atol=1e-12` 重试（单次限时 5 s，最多 300 次事件段）。仅拒绝求解失败、超时、未完整到达 $210\,\text{min}$、非有限值（含转 `float32` 溢出）或 `TEM1` 总量越界（超出 `max(0.01, 0.01·|Tem1T|)`) 的轨迹；**有限负值**与 **Inviable / Pattern_C** 轨迹均保留入库，失败槽位由外层在 $30 \times N$ 尝试预算内补齐。
4. **落盘格式**：轨迹存为 `float32` `(N, 39, 500)`，参数存为 `float64` `(N, 141)`，同时附带 `y_init`、`overrides_json`、`labels`（活力判据，[`phenotypes.py`](file:///home/users/zsy/projects/budding_yeast_cell_cycle/budding_yeast_v2/data/systems/budding/phenotypes.py)）、`pattern_labels`（`Pattern_A/B/C`）与有限窗分组 `pattern_group_ids`（`P1`–`P5b`，[`pattern_groups.py`](file:///home/users/zsy/projects/budding_yeast_cell_cycle/budding_yeast_v2/data/systems/budding/pattern_groups.py)）。

---

## A.8 代码实现与历史注释/旧文档差异勘误

为避免审稿或复现时受到历史说明误导，以下为核验源码后确认的现行差异：

1. **旧版 walkthrough 已过时**：[`BUDDING_RANDOM_WALKTHROUGH.md`](file:///home/users/zsy/projects/budding_yeast_cell_cycle/budding_yeast_v2/docs/shared/BUDDING_RANDOM_WALKTHROUGH.md) 仍记载 27 个模块、`L1–L4` 各 25,000、`GAL-CLB2` 上限 `1.50`、`MC` 统一 `2..30`、`CLB2-db` 线性均匀 `[0.02125, 0.170]`、`TEM1/ESP1-ts` 下界 `0.0005`、`NET1-ts` 下界 `0.0125`、`rtol=1e-4` 及过滤 `max(MASS)>10`；现行代码已全部更新为本附录 **A.1–A.7** 所列设定。
2. **模块图边数与代码注释**：[`samplers/mass.py`](file:///home/users/zsy/projects/budding_yeast_cell_cycle/budding_yeast_v2/data/systems/budding/samplers/mass.py) 的文档字符串仍写为 “36-edge module graph” 及 “MC integer support {2..50}”，但因 `PPX`/`SBF_MBF`/`Mcm1` 已停用，现行激活边数为 **33**，`MC` 上限为按基因区分的 `MC_MAX`（最高 `CDC20=30`）。
3. **`sample_mass_random(_dist)` 的内联复合逻辑**：[`samplers/random.py`](file:///home/users/zsy/projects/budding_yeast_cell_cycle/budding_yeast_v2/data/systems/budding/samplers/random.py) 中的这两个历史函数仍含对 `['CLB2','CLB5','PDS1','SIC1','CDH1']` 尝试叠加 `db/PM/CA` 的分支，但外层 `valid_candidate()` 会依据 `COMPOSITE_REAL_EVIDENCE` 拦截所有非 `GAL-OE+db` 白名单的同基因复合组合。
4. **`CLB2` `s5` 权重和**：`BINDING_GROUPS['G3']['modes']` 原始权重之和为 `1.045`，仅在 `s5` 臂使用并在采样前归一化。
5. **`CDC14[ts]` 分支随机性与 `quantiles.py`**：[`distributions/quantiles.py`](file:///home/users/zsy/projects/budding_yeast_cell_cycle/budding_yeast_v2/data/systems/budding/distributions/quantiles.py) 注释提到非 `exact_zero` 兼容路径；在 `mutant_aware` 下，`EXACT_ZERO_TARGETS` 的 8 个对均强制返回 `0.0`，而 `CDC14[ts]` 仍保留 50% 双分支（分支 1 另抽 `U(0, 0.01)`）。
