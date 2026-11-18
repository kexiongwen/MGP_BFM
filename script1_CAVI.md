# Demo1 CAVI 50 次重复实验计划

## 1. 目标

新增脚本 `experiment/run_demo1_cavi.py`，使用项目根目录 `random_seeds.txt` 中的 50 个随机种子重复运行 `examples/demo1.ipynb` 的模拟实验。每次仅使用当前项目的 `mgp.CaviMGP` 拟合模型，最终汇报以下四项指标在 50 次实验中的平均值和样本标准差：

1. FDR（false discovery rate）
2. FNDR（false non-discovery rate）
3. 激活的因子数
4. 协方差估计的 Frobenius norm 误差

不修改 `examples/demo1.ipynb` 或 `mgp` 源码。

## 2. 数据生成

- 按文件顺序读取 `random_seeds.txt` 中的 50 个种子，验证种子数量恰好为 50、全部唯一，且均为区间 $[0,2^{32}-1]$ 内的整数。
- 固定 demo1 的模拟设定：$n=100$、$p=1956$、真实因子数 $r=5$。
- 按 demo1 构造块状真实载荷矩阵 $B_0\in\mathbb{R}^{1956\times5}$：第 $k$ 列在从第 $364(k-1)$ 行开始的 500 个连续位置上取 1，其余位置取 0。这里的起始行使用 notebook 的零基索引约定，即 Python 代码为 `B_0[364 * j:364 * j + 500, j] = 1.0`，其中 `j = 0, ..., 4`。
- 固定真实协方差矩阵 $\Sigma_0=B_0B_0^\top+I_p$。
- 每次使用 `np.random.RandomState(seed)` 创建独立的随机数生成器，并通过 `rng.multivariate_normal(np.zeros(p), Sigma_0, n)` 生成数据矩阵 $X$，与 notebook 使用的 NumPy 随机数机制保持一致。
- CAVI 的 PPCA 初始化和坐标更新均为确定性过程，因此种子仅用于生成数据。

## 3. CAVI 设置

每次运行采用与 demo1 一致的配置：

```python
vi = CaviMGP(
    K=50,
    nu=3.0,
    a1=2.1,
    a2=3.1,
    a_sigma=1.0,
    b_sigma=1.0,
    center=True,
    standardize=False,
    precision="float64",
    max_iter=1000,
    tol=1e-1,
    verbose=False,
).fit(X)
```

50 次实验按种子文件顺序依次运行，不运行 Gibbs，也不进行 RSP 对齐。每次保存 `converged_`、`stop_reason_`、`n_iter_`、`compile_sec_`、`runtime_sec_` 和实际墙钟运行时间，以便诊断异常；其中 `runtime_sec_` 不包含 ahead-of-time 编译时间。

## 4. 指标定义

### 4.1 FDR 和 FNDR

使用 `vi.Sigma_mean_` 估计协方差稀疏结构，阈值设为 `1e-2`：

- 非对角元素满足 $|\widehat\Sigma_{ij}|<10^{-2}$ 时估计为零；等于阈值时仍视为非零。
- 真实零元素由 `Sigma_true == 0.0` 确定。
- 仅统计排除对角线的上三角元素，避免对称元素重复计数。
- 将非零元素视为发现，得到 TP、FP、FN 和 TN。

计算：

$$
\mathrm{FDR}=\frac{FP}{TP+FP},
\qquad
\mathrm{FNDR}=\frac{FN}{FN+TN}.
$$

直接调用现有接口，保持与包内实现完全一致：

```python
metrics = vi.covariance_sparsity_metrics(
    Sigma_true,
    threshold=1e-2,
    include_diagonal=False,
)
```

逐次结果同时保存 `tp`、`fp`、`fn` 和 `tn`，以便后续核算其他指标。若某项比率的分母为零，则保留包内返回的 NaN，并明确报告，不将其当作 0 或从实验中静默删除。

### 4.2 激活的因子数

采用 CAVI 的 95% 边际高斯可信区间规则：

```python
n_active = vi.n_factors(
    method="credible",
    level=0.95,
    use_aligned=False,
)
```

至少一个载荷元素的可信区间排除零时，该因子列被计为激活。主结果使用原始变分参数 `mu_` 和 `V_`，不使用 RSP 对齐后的载荷。

### 4.3 Frobenius norm 误差

使用变分后验均值协方差的绝对 Frobenius 误差：

```python
frobenius_error = np.linalg.norm(
    vi.Sigma_mean_ - Sigma_true,
    ord="fro",
)
```

即 $\|\texttt{vi.Sigma\_mean\_}-\Sigma_0\|_F$。该指标使用绝对误差，不除以 $\|\Sigma_0\|_F$，也不使用 plug-in 的 `vi.Sigma_` 替代。

## 5. 汇总方式

- 对四项指标的 50 个逐次结果分别计算算术平均值。
- 标准差采用样本标准差，即 `np.std(..., ddof=1)`；不使用均值标准误。
- 激活因子数直接对 50 个整数计数求均值和样本标准差。
- 只有 50 次实验全部成功，且用于汇总的四项指标均为有限值时，才生成完整实验汇总；若有失败、缺失或非有限指标，明确报告，不将不足 50 次的结果标记为完整实验。
- 中断后继续时，按种子核对已有结果；已成功且配置一致的记录可复用，失败或记录不完整的种子需要重新运行，不能仅凭行号判断完成状态。

## 6. 输出文件

- `experiment/results/demo1_cavi_runs.csv`：每个种子一行，包含种子、FDR、FNDR、激活因子数、Frobenius norm 误差、TP、FP、FN、TN，以及收敛状态、停止原因、迭代次数、编译时间、循环时间、墙钟时间和失败信息。
- `experiment/results/demo1_cavi_summary.csv`：四项指标的 `mean` 和 `std`，仅在 50 次实验全部成功且结果有效时生成。

终端打印逐次进度和最终汇总表。每次完成后保存逐次进度，以支持中断后继续；汇总时必须重新从逐次 CSV 读取并核对种子集合，避免把旧配置或残缺结果纳入本次实验。

## 7. 验证

1. 先用第一个种子按完整参数运行一次，检查 $X$ 的形状为 `(100, 1956)`、`vi.Sigma_mean_` 的形状为 `(1956, 1956)`，并检查模型输出、指标计算和 CSV 文件格式。
2. 正式运行后核对结果包含恰好 50 个唯一种子，顺序与 `random_seeds.txt` 一致，且所有用于汇总的指标均为有限值。
3. 从逐次 CSV 独立重算四项指标的均值和样本标准差，并与汇总文件核对。
4. 检查随机种子、CAVI 参数、数据中心化与标准化设置、工作精度、指标阈值和因子计数规则均被完整记录，确保实验可复现。
