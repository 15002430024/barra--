# Barra 多因子风险模型 — 日度增量管线架构方案 v1

> 日期: 2026-04-09
> 状态: 方案设计，待确认后进入实现

---

## 1. 项目目标

构建一个可日度增量运行的 Barra 风格截面多因子回归系统：

- **每日收盘后**：增量拉取行情 → 计算因子暴露 → 跑截面回归 → 持久化风格收益率 λ、残差 ε、诊断统计量
- **随时可视化**：运行画图模块，观察因子收益率时序、R²、t 值等，辅助因子筛选和模型调整
- **改了因子公式**：删 outputs/ 目录，重跑 pipeline 即可，不需要 batch 回填机制

---

## 2. 目录结构

```
barra/
├── config.py                        # 全局参数（唯一配置入口）
│
├── data/
│   ├── loader.py                    # SQL Server 数据拉取（初始化 + 增量）
│   └── cache/                       # 本地 parquet 缓存
│       ├── market_daily.parquet     #   全历史行情宽表
│       ├── csi300.parquet           #   成分股布尔宽表（每个指数一个文件）
│       ├── csi500.parquet
│       ├── csi1000.parquet
│       ├── csi2000.parquet
│       └── meta.json                #   缓存元信息 {"last_date": "2026-04-09"}
│
├── factors/
│   ├── common.py                    # 公共函数：zscore_winsorize、半衰期权重
│   ├── short_mom.py                 # ShortMom
│   ├── long_mom.py                  # LongMom
│   ├── size.py                      # Size (ln MVAFloat)
│   ├── vol.py                       # Vol (半衰期加权标准差)
│   ├── close_price.py               # ClosePrice (ln)
│   ├── beta.py                      # Beta + 副产品 HSIGMA, HALPHA
│   ├── updn_beta.py                 # UpBeta, DnBeta
│   └── nlsize.py                    # NLSIZE (依赖 Size 标准化输出)
│
├── regression/
│   └── cross_sectional.py           # 单日 WLS 截面回归
│
├── plotting/
│   ├── factor_returns.py            # 因子收益率时序图、累积收益曲线
│   ├── diagnostics.py               # R²、t 值时序图、Newey-West 汇总
│   ├── correlation.py               # 因子截面相关性时序、自相关性
│   └── residuals.py                 # 残差分布、分组检验
│
├── pipeline.py                      # 主入口：每日运行的编排脚本
│
└── outputs/                         # 持久化结果
    ├── factor_returns.csv           #   (日期 × 因子) 风格收益率 λ
    ├── diagnostics.csv              #   (日期) R², n_stocks, 各因子 t 值
    ├── residuals/                   #   残差按年分文件
    │   ├── residuals_2016.csv
    │   ├── ...
    │   └── residuals_2026.csv
    ├── factor_exposures/            #   标准化后因子暴露，按年分文件
    │   ├── exposures_2016.csv
    │   └── ...
    └── plots/                       #   画图输出目录
        └── ...
```

---

## 3. 模块详细设计

### 3.1 `config.py` — 全局参数

所有模块从此文件读取参数，不允许在其他文件中硬编码数字。

```
# ── 数据库 (两台服务器) ──
QUANT_DB_HOST = "192.168.190.136"
QUANT_DB_USER = ...
QUANT_DB_PASS = ...
QUANT_DB_NAME = "Quant"

JYDB_HOST = "192.168.163.10"
JYDB_USER = ...
JYDB_PASS = ...
JYDB_NAME = "JYDB"

# ── 路径 ──
CACHE_DIR  = "data/cache/"
OUTPUT_DIR = "outputs/"
PLOT_DIR   = "outputs/plots/"

# ── 票池 ──
# 基础过滤: ListedState in (1,5), TradeStatus==1, IPODays>=120,
#           SwingStatus==1, is_st==False (SecuAbbr 含 "ST" 判定)
# CSI3800 = 基础过滤 ∩ (CSI300 ∪ CSI500 ∪ CSI1000 ∪ CSI2000)
NLSIZE_MIN_IPO_DAYS = 120

# ── 因子参数 ──
SHORTMOM_WINDOW    = 21       # 短动量: P(t)/P(t-21) - 1
LONGMOM_WINDOW     = 242      # 长动量: P(t-21)/P(t-242) - 1
LONGMOM_SKIP       = 21
VOL_WINDOW         = 242      # Vol: 242个收益率 (含当日)
VOL_HALFLIFE       = 66       # 半衰期66天
VOL_MIN_COVERAGE   = 0.8      # 有效权重覆盖率 < 80% 标 NaN
VOL_ANNUALIZE      = 242      # 年化因子: ×√242
BETA_WINDOW        = 242      # Beta: 242天 OLS
UPDN_BETA_WINDOW   = 242      # UpBeta/DnBeta v1: 固定242天窗口, R_m>mean(R_m)分界
UPDN_BETA_MIN_SAMPLES = 30    # 每只股票每个regime最低有效样本数

# ── 标准化 ──
ZSCORE_CLIP = 3.0             # z-score → clip ±3σ → 再 z-score

# ── 回归 ──
# OLS 截面回归 (无权重, 与 notebook 一致)
# 因子暴露: t-2 日
# 收益率: t 日
NW_LAGS = 12                  # Newey-West 滞后阶数 (Bartlett kernel)

# ── 当前因子列表（决定回归用哪些因子及顺序）──
FACTOR_LIST = [
    "ShortMom", "LongMom", "Size", "Vol", "ClosePrice",
    "UpBeta", "DnBeta", "NLSIZE"
]
```

---

### 3.2 `data/loader.py` — 数据层

**职责**: 管理本地 parquet 行情缓存，支持初始化和增量追加。

#### 对外接口

| 函数 | 说明 |
|------|------|
| `init_cache(start_date: str)` | 首次运行。从 SQL Server 拉 `start_date` 至今的全量行情和成分股数据，写入 parquet，创建 meta.json |
| `update_cache() -> str` | 增量更新。读 meta.json 的 last_date，拉 last_date+1 至今的增量数据，append 到 parquet，返回新增的最后日期 |
| `load_cache() -> dict` | 读取本地 parquet 缓存，返回各宽表 DataFrame 的字典 |

#### 缓存数据结构

**market_daily.parquet** — 全历史行情宽表:

```
index    = TradingDay (DatetimeIndex, 按日排序)
columns  = 多层: (field, InnerCode)
fields   = ClosePrice, AdjFactor, MVAFloat, LogRet,
           TradeStatus, IPODays, SwingStatus, IsST, ListedState
```

**csiXXX.parquet** — 每个指数的成分股布尔宽表:

```
index    = TradingDay
columns  = InnerCode
values   = bool (该日是否为成分股)
```

#### 增量校验规则

- 新增行数 > 0，否则报错（"数据尚未入库"）
- 新数据日期 > meta.json 中 last_date，否则报错（"日期不连续"）
- 无重复日期

#### 数据来源 SQL 表

| 用途 | 库/表 | 关键字段 |
|------|-------|----------|
| 行情 | `Quant.Factor.MarketInfoNew` (192.168.190.136) | InnerCode, TradingDay, ClosePrice, AdjFactor, MVAFloat, TradeStatus, IpoDateCount, SwingStatus |
| ST判定 | `JYDB.dbo.SecuMain` + 逐日 SecuAbbr (192.168.163.10) | SecuAbbr 含 "ST" → is_st=True |
| ListedState | `JYDB.dbo.SecuMain` (192.168.163.10) | ListedState: 1=上市, 5=退市(保留), 9=未上市(剔除) |
| 成分股 | `JYDB.dbo.LC_IndexComponent` (192.168.163.10) | IndexInnerCode, SecuInnerCode, InDate, OutDate |
| 指数ID | `JYDB.dbo.LC_IndexBasicInfo` (192.168.163.10) | IndexCode → InnerCode 映射 |
| 证券ID | `JYDB.dbo.SecuMain` (192.168.163.10) | InnerCode ↔ SecuCode 映射 |

#### 初始化起始日期

因子最长回溯窗口为 Beta/Vol/UpDnBeta 的 242 天。如果回归要从 2016-01-01 开始，行情缓存需要从 **2014-01-01** 左右开始（留足余量）。

---

### 3.3 `factors/common.py` — 公共函数

```python
def zscore_winsorize(x: np.ndarray) -> np.ndarray:
    """
    全市场标准化: z-score → clip ±3σ → 再 z-score。
    输入: (N,) 数组，含 NaN。
    输出: (N,) 标准化后数组，原 NaN 位置保持 NaN。
    """

def halflife_weights(n: int, halflife: int) -> np.ndarray:
    """
    构造半衰期指数衰减权重数组。
    wt[k] = 0.5^(k/halflife), k=0 为最近一天。
    输出: (n,) 权重数组，未归一化。
    """

def market_return(log_ret: np.ndarray, mva_float: np.ndarray) -> float:
    """
    计算单日全市场 MVAFloat 加权收益率。
    输入: log_ret (N,), mva_float (N,)，均可含 NaN。
    输出: 标量 R_m。
    两者同时非 NaN 的股票参与计算。
    """
```

---

### 3.4 `factors/*.py` — 因子计算层

#### 统一接口

每个因子文件暴露一个 `compute` 函数:

```python
def compute(date_idx: int, cache: dict, **kwargs) -> np.ndarray:
    """
    计算单日因子原始值（未标准化）。

    Args:
        date_idx: 该交易日在行情宽表中的行索引
        cache:    数据缓存字典，包含各宽表的 numpy 数组
        **kwargs: 因子特有参数（如 beta.py 需要 rm_series）

    Returns:
        np.ndarray, shape (N,), 全市场因子值，缺值为 NaN
    """
```

#### 各因子的数据需求

| 因子 | 文件 | 需要的数据 | 回溯深度 | 输出 |
|------|------|-----------|---------|------|
| ShortMom | `short_mom.py` | AdjPrice | 21天 | 1个: ShortMom |
| LongMom | `long_mom.py` | AdjPrice | 242天 | 1个: LongMom |
| Size | `size.py` | MVAFloat | 当日 | 1个: Size (ln MVAFloat) |
| Vol | `vol.py` | LogRet | 242天 | 1个: Vol |
| ClosePrice | `close_price.py` | ClosePrice | 当日 | 1个: ClosePrice (ln) |
| Beta | `beta.py` | LogRet, R_m序列 | 242天 | 3个: Beta, HSIGMA, HALPHA |
| UpBeta/DnBeta | `updn_beta.py` | LogRet, R_m序列 | 242天固定窗口, R_m>mean分界 | 2个: UpBeta, DnBeta |
| NLSIZE | `nlsize.py` | Size标准化值, 票池mask | 当日截面 | 1个: NLSIZE |

#### 标准化策略

| 范围 | 适用因子 | 执行位置 |
|------|---------|---------|
| 全市场 zscore_winsorize | ShortMom, LongMom, Size, Vol, ClosePrice, Beta, UpBeta, DnBeta | pipeline.py 统一调用 |
| 3800 子集 mean/std（不 clip） | NLSIZE | nlsize.py 内部处理 |

**NLSIZE 特殊流程**:
1. 接收已标准化的 Size 向量（全市场口径）
2. 在 CSI3800 子集内 OLS 拟合: Size³ ~ α + β·Size
3. 用拟合系数对全市场计算残差
4. 用 CSI3800 子集的 mean/std 做标准化（不 clip，保持正交性）

**Size 预标准化顺序**: Size 必须先于 NLSIZE 完成标准化。pipeline 中显式控制:
1. 先算 Size 原始值 → 全市场 zscore_winsorize → 得到标准化 Size
2. 再把标准化 Size 传给 nlsize.compute()

---

### 3.5 `regression/cross_sectional.py` — 回归层

#### 接口

```python
def run_ols(y, X, factor_names):
    """
    单日 OLS 截面回归 (无权重, 与 notebook 一致)。

    Args:
        y:            (n,) 收益率，CSI3800 子集，已剔除 NaN 行
        X:            (n, k) 因子暴露矩阵，不含截距列（函数内部添加）
        factor_names: [str, ...] 长度 k，不含 intercept

    Returns:
        dict:
            "lambdas":    {"intercept": float, "ShortMom": float, ...}
            "t_stats":    {"intercept": float, "ShortMom": float, ...}  # 截面 t 值
            "r_squared":  float
            "n_stocks":   int
            "residuals":  pd.Series  # index=InnerCode, values=残差 ε
    """
```

#### OLS 实现要点

- 内部添加截距列: `X_c = [ones | X]`
- `β = (X_c'X_c)^{-1} X_c'y`
- R² 基于残差平方和 / 总平方和
- 截面 t 值: 基于 OLS 标准误（单日截面的 t 值，非 Newey-West）

#### Newey-West 在哪里算

Newey-West t 统计量是**跨时间序列**的汇总:
- 输入: factor_returns.csv 中的 λ 时序
- 计算: Fama-MacBeth 均值 / Newey-West HAC 标准误
- 位置: `plotting/diagnostics.py` 中计算并展示（因为它是诊断统计量，不是逐日输出）

---

### 3.6 `pipeline.py` — 编排层

这是每天运行的主脚本，也是整个系统的核心控制流。

#### 命令行接口

```bash
# 首次初始化（拉全量行情 + 跑全历史回归）
python pipeline.py --init --start 2013-06-01

# 日常增量（每天收盘后运行）
python pipeline.py

# 指定画图
python pipeline.py --plot
```

#### 每日执行流程

```
pipeline.py 执行流程:

Step 1: 数据更新
    └── loader.update_cache()
    └── 校验: 增量数据是否到位

Step 2: 确定待计算日期
    └── 读 factor_returns.csv 最后一行日期 → last_computed
    └── 读 cache 最新日期 → latest_available
    └── new_dates = tradingdays[last_computed+1 : latest_available]
    └── 如果 new_dates 为空 → 打印 "已是最新" 退出

Step 3: 逐日计算 (for date in new_dates)

    3a. 计算市场收益率 R_m (当日)
        └── common.market_return(log_ret[t], mva_float[t])

    3b. 计算各因子原始值
        └── short_mom.compute(t, cache)  → (N,)
        └── long_mom.compute(t, cache)   → (N,)
        └── size.compute(t, cache)       → (N,)
        └── vol.compute(t, cache)        → (N,)
        └── close_price.compute(t, cache)→ (N,)
        └── beta.compute(t, cache, rm_series=...)
                → (N,) Beta, (N,) HSIGMA, (N,) HALPHA
        └── updn_beta.compute(t, cache, rm_series=...)
                → (N,) UpBeta, (N,) DnBeta

    3c. 全市场标准化
        └── Size 先标准化: zscore_winsorize(raw_size)
        └── 其他因子: zscore_winsorize(raw_xxx) 各自独立
        └── NLSIZE: nlsize.compute(t, standardized_size, csi3800_mask)
        └── 汇总为 exposure_matrix (N, K)

    3d. 构建回归输入 (时间对齐: 因子取 t-2, 收益率取 t)
        └── X = exposure_matrix[t-2] 的 CSI3800 子集
        └── y = log_ret[t] 的 CSI3800 子集
        └── 剔除 y 或 X 任一列为 NaN 的行 (不填 0)
        └── 校验: n_stocks > len(FACTOR_LIST) + 1，否则报错退出

    3e. 跑 OLS 回归
        └── cross_sectional.run_ols(y, X, FACTOR_LIST)

    3f. 追加结果到 CSV
        └── factor_returns.csv:  追加 1 行 (date, intercept, λ_1, λ_2, ...)
        └── diagnostics.csv:     追加 1 行 (date, R², n_stocks, t_1, t_2, ...)
        └── residuals/{year}.csv: 追加 n_stocks 行 (date, InnerCode, epsilon)
        └── factor_exposures/{year}.csv: 追加 (可选)

Step 4: 打印当日摘要
    └── "2026-04-09: R²=14.3%, n=1823, ShortMom λ=-0.0005 (t=-2.3), ..."
```

#### 幂等性保证

- 每次写入前检查: 如果 factor_returns.csv 最后一行日期 >= 当前要写的日期 → 跳过该日
- 不做 "覆盖写入"，只做 "追加新行"
- 如果中途崩溃（比如写了 factor_returns 但没写 residuals），下次重跑会发现日期不一致 → 报错，由人工决定是删除不完整的行还是补写

#### 因子暴露的时间对齐

```
日期轴:     ... t-2       t-1       t
因子暴露:   X_{t-2}                        ← 用这个
收益率:                              r_t   ← 用这个
```

pipeline 中的循环变量 `t` 指的是**收益率日期**。因子暴露和权重从 `t-2` 日读取。

---

### 3.7 `plotting/` — 画图模块

**设计原则**: 只读 `outputs/` 目录中的 CSV 文件，不做任何因子计算或回归。每个文件对应一类图表，均可独立运行。

#### 3.7.1 `plotting/factor_returns.py` — 因子收益率

**数据源**: `outputs/factor_returns.csv`

| 图表 | 说明 |
|------|------|
| 各因子 λ 时序图 | 每个因子一条线，观察方向性和波动 |
| 累积因子收益率 | cumsum(λ)，观察因子的长期表现趋势 |
| 因子收益率滚动均值 | 20日/60日滚动均值，平滑噪声看趋势 |
| 因子收益率分布直方图 | 每个因子的 λ 分布，检查是否对称 |

**用途**: 带教要求观察 "Size、ShortMom 等的收益率是什么样的"。

#### 3.7.2 `plotting/diagnostics.py` — 回归诊断

**数据源**: `outputs/diagnostics.csv` + `outputs/factor_returns.csv`

| 图表 | 说明 |
|------|------|
| R² 时序图 | 每日截面 R²，观察模型解释力的时变特征 |
| R² 滚动均值 | 20日/60日滚动均值 |
| 各因子 \|t\| 时序图 | 截面 t 值绝对值，1.96 参考线 |
| mean(\|t\|) 汇总表 | 每个因子的 mean(\|t_cs\|)，带教主选标准 |
| Newey-West 汇总表 | FM t-stat with NW HAC correction，辅助诊断 |
| 样本量 n_stocks 时序 | 监控票池覆盖率变化 |

#### 3.7.3 `plotting/correlation.py` — 因子相关性

**数据源**: `outputs/factor_exposures/{year}.csv`

| 图表 | 说明 |
|------|------|
| 成对因子截面相关性时序 | 每对因子每天的截面 Pearson 相关系数 |
| 因子自相关性时序 | t 日 vs t-1 日同因子的截面 Spearman rank corr |
| 相关性热力图 | 全时段平均截面相关性矩阵 |

**用途**: 检查因子间共线性是否在可接受范围 (<0.7)，监控因子暴露的日间稳定性。

#### 3.7.4 `plotting/residuals.py` — 残差诊断

**数据源**: `outputs/residuals/{year}.csv`

| 图表 | 说明 |
|------|------|
| 残差截面分布（选定日期） | 直方图 + Q-Q plot |
| 残差偏度/峰度时序 | 监控 A 股结构性厚尾 |
| 残差按分组的箱线图 | ST / 次新 / 正常股分组对比 |

#### 画图模块调用方式

```bash
# 画全部图
python pipeline.py --plot

# 或者单独调用某个模块
python -m plotting.factor_returns
python -m plotting.diagnostics
python -m plotting.correlation
python -m plotting.residuals
```

每个模块的 `__main__` 块:
1. 读取对应的 CSV
2. 生成图表
3. 保存到 `outputs/plots/` 目录
4. 同时 `plt.show()` 交互查看

---

## 4. 输出文件格式

### 4.1 `factor_returns.csv`

```csv
date,intercept,ShortMom,LongMom,Size,Vol,ClosePrice,Beta
2016-01-04,0.00123,-0.00045,0.00012,0.00089,-0.00034,0.00056,0.00078
2016-01-05,...
```

- 每行 1 个交易日
- 每列 1 个因子的风格收益率 λ
- 追加写入: 每天在文件末尾加 1 行

### 4.2 `diagnostics.csv`

```csv
date,r_squared,n_stocks,t_intercept,t_ShortMom,t_LongMom,t_Size,t_Vol,t_ClosePrice,t_Beta
2016-01-04,0.143,1823,1.23,-2.31,0.89,3.45,-1.67,2.01,1.56
```

- 每行 1 个交易日
- t_xxx: 当日截面 t 值（非 Newey-West）

### 4.3 `residuals/{year}.csv`

```csv
date,InnerCode,epsilon
2016-01-04,1,0.00234
2016-01-04,2,-0.00156
2016-01-04,5,0.00089
```

- 长表格式: 每行 1 个 (date, stock) 对
- 按年分文件，每天追加当天所有回归内股票的残差
- 典型大小: 每年约 1800 股 × 242 天 ≈ 43 万行

### 4.4 `factor_exposures/{year}.csv`（可选）

```csv
date,InnerCode,ShortMom,LongMom,Size,Vol,ClosePrice,Beta,NLSIZE
2016-01-04,1,-0.23,1.45,0.67,-0.89,0.12,1.34,-0.56
```

- 标准化后的全市场因子暴露
- 用于画图模块计算截面相关性和自相关性
- 如果磁盘空间有限，可以只保留 CSI3800 子集

---

## 5. 数据流全景

```
SQL Server (192.168.163.10)
    │
    │  init_cache() 或 update_cache()
    ▼
data/cache/*.parquet              ← 全历史行情 + 成分股布尔表
    │
    │  pipeline.py 逐日循环
    │
    ├── factors/*.compute(t)      ← 读回溯窗口，输出 (N,) 原始因子值
    │       │
    │       ▼
    │   common.zscore_winsorize() ← 全市场标准化 (NLSIZE 内部特殊处理)
    │       │
    │       ▼
    │   exposure_matrix (N, K)    ← 标准化后因子暴露
    │       │
    │       ├── CSI3800 子集 ──→ regression/run_wls()
    │       │                         │
    │       │                         ├── λ  → factor_returns.csv  (追加)
    │       │                         ├── ε  → residuals/{year}.csv (追加)
    │       │                         └── R², t → diagnostics.csv   (追加)
    │       │
    │       └── 全市场 ──→ factor_exposures/{year}.csv (追加, 可选)
    │
    ▼
outputs/                          ← 所有持久化结果
    │
    │  plotting/*.py (只读)
    ▼
outputs/plots/                    ← PNG/PDF 图表
```

---

## 6. 运行方式汇总

| 场景 | 命令 | 说明 |
|------|------|------|
| 首次初始化 | `python pipeline.py --init --start 2013-06-01` | 拉全量行情，跑 2016~今全历史回归 |
| 日常增量 | `python pipeline.py` | 增量拉行情，算最新 1 天 |
| 画图 | `python pipeline.py --plot` | 读 outputs/ 生成图表 |
| 改了因子公式 | `rm -rf outputs/ && python pipeline.py --init --start 2013-06-01` | 删结果重跑 |
| 加了新因子 | 同上：修改 config.FACTOR_LIST，删 outputs/ 重跑 | |

---

## 7. 从现有 notebook 的迁移映射

| 现有 notebook 部分 | 迁移目标 | 改动要点 |
|---|---|---|
| Cell 1 (imports) | 各模块自行 import | — |
| Cell 2 (RUN_ID / RUN_DIR) | `config.py` | 不再需要 RUN_ID 概念，outputs/ 只有一套 |
| Cell 4 (行情加载 + parquet 缓存) | `data/loader.py` | 加增量追加逻辑 |
| Cell 7-8 (成分股加载 + 布尔宽表) | `data/loader.py` | |
| Cell 10 (权重数组构造) | `factors/common.py` | halflife_weights() |
| Cell 11 (因子计算大循环) | `factors/*.py` 各文件 | 拆成逐因子逐日接口 |
| Cell 11 中的 Size 预标准化 | `pipeline.py` step 3c | 显式控制 Size 先于 NLSIZE |
| Cell 11 中的 NLSIZE 构造 | `factors/nlsize.py` | |
| Cell 11 末尾的统一标准化 | `pipeline.py` step 3c | 循环调 zscore_winsorize |
| Cell 15 (测试区间定义) | `pipeline.py` step 2 | 自动确定待计算日期 |
| Cell 16 (因子截面相关性) | `plotting/correlation.py` | |
| Cell 17 (zscore_winsorize 函数) | `factors/common.py` | 直接搬 |
| Cell 18-19 (回归 + 诊断保存) | `regression/cross_sectional.py` + `pipeline.py` step 3e-3f | |
| Cell 21-48 (所有图表/诊断/实验) | `plotting/*.py` | 只读 CSV 画图 |
| 独立脚本 ShortMom2.py 等 | `factors/short_mom.py` 等 | 改接口签名为 compute(date_idx, cache) |

---

## 8. 关键设计约束

1. **Fail-Fast**: 任何数据缺失、回归不满秩、文件不一致 → 立即报错退出，不静默跳过
2. **不填 0 回归**: 因子暴露或收益率有 NaN → 该股票该日剔除，不参与回归
3. **标准化范围已锁定**: 全市场口径（NLSIZE 除外用 3800 口径），不再讨论
4. **因子暴露时间对齐 t-2**: pipeline 层负责，因子模块只管 "给我 date_idx 那天的值"
5. **市场收益率独立计算**: pipeline 层算好 R_m 传给 Beta/UpBeta/DnBeta，不在因子内重复算
6. **无 batch 回填**: 改了公式就删 outputs/ 重跑，不需要复杂的版本管理
