# Barra 增量管线 — 开发进度追踪

> 本文档由 AI Agent 自动维护

## 📋 项目概述

- **项目名称**: Barra 多因子风险模型日度增量管线
- **创建日期**: 2026-04-09
- **最后更新**: 2026-04-09
- **当前状态**: 开发中
- **当前进度**: P0+P1 全部完成, 待内网验证

---

## ✅ 已实现功能

### 模块 1: config.py — 全局配置

| 功能 | 状态 | 实现日期 | 说明 |
|------|------|----------|------|
| 双数据库连接配置 | ✅ 完成 | 2026-04-09 | Quant@190.136 + JYDB@163.10 |
| 因子参数 | ✅ 完成 | 2026-04-09 | 8因子模型, 所有窗口/阈值集中配置 |
| 票池定义 | ✅ 完成 | 2026-04-09 | 含 ListedState 过滤 |

### 模块 2: data/loader.py — 数据层

| 功能 | 状态 | 实现日期 | 说明 |
|------|------|----------|------|
| init_cache() | ✅ 完成 | 2026-04-09 | 全量拉取行情+成分股+ST+ListedState |
| update_cache() | ✅ 完成 | 2026-04-09 | 增量追加行情, 全量重拉成分/ST |
| load_cache() | ✅ 完成 | 2026-04-09 | 读parquet→pivot宽表→返回dict |
| CSI2000切换拼接 | ✅ 完成 | 2026-04-09 | 399303→932000 @2023-08-11 |
| ST判定(证券曾用名) | ✅ 完成 | 2026-04-09 | LC_ExgNameList → SecuAbbr含"ST" |

### 模块 3: factors/ — 因子计算

| 因子 | 状态 | 来源 | 接口 |
|------|------|------|------|
| ShortMom | ✅ 完成 | barra/factor/short_mom.py | compute(t, price_np) |
| LongMom | ✅ 完成 | barra/factor/long_mom.py | compute(t, price_np) |
| Size | ✅ 完成 | barra/factor/size.py | compute(t, mva_np) |
| Vol | ✅ 完成 | barra/factor/vol.py | compute(t, ret_np) |
| ClosePrice | ✅ 完成 | barra/factor/close_price.py | compute(t, close_np) |
| Beta/HSIGMA/HALPHA | ✅ 完成 | barra/factor/beta.py | compute(t, ret_np, mkt_ret_arr) |
| UpBeta/DnBeta v1 | ✅ 完成 | barra/factor/updn_beta.py | compute(t, ret_np, mkt_ret_arr) |
| NLSIZE | ✅ 完成 | barra/factor/nlsize.py | compute(t, size_std, csi3800_mask) |
| common.py | ✅ 完成 | notebook Cell 11/17 | zscore_winsorize, halflife_weights, market_return |

### 模块 4: regression/ — 回归层

| 功能 | 状态 | 实现日期 | 说明 |
|------|------|----------|------|
| run_ols() | ✅ 完成 | 2026-04-09 | 纯OLS(无权重), 返回λ/t/R²/残差 |
| newey_west_tstat() | ✅ 完成 | 2026-04-09 | Bartlett kernel, lag=12 |

### 模块 5: pipeline.py — 编排层

| 功能 | 状态 | 实现日期 | 说明 |
|------|------|----------|------|
| CLI接口 | ✅ 完成 | 2026-04-09 | --init/--start/--plot |
| 逐日编排 | ✅ 完成 | 2026-04-09 | 因子t-2→回归→追加CSV |
| 幂等性保证 | ✅ 完成 | 2026-04-09 | 基于last_computed跳过 |
| 增量追加输出 | ✅ 完成 | 2026-04-09 | factor_returns/diagnostics/residuals/exposures |

### 模块 6: plotting/ — 画图

| 功能 | 状态 | 实现日期 | 说明 |
|------|------|----------|------|
| factor_returns.py | ✅ 完成 | 2026-04-09 | lambda时序/累积收益/60日滚动均值/分布直方图 |
| diagnostics.py | ✅ 完成 | 2026-04-09 | R²时序/|t|时序/n_stocks/NW汇总表/mean|t|表 |
| correlation.py | ✅ 完成 | 2026-04-09 | 截面Pearson相关/Spearman自相关/汇总CSV |
| residuals.py | ✅ 完成 | 2026-04-09 | 偏度/超额峰度/JB拒绝率(60日滚动) |

---

## 🔌 接口定义

### 因子统一接口

```python
def compute(t: int, data_array: np.ndarray, **kwargs) -> np.ndarray:
    """各因子的计算接口, 返回 (N,) 数组"""
```

特殊: beta.compute() 返回三元组 (beta, hsigma, halpha); updn_beta.compute() 返回二元组 (up, dn)

### 回归接口

```python
def run_ols(y, X, factor_names) -> dict:
    """返回 lambdas, t_stats, r_squared, adj_r_squared, f_stat, n_stocks, residuals, coeffs"""
```

### 数据层接口

```python
def init_cache(start_date: str = None) -> None
def update_cache() -> str | None  # 返回新增最后日期
def load_cache() -> dict           # 返回14个key的字典
```

---

## 🔗 依赖关系

```
pipeline.py
  ├── data/loader.py (数据加载)
  │     └── config.py (DB连接/路径)
  ├── factors/*.py (因子计算)
  │     └── factors/common.py (标准化/权重)
  │           └── config.py (参数)
  └── regression/cross_sectional.py (OLS回归)
```

### 外部依赖

| 包名 | 用途 |
|------|------|
| pymssql | SQL Server 连接 |
| pandas | 数据处理 |
| numpy | 数值计算 |
| scipy | F分布 (回归诊断), JB检验, Spearman |
| matplotlib | - | 画图 (plotting模块) |

---

## ⚠️ 注意事项

### 重要约定

1. **ST数据来源**: 使用 JYDB.LC_ExgNameList 的 SecuAbbr 历史变更记录构建逐日ST状态。需在内网验证此表是否完整 (validate_st_source.py)。如果不可用, 需改用 notebook 原有的 st_ipo_data.parquet 方式。
2. **时间对齐 (与 notebook Cell 15 一致)**:
   - **因子暴露 (X)**: 取 t-2 日
   - **收益率 (y)**: 取 t 日
   - **universe_mask** (TradeStatus/IPO/Swing/ST): 取 **t 日** (收益率当日)
   - **CSI3800 成分**: 取 **t-2 日** (因子暴露日)
   - 即: `pool_mask = universe_mask(t) & csi3800_membership(t-2)`
3. **Size 必须先于 NLSIZE 标准化**: pipeline 中显式控制顺序。
4. **不填0回归**: NaN 行直接剔除, 不参与回归。n_valid < 50 跳过。
5. **CSI2000 切换日期**: 2023-08-11, 之前用399303, 之后用932000。
6. **NLSIZE 全市场取残差**: OLS 在 CSI3800 内拟合, 残差对通过基础过滤 (base_mask) 的全市场股票计算, 用 CSI3800 子集 mean/std 标准化。base_mask 要求 TradeStatus==1 等, 防止停牌股获得 NLSIZE 值。
7. **LinAlgError 处理**: 直接跳过当天, 计入 n_skip, 不用 pinv 回退。
8. **CSV 排序**: 所有输出 CSV 按日期降序 (最新在前)。
9. **test_alignment.py 验证范围**: 仅验证"同输入下计算逻辑一致", 不覆盖 loader.py 的 DB 取数口径。DB 取数需内网单独验证 (validate_st_source.py 等)。

### 已知问题

1. **pipeline.py 性能**: 当前逐日重算 t-2 因子值, 未做缓存。全历史 ~2500天 耗时约 290s。
2. **参考数据版本**: `runs/20260408_1720/` 用的是旧版 NLSIZE (只赋值 CSI3800), 与当前 Cell 11 代码 (全市场取残差 valid_full=~isnan(s)) 不一致。**不可用作对齐基准**。正确基准是 `runs/20260409_8factor_oos/` (当前代码产出)。
3. **ST 数据**: loader.py 优先用 st_daily.parquet (notebook 格式), 增量日期补充 market_df SecuAbbr。JYDB.LC_ExgNameList 表不存在, 已废弃。

---

## 📜 变更日志

### 2026-04-09 — v1.3 全量对齐验证通过

**验证结果 (2430天 × 8因子, 与 notebook runs/20260408_1720/ 对比):**
- λ max diff: 1e-16 (机器精度)
- R² max diff: 9.89e-17
- t max diff: 7.11e-15
- 全部通过

**修复 (对齐过程中发现的问题):**
- **回归样本池口径**: universe_mask 改用 t 日 TradeStatus/IPO/Swing/ST, CSI3800 成分用 t-2 日 (与 notebook Cell 15 一致)
- **NLSIZE valid_full**: 从 `~isnan(s)` 改为 `base_mask & ~isnan(s)`, 防止停牌/ST 股票获得 NLSIZE 外推值
- **LinAlgError**: 删除 pinv 回退, 改为跳过 + 计数 (与 notebook Cell 17 一致)
- **最低样本量**: `n_valid <= k+1` 改为 `n_valid < 50` (与 notebook 一致)
- **幂等性**: _get_last_computed_date 取 factor_returns + diagnostics 两文件最小日期
- **factor_exposures**: 保存 t-2 日暴露 (与回归输入一致)
- **CSV 排序**: 所有输出按日期降序 (最新在前)
- **--plot 入口**: 接入 4 个 plotting 模块
- **agent.md**: 修正时间对齐说明, 标注 test_alignment.py 验证范围

**新增:**
- scripts/test_alignment.py: 用 notebook parquet 构建 cache, 全量 2430 天对齐验证
- scripts/validate_st_source.py: 内网验证 LC_ExgNameList
- scripts/validate_numerical.py: 对比 pipeline 输出与参考值

---

### 2026-04-09 — v1.2 bug 修复 (已合并到 v1.3)

(见 v1.3)

---

### 2026-04-09 — v1.1 plotting 模块

**新增:**
- plotting/factor_returns.py: lambda时序、累积收益、60日滚动均值、分布直方图
- plotting/diagnostics.py: R²时序、|t|时序+1.96参考线、n_stocks、NW汇总表、mean|t|表
- plotting/correlation.py: 截面Pearson两两相关、Spearman自相关、汇总CSV
- plotting/residuals.py: 偏度/超额峰度(60日MA)、JB拒绝率(60日rolling)

---

### 2026-04-09 — v1.0 初始实现

**新增:**
- 完整项目骨架: config / loader / factors / regression / pipeline
- 8因子模型: ShortMom, LongMom, Size, Vol, ClosePrice, UpBeta, DnBeta, NLSIZE
- OLS 截面回归 (与 notebook 一致)
- 增量追加输出: factor_returns.csv, diagnostics.csv, residuals/{year}.csv

**修正 (相对架构文档 v1):**
- LongMom 窗口 504→242
- WLS→OLS
- UpBeta/DnBeta v2→v1
- FACTOR_LIST 改为8因子
- 双DB连接配置
- 补充 ListedState/Vol细节
