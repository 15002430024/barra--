# Barra 多因子风险模型 — 日度增量管线

从 `barra/barra_factor_regression.ipynb` 重构而来的可日度增量运行的截面回归系统。

## 快速开始



# 首次初始化 (从数据库拉全量行情, 跑全历史回归)
python barra/pipeline.py --init

# 日常增量 (每天收盘后运行)
python barra/pipeline.py

# 画图
python barra/pipeline.py --plot
```

## 模型配置

| 项目 | 值 |
|------|-----|
| 因子 | ShortMom, LongMom, Size, Vol, ClosePrice, UpBeta, DnBeta, NLSIZE |
| 回归方法 | OLS (无权重) |
| 票池 | CSI3800 = CSI300 + CSI500 + CSI1000 + CSI2000 |
| 标准化 | 全市场 z-score + clip ±3σ + 再标准化 (NLSIZE 内部走自己的标准化逻辑，回归中 Size 使用 3800 标准化，残差对全市场进行标准化) |
| 时间对齐 | 因子暴露取 t-2 日, 收益率取 t 日, 基础过滤取 t 日, 成分股取 t-2 日 |

## 目录结构

```
barra增量/
├── barra/
│   ├── config.py                     # 唯一配置入口 (DB/因子参数/票池)
│   ├── pipeline.py                   # 主入口: --init / 增量 / --plot
│   ├── data/
│   │   ├── loader.py                 # 数据拉取 + parquet 缓存
│   │   └── cache/                    # 本地缓存 (运行后生成)
│   ├── factors/
│   │   ├── common.py                 # zscore_winsorize / 半衰期权重 / 市场收益率
│   │   ├── short_mom.py              # P(t)/P(t-21) - 1
│   │   ├── long_mom.py               # P(t-21)/P(t-242) - 1
│   │   ├── size.py                   # ln(MVAFloat)
│   │   ├── vol.py                    # 半衰期加权波动率, ×√242 年化
│   │   ├── close_price.py            # ln(ClosePrice)
│   │   ├── beta.py                   # 242日OLS Beta (辅助, 不参与回归)
│   │   ├── updn_beta.py              # 上行/下行Beta v1 (242日, R_m>mean分界)
│   │   └── nlsize.py                 # Size³正交化残差 (3800内拟合, 全市场取残差)
│   ├── regression/
│   │   └── cross_sectional.py        # OLS 截面回归 + Newey-West t 统计量
│   ├── plotting/
│   │   ├── factor_returns.py         # 因子收益率图表
│   │   ├── diagnostics.py            # R²/t值/样本量诊断
│   │   ├── correlation.py            # 截面相关性 + 因子自相关
│   │   └── residuals.py              # 残差偏度/峰度/JB检验
│   └── outputs/                      # 运行产物
│       ├── 因子收益率.csv             # 逐日因子收益率 λ
│       ├── 回归诊断.csv               # 逐日 R²/t值/样本量
│       ├── 残差/                      # 逐日残差 (按年分文件)
│       ├── 因子暴露/                  # 逐日因子暴露 (按年分文件)
│       └── plots/                    # 图表输出
```

## 输出文件

### CSV (最新日期在前)

| 文件 | 内容 | 每天新增 |
|------|------|---------|
| `因子收益率.csv` | 因子收益率 λ (含截距) | 1 行 |
| `回归诊断.csv` | R², adjR², n_stocks, F统计量, 各因子t值 | 1 行 |
| `残差/残差_{year}.csv` | 逐股票回归残差 ε | ~3700 行 |
| `因子暴露/暴露_{year}.csv` | 标准化因子暴露 (t-2 日) | ~5400 行 |

### 图表 (`--plot` 生成)

| 文件 | 内容 |
|------|------|
| `因子收益率_时序.png` | 各因子 λ 21日滚动均值 |
| `因子收益率_累积.png` | cumsum(λ) 长期趋势 |
| `因子收益率_滚动均值.png` | 逐因子 21日滚动均值子图 |
| `因子收益率_分布.png` | λ 分布直方图 |
| `诊断_R2时序.png` | 截面 R² 21日滚动均值 |
| `诊断_t值时序.png` | 各因子 \|t\| 21日滚动均值 + 1.96 参考线 |
| `诊断_样本量.png` | 回归样本量时序 |
| `残差_偏度.png` | 残差偏度 21日滚动均值 |
| `残差_超额峰度.png` | 残差超额峰度 21日滚动均值 |
| `残差_JB拒绝率.png` | Jarque-Bera 拒绝率 21日滚动 |
| `相关性_截面两两.png` | 因子对截面 Pearson 相关时序 |
| `相关性_因子自相关.png` | 因子 Spearman 自相关时序 |
| `相关性_汇总.csv` | 每对因子 mean\|corr\|/max/P95 |
