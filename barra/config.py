"""
Barra 多因子风险模型 — 全局配置
所有模块从此文件读取参数，不允许在其他文件中硬编码数字。
"""
import os

# ── 数据库 (两台服务器) ──
QUANT_DB_HOST = "192.168.190.136"
QUANT_DB_USER = "shiys2026"
QUANT_DB_PASS = "shiys2026"
QUANT_DB_NAME = "Quant"

JYDB_HOST = "192.168.163.10"
JYDB_USER = "shiys"
JYDB_PASS = "eySyY310"
JYDB_NAME = "JYDB"

# ── 路径 ──
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR  = os.path.join(BASE_DIR, "data", "cache")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
PLOT_DIR   = os.path.join(OUTPUT_DIR, "plots")

# ── 票池 ──
# 基础过滤: ListedState in (1,5), TradeStatus==1, IPODays>=120,
#           SwingStatus==1, is_st==False (SecuAbbr 含 "ST" 判定)
# CSI3800 = 基础过滤 ∩ (CSI300 ∪ CSI500 ∪ CSI1000 ∪ CSI2000)
MIN_IPO_DAYS = 120

# ── 因子参数 ──
SHORTMOM_WINDOW       = 21       # 短动量: P(t)/P(t-21) - 1
LONGMOM_WINDOW        = 242      # 长动量: P(t-21)/P(t-242) - 1
LONGMOM_SKIP          = 21
VOL_WINDOW            = 242      # Vol: 242个收益率 (含当日)
VOL_HALFLIFE          = 66       # 半衰期66天
VOL_MIN_COVERAGE      = 0.8      # 有效权重覆盖率 < 80% 标 NaN
VOL_ANNUALIZE         = 242      # 年化因子: ×√242
BETA_WINDOW           = 242      # Beta: 242天 OLS
UPDN_BETA_WINDOW      = 242      # UpBeta/DnBeta v1: 固定242天窗口
UPDN_BETA_MIN_SAMPLES = 30       # 每只股票每个 regime 最低有效样本数
NLSIZE_MIN_IPO_DAYS   = 120

# ── 标准化 ──
ZSCORE_CLIP = 3.0                # z-score → clip ±3σ → 再 z-score

# ── 回归 ──
# OLS 截面回归 (无权重, 与 notebook 一致)
# 因子暴露: t-2 日
# 收益率: t 日
NW_LAGS = 12                     # Newey-West 滞后阶数 (Bartlett kernel)

# ── 截面回归数值健康度阈值 ──
OLS_COND_HARD_LIMIT = 1e10       # cond(X'X) 超过即硬失败 raise (Barra 8 因子正常 < 1e4)
OLS_COND_WARN_LIMIT = 1e8        # cond(X'X) 超过打 status=warn_high_cond, 但仍写结果

# ── 当前因子列表（决定回归用哪些因子及顺序）──
FACTOR_LIST = [
    "ShortMom", "LongMom", "Size", "Vol", "ClosePrice",
    "UpBeta", "DnBeta", "NLSIZE",
]

# ── 指数成分股 ──
# CSI2000 有两套代码: 399303(老, 2014起) → 932000(新, 2023-08-11起), 需切换拼接
INDEX_CODES = {
    "CSI300":      "000300",
    "CSI500":      "000905",
    "CSI1000":     "000852",
    "CSI2000_OLD": "399303",
    "CSI2000_NEW": "932000",
}
CSI2000_SWITCH_DATE = "2023-08-11"

# ── 回归起始日 ──
REGRESSION_START = "2016-01-01"

# ── 数据拉取起始日 (需留足因子回溯窗口余量) ──
DATA_START = "2014-01-01"
