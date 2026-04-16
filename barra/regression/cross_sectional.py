"""
单日 OLS 截面回归

分层失败策略:
  - 硬失败 (raise): 结构性/数值性错误
    * n <= k (自由度不足)
    * rank(X_c) < k (结构性列秩不足)
    * cond(X'X) > OLS_COND_HARD_LIMIT (数值不可信)
    * var(beta) 出现显著负值 (超出浮点噪声容差)
    * beta / t_stats / resid 含非有限值
  - 软告警 (status=warn_high_cond): cond 介于 warn 和 hard 阈值之间, 仍写结果
  - 正常 (status=ok)
"""
import numpy as np
from scipy.stats import f as f_dist

from barra import config


# 浮点噪声容差: var(beta) 对角元允许的最小负值 (比这更负视为数值崩坏)
_DIAG_NEG_TOL = 1e-10


def run_ols(y: np.ndarray, X: np.ndarray, factor_names: list) -> dict:
    """
    单日 OLS 截面回归。

    Args:
        y:            (n,) 收益率，CSI3800 子集，已剔除 NaN 行
        X:            (n, k) 因子暴露矩阵，不含截距列（函数内部添加）
        factor_names: [str, ...] 长度 k，不含 intercept

    Returns:
        dict:
            "lambdas":       {"intercept": float, factor1: float, ...}
            "t_stats":       {"intercept": float, factor1: float, ...}
            "r_squared":     float
            "adj_r_squared": float
            "f_stat":        float
            "f_pval":        float
            "n_stocks":      int
            "residuals":     np.ndarray (n,) 残差
            "coeffs":        np.ndarray (k,) 因子系数 (不含截距)
            "cond_xtx":      float  条件数 cond(X'X)
            "rank_x":        int    rank(X_c) (含截距列)
            "status":        str    "ok" | "warn_high_cond"

    Raises:
        ValueError: 自由度不足 / 列秩不足 / 条件数超硬阈值 / var 负值 / 非有限值
    """
    n = len(y)
    X_c = np.column_stack([np.ones(n), X])  # 加截距列
    k = X_c.shape[1]

    # ── 前置硬失败检查 ──
    if n <= k:
        raise ValueError(f"run_ols: n={n} <= k={k}, 自由度不足")

    # rank 检查用 X_c (结构性), 避免 XtX 把奇异值平方后把近共线误判成秩不足
    rank_x = int(np.linalg.matrix_rank(X_c))
    if rank_x < k:
        raise ValueError(
            f"run_ols: rank(X_c)={rank_x} < k={k}, X 列秩不足 (结构性共线)"
        )

    # cond 检查用 XtX (数值健康度), 这是 inv 实际要反转的矩阵
    XtX = X_c.T @ X_c
    cond_xtx = float(np.linalg.cond(XtX))
    if not np.isfinite(cond_xtx) or cond_xtx > config.OLS_COND_HARD_LIMIT:
        raise ValueError(
            f"run_ols: cond(X'X)={cond_xtx:.3e} 超过硬阈值 "
            f"{config.OLS_COND_HARD_LIMIT:.0e}, 数值不可信"
        )

    # ── 正常求解 ──
    XtX_inv = np.linalg.inv(XtX)
    beta = XtX_inv @ (X_c.T @ y)

    y_hat = X_c @ beta
    resid = y - y_hat

    # 标准误和 t 值
    sigma2 = (resid @ resid) / (n - k)
    diag_vals = np.diag(XtX_inv) * sigma2
    # diag 可能出现浮点误差级别的微小负值, 用绝对容差而非严格 < 0
    if np.any(diag_vals < -_DIAG_NEG_TOL):
        raise ValueError(
            f"run_ols: var(beta) 出现显著负值 min={diag_vals.min():.3e}, "
            f"数值不稳定 (cond={cond_xtx:.3e})"
        )
    # 噪声级负值 clamp 到 0, 避免 sqrt(负)
    diag_vals = np.clip(diag_vals, 0.0, None)
    se = np.sqrt(diag_vals)
    t_stats = beta / se

    # ── 后置硬失败检查: 任何非有限值直接 raise ──
    if not np.isfinite(beta).all():
        raise ValueError(f"run_ols: beta 含非有限值 (cond={cond_xtx:.3e})")
    if not np.isfinite(t_stats).all():
        raise ValueError(f"run_ols: t_stats 含非有限值 (cond={cond_xtx:.3e})")
    if not np.isfinite(resid).all():
        raise ValueError(f"run_ols: resid 含非有限值 (cond={cond_xtx:.3e})")

    # R²
    ss_res = np.sum(resid ** 2)
    y_mean = np.mean(y)
    ss_tot = np.sum((y - y_mean) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    # Adjusted R²
    k_f = k - 1  # 不含截距的因子数
    df_total = n - 1
    df_resid = n - k
    adj_r2 = 1 - (1 - r2) * (df_total / df_resid) if df_resid > 0 else np.nan

    # F 统计量
    if k_f > 0 and df_resid > 0 and r2 < 1:
        f_stat = (r2 / k_f) / ((1 - r2) / df_resid)
        f_pval = 1 - f_dist.cdf(f_stat, k_f, df_resid)
    else:
        f_stat = np.nan
        f_pval = np.nan

    # ── 软告警: cond 介于 warn 和 hard 之间 ──
    if cond_xtx > config.OLS_COND_WARN_LIMIT:
        status = "warn_high_cond"
    else:
        status = "ok"

    # 组装结果
    names = ["intercept"] + list(factor_names)
    lambdas = {names[i]: float(beta[i]) for i in range(len(names))}
    t_dict = {names[i]: float(t_stats[i]) for i in range(len(names))}

    return {
        "lambdas": lambdas,
        "t_stats": t_dict,
        "r_squared": float(r2),
        "adj_r_squared": float(adj_r2),
        "f_stat": float(f_stat),
        "f_pval": float(f_pval),
        "n_stocks": n,
        "residuals": resid,
        "coeffs": beta[1:],  # 不含截距
        "cond_xtx": cond_xtx,
        "rank_x": rank_x,
        "status": status,
    }


def newey_west_tstat(series: np.ndarray, lag: int = 12) -> float:
    """
    Newey-West HAC t-statistic: H0: mean(series) = 0
    Bartlett kernel, 用于 Fama-MacBeth 汇总统计。
    """
    T = len(series)
    mu = np.mean(series)
    demeaned = series - mu
    gamma_0 = np.sum(demeaned ** 2) / T
    gamma_sum = 0.0
    for j in range(1, lag + 1):
        w = 1 - j / (lag + 1)
        gamma_j = np.sum(demeaned[j:] * demeaned[:-j]) / T
        gamma_sum += 2 * w * gamma_j
    nw_var = (gamma_0 + gamma_sum) / T
    if nw_var <= 0:
        return np.nan
    return mu / np.sqrt(nw_var)
