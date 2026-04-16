"""
Beta / HSIGMA / HALPHA: 时间序列 OLS 回归
模型: r_{i,k} = alpha_i + beta_i * R_{m,k} + eps_{i,k}
窗口: 242 个收益率, 简单 OLS (无半衰期加权)
HSIGMA: 残差 RMS × √242 (年化)
HALPHA: 日频截距 α
"""
import numpy as np
from barra import config


def compute(t: int, ret_np: np.ndarray, mkt_ret_arr: np.ndarray, **kwargs):
    """
    计算单日 Beta, HSIGMA, HALPHA。

    Args:
        t: 当日在宽表中的行索引
        ret_np: (T, N) 对数收益率矩阵
        mkt_ret_arr: (T,) 市场收益率序列

    Returns:
        (beta, hsigma, halpha) 各为 (N,) 数组
    """
    N = ret_np.shape[1]
    n_ret = config.BETA_WINDOW
    nan_vec = np.full(N, np.nan)

    if t < n_ret - 1:
        return nan_vec.copy(), nan_vec.copy(), nan_vec.copy()

    chunk_ret = ret_np[t - n_ret + 1: t + 1][::-1]      # (242, N), 最近在前
    mkt_chunk = mkt_ret_arr[t - n_ret + 1: t + 1][::-1]  # (242,)

    if np.any(np.isnan(mkt_chunk)):
        return nan_vec.copy(), nan_vec.copy(), nan_vec.copy()

    X = np.column_stack([np.ones(n_ret), mkt_chunk])  # (242, 2)
    XtX_inv = np.linalg.inv(X.T @ X)                  # (2, 2)
    XtY = X.T @ chunk_ret                              # (2, N)
    params = XtX_inv @ XtY                             # (2, N)

    halpha = params[0, :]
    beta_arr = params[1, :]

    predicted = X @ params                              # (242, N)
    residuals = chunk_ret - predicted                    # (242, N)
    hsigma = np.sqrt(np.mean(residuals ** 2, axis=0)) * np.sqrt(config.VOL_ANNUALIZE)

    return beta_arr, hsigma, halpha
