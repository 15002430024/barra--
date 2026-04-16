"""
UpBeta / DnBeta v1: 上行/下行 Beta, 简单 OLS (Ang, Chen, Xing 2006)
窗口: 固定 242 天, 分界线: 无权重均值 R_m > mean(R_m)
个股有效样本 < 30 → NaN
"""
import numpy as np
from barra import config


def _regime_beta(rm_sub: np.ndarray, ri_sub: np.ndarray, min_obs: int) -> np.ndarray:
    """
    在给定 regime 子集上计算各股票的 OLS beta。

    Args:
        rm_sub: (n_sub,) 市场收益率子集
        ri_sub: (n_sub, N) 个股收益率子集
        min_obs: 每只股票最低有效样本数

    Returns:
        (N,) beta 数组
    """
    N = ri_sub.shape[1]
    valid_stock = ~np.isnan(ri_sub)  # (n_sub, N)
    n_valid = valid_stock.sum(axis=0)  # (N,)

    rm_col = rm_sub[:, None]  # (n_sub, 1)

    # 按个股有效日算 rm_mean
    rm_sum = np.sum(np.where(valid_stock, rm_col, 0.0), axis=0)
    rm_mean = np.where(n_valid > 0, rm_sum / np.maximum(n_valid, 1), 0.0)
    rm_dev = rm_col - rm_mean[None, :]

    # ri_mean
    ri_filled = np.where(valid_stock, ri_sub, 0.0)
    ri_mean = np.where(
        n_valid > 0, ri_filled.sum(axis=0) / np.maximum(n_valid, 1), 0.0
    )

    # cov / var
    cov_val = np.nansum(rm_dev * (ri_sub - ri_mean[None, :]), axis=0)
    var_val = np.sum(np.where(valid_stock, rm_dev ** 2, 0.0), axis=0)

    return np.where(
        (var_val > 0) & (n_valid >= min_obs), cov_val / var_val, np.nan
    )


def compute(t: int, ret_np: np.ndarray, mkt_ret_arr: np.ndarray, **kwargs):
    """
    计算单日 UpBeta, DnBeta (v1)。

    Args:
        t: 当日在宽表中的行索引
        ret_np: (T, N) 对数收益率矩阵
        mkt_ret_arr: (T,) 市场收益率序列

    Returns:
        (up_beta, dn_beta) 各为 (N,) 数组
    """
    N = ret_np.shape[1]
    n_ret = config.UPDN_BETA_WINDOW
    min_obs = config.UPDN_BETA_MIN_SAMPLES
    nan_vec = np.full(N, np.nan)

    if t < n_ret - 1:
        return nan_vec.copy(), nan_vec.copy()

    rm_chunk = mkt_ret_arr[t - n_ret + 1: t + 1][::-1]  # (242,), 最近在前
    ri_chunk = ret_np[t - n_ret + 1: t + 1][::-1]        # (242, N)

    if np.any(np.isnan(rm_chunk)):
        return nan_vec.copy(), nan_vec.copy()

    mu_m = np.mean(rm_chunk)
    up_mask = rm_chunk > mu_m
    dn_mask = rm_chunk <= mu_m

    up_beta = nan_vec.copy()
    dn_beta = nan_vec.copy()

    if up_mask.sum() >= min_obs:
        up_beta = _regime_beta(rm_chunk[up_mask], ri_chunk[up_mask], min_obs)
    if dn_mask.sum() >= min_obs:
        dn_beta = _regime_beta(rm_chunk[dn_mask], ri_chunk[dn_mask], min_obs)

    return up_beta, dn_beta
