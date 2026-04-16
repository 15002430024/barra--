"""
公共函数: zscore_winsorize、半衰期权重、市场收益率
"""
import numpy as np

from barra import config


def zscore_winsorize(x: np.ndarray) -> np.ndarray:
    """
    全市场标准化: z-score → clip ±3σ → 再 z-score。
    输入: (N,) 数组，含 NaN。
    输出: (N,) 标准化后数组，原 NaN 位置保持 NaN。
    """
    valid = ~np.isnan(x)
    if valid.sum() < 2:
        return x
    mu, sigma = np.nanmean(x), np.nanstd(x)
    if sigma == 0:
        return x
    z = (x - mu) / sigma
    z = np.clip(z, -config.ZSCORE_CLIP, config.ZSCORE_CLIP)
    mu2, sigma2 = np.nanmean(z), np.nanstd(z)
    if sigma2 == 0:
        return z
    return np.where(valid, (z - mu2) / sigma2, np.nan)


def halflife_weights(n: int, halflife: int) -> np.ndarray:
    """
    构造半衰期指数衰减权重数组。
    wt[k] = 0.5^(k/halflife), k=0 为最近一天。
    输出: (n,) 权重数组，未归一化。
    """
    return np.array([0.5 ** (k / halflife) for k in range(n)])


def market_return(log_ret: np.ndarray, mva: np.ndarray) -> float:
    """
    计算单日全市场 MVAFloat 加权收益率。
    输入: log_ret (N,), mva (N,)，均可含 NaN。
    输出: 标量 R_m。
    """
    valid = ~np.isnan(log_ret) & ~np.isnan(mva) & (mva > 0)
    if valid.sum() == 0:
        return np.nan
    return np.nansum(mva[valid] * log_ret[valid]) / np.nansum(mva[valid])
