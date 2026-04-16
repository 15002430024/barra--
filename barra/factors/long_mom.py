"""LongMom: P(t-21) / P(t-242) - 1"""
import numpy as np
from barra import config


def compute(t: int, price_np: np.ndarray, **kwargs) -> np.ndarray:
    """
    计算单日 LongMom。

    Args:
        t: 当日在宽表中的行索引
        price_np: (T, N) 后复权价矩阵

    Returns:
        (N,) 因子值, 缺值为 NaN
    """
    window = config.LONGMOM_WINDOW
    skip = config.LONGMOM_SKIP
    if t < window:
        return np.full(price_np.shape[1], np.nan)

    p1 = price_np[t - skip].copy()
    p2 = price_np[t - window].copy()
    p1[p1 <= 0] = np.nan
    p2[p2 <= 0] = np.nan
    return p1 / p2 - 1
