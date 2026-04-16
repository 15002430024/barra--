"""ShortMom: P(t) / P(t-21) - 1, 简单21天收益率"""
import numpy as np
from barra import config


def compute(t: int, price_np: np.ndarray, **kwargs) -> np.ndarray:
    """
    计算单日 ShortMom。

    Args:
        t: 当日在宽表中的行索引
        price_np: (T, N) 后复权价矩阵

    Returns:
        (N,) 因子值, 缺值为 NaN
    """
    delay = config.SHORTMOM_WINDOW
    if t < delay:
        return np.full(price_np.shape[1], np.nan)

    p1 = price_np[t].copy()
    p2 = price_np[t - delay].copy()
    p1[p1 <= 0] = np.nan
    p2[p2 <= 0] = np.nan
    return p1 / p2 - 1
