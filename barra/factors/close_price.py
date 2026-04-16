"""ClosePrice: ln(ClosePrice)"""
import numpy as np


def compute(t: int, close_np: np.ndarray, **kwargs) -> np.ndarray:
    """
    计算单日 ClosePrice = ln(ClosePrice)。

    Args:
        t: 当日在宽表中的行索引
        close_np: (T, N) 收盘价矩阵 (未复权)

    Returns:
        (N,) 因子值, 缺值为 NaN
    """
    cp = close_np[t].copy()
    cp[cp <= 0] = np.nan
    return np.log(cp)
