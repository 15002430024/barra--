"""Size: ln(MVAFloat)"""
import numpy as np


def compute(t: int, mva_np: np.ndarray, **kwargs) -> np.ndarray:
    """
    计算单日 Size = ln(MVAFloat)。

    Args:
        t: 当日在宽表中的行索引
        mva_np: (T, N) 流通市值矩阵

    Returns:
        (N,) 因子值, 缺值为 NaN
    """
    mv = mva_np[t].copy()
    mv[mv <= 0] = np.nan
    return np.log(mv)
