"""Vol: 指数衰减加权标准差, ×√242 年化, 覆盖率<80%标NaN"""
import numpy as np
from barra import config
from barra.factors.common import halflife_weights


# 模块级缓存: 权重数组只算一次
_wt = None


def _get_weights():
    global _wt
    if _wt is None:
        _wt = halflife_weights(config.VOL_WINDOW, config.VOL_HALFLIFE)
    return _wt


def compute(t: int, ret_np: np.ndarray, **kwargs) -> np.ndarray:
    """
    计算单日 Vol。

    Args:
        t: 当日在宽表中的行索引
        ret_np: (T, N) 对数收益率矩阵

    Returns:
        (N,) 因子值, 缺值为 NaN
    """
    window = config.VOL_WINDOW
    if t < window - 1:
        return np.full(ret_np.shape[1], np.nan)

    wt = _get_weights()

    # 窗口: ret[t-241 : t+1] 共 242 个收益率, 翻转使最近在前
    chunk = ret_np[t - window + 1: t + 1][::-1]  # (242, N)
    mean_r = np.nanmean(chunk, axis=0)
    demeaned_sq = (chunk - mean_r[None, :]) ** 2

    # 有效权重: 只累加有数据位置的权重
    mask = ~np.isnan(demeaned_sq)
    valid_wt = (mask * wt[:, None]).sum(axis=0)
    coverage = valid_wt / wt.sum()

    fct = np.where(
        valid_wt > 0,
        np.sqrt(np.nansum(demeaned_sq * wt[:, None], axis=0) / valid_wt)
        * np.sqrt(config.VOL_ANNUALIZE),
        np.nan,
    )
    fct[coverage < config.VOL_MIN_COVERAGE] = np.nan
    return fct
