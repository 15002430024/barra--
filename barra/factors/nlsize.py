"""
NLSIZE: 非线性市值因子
流程: 接收已标准化的 Size → 在 CSI3800 内 OLS 拟合 Size³ ~ α + β·Size
      → 用拟合系数对全市场计算残差 → 用 CSI3800 子集的 mean/std 标准化 (不 clip)
"""
import numpy as np


def compute(t: int, size_standardized: np.ndarray, csi3800_mask: np.ndarray,
            **kwargs) -> np.ndarray:
    """
    计算单日 NLSIZE。

    Args:
        t: 当日在宽表中的行索引 (仅用于日志, 不影响计算)
        size_standardized: (N,) 已经过全市场 zscore_winsorize 的 Size 值
        csi3800_mask: (N,) 当日 CSI3800 布尔 mask (基础过滤 ∩ 指数成分)

    Returns:
        (N,) NLSIZE 值, 缺值为 NaN
    """
    N = len(size_standardized)
    s = size_standardized

    valid_nl = csi3800_mask & ~np.isnan(s)       # 3800 内有 size 值的 (OLS 拟合用)
    valid_full = ~np.isnan(s)                     # 全市场: 有 size 值即可算残差

    if valid_nl.sum() < 100:
        return np.full(N, np.nan)

    sv = s[valid_nl]

    # Step 1: 取立方
    s_cube = sv ** 3

    # Step 2: OLS 在 3800 内拟合
    X_nl = np.column_stack([np.ones(len(sv)), sv])
    beta_nl = np.linalg.lstsq(X_nl, s_cube, rcond=None)[0]

    # Step 3: 用 3800 的 beta 对全市场算残差
    s_full = s[valid_full]
    s_cube_full = s_full ** 3
    X_full = np.column_stack([np.ones(len(s_full)), s_full])
    resid_full = s_cube_full - X_full @ beta_nl

    # Step 4: 用 3800 子集的 mean/std 做标准化 (不 clip, 保持正交性)
    csi3800_in_full = csi3800_mask[valid_full]
    resid_3800 = resid_full[csi3800_in_full]
    r_mean, r_std = resid_3800.mean(), resid_3800.std()
    if r_std == 0:
        return np.full(N, np.nan)
    resid_z = (resid_full - r_mean) / r_std

    nlsize = np.full(N, np.nan)
    nlsize[valid_full] = resid_z
    return nlsize
