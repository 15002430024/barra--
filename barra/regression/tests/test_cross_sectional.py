"""
run_ols 单元测试

验证分层硬失败 / 软告警行为:
  - 健康输入: 正常返回, status=ok
  - 结构性秩不足: raise
  - 数值近奇异 (cond > 硬阈值): raise
  - 自由度不足: raise
  - 近共线但可控 (warn < cond < hard): status=warn_high_cond, 仍返回
"""
import numpy as np
import pytest

from barra import config
from barra.regression.cross_sectional import run_ols


RNG_SEED = 20260410


def _make_healthy_X(n=200, k=3, seed=RNG_SEED):
    """生成近似正交的设计矩阵 (z-score 化)"""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, k))
    # 去均值并单位化, 模拟 zscore_winsorize 后的分布
    X = (X - X.mean(axis=0)) / X.std(axis=0, ddof=0)
    return X


def test_ols_identity_ok():
    """健康数据: 系数可回收, status=ok"""
    X = _make_healthy_X(n=500, k=3)
    true_beta = np.array([0.5, -1.0, 2.0])  # 不含截距
    true_intercept = 0.1
    rng = np.random.default_rng(RNG_SEED + 1)
    noise = rng.standard_normal(len(X)) * 0.1
    y = true_intercept + X @ true_beta + noise

    result = run_ols(y, X, ["f1", "f2", "f3"])

    assert result["status"] == "ok"
    assert result["rank_x"] == 4  # 3 因子 + 截距
    assert result["cond_xtx"] < 1e4  # 正交化后应该非常小

    # 系数应该接近真值
    assert abs(result["lambdas"]["intercept"] - true_intercept) < 0.05
    assert abs(result["lambdas"]["f1"] - 0.5) < 0.05
    assert abs(result["lambdas"]["f2"] - (-1.0)) < 0.05
    assert abs(result["lambdas"]["f3"] - 2.0) < 0.05


def test_ols_returns_new_fields():
    """返回字典必须包含 cond_xtx / rank_x / status 三个字段且类型正确"""
    X = _make_healthy_X(n=200, k=3)
    rng = np.random.default_rng(RNG_SEED + 2)
    y = rng.standard_normal(len(X))

    result = run_ols(y, X, ["f1", "f2", "f3"])

    assert "cond_xtx" in result
    assert "rank_x" in result
    assert "status" in result
    assert isinstance(result["cond_xtx"], float)
    assert isinstance(result["rank_x"], int)
    assert isinstance(result["status"], str)
    assert result["status"] in {"ok", "warn_high_cond"}


def test_ols_collinear_raises():
    """完全共线 (两列相同): 硬失败"""
    X = _make_healthy_X(n=200, k=3)
    X[:, 1] = X[:, 0]  # 第二列 = 第一列
    rng = np.random.default_rng(RNG_SEED + 3)
    y = rng.standard_normal(len(X))

    with pytest.raises(ValueError) as exc_info:
        run_ols(y, X, ["f1", "f2", "f3"])

    msg = str(exc_info.value)
    assert ("rank" in msg) or ("cond" in msg)


def test_ols_near_collinear_raises():
    """近奇异 (cond 极高): 硬失败"""
    X = _make_healthy_X(n=200, k=3)
    # 第二列 = 第一列 + 机器精度级噪声, 仍满秩但 cond(X'X) 会爆炸
    X[:, 1] = X[:, 0] + 1e-15 * np.arange(len(X))
    rng = np.random.default_rng(RNG_SEED + 4)
    y = rng.standard_normal(len(X))

    with pytest.raises(ValueError) as exc_info:
        run_ols(y, X, ["f1", "f2", "f3"])

    msg = str(exc_info.value)
    # 可能被 rank (float 极限下降秩) 或 cond 检查捕获, 两者都算对
    assert ("rank" in msg) or ("cond" in msg)


def test_ols_insufficient_dof_raises():
    """n <= k: 硬失败"""
    # k = 3 因子 + 1 截距 = 4, 设 n = 4 (n == k)
    X = _make_healthy_X(n=4, k=3)
    y = np.array([1.0, 2.0, 3.0, 4.0])

    with pytest.raises(ValueError) as exc_info:
        run_ols(y, X, ["f1", "f2", "f3"])

    msg = str(exc_info.value)
    assert "n=" in msg and "k=" in msg


def test_ols_warn_high_cond_status():
    """近共线但 cond 可控: status=warn_high_cond, 仍返回结果"""
    # 构造目标: cond(X'X) 落在 [WARN, HARD] 区间
    # 策略: 基础正交矩阵上, x2 = x1 + alpha * 独立噪声, alpha 越小 cond 越大
    # 扫描 alpha, 选第一个落在区间的
    n = 300
    k = 3
    rng = np.random.default_rng(RNG_SEED + 5)
    base = rng.standard_normal((n, k))
    base = (base - base.mean(axis=0)) / base.std(axis=0, ddof=0)

    target_cond = None
    chosen_X = None
    for alpha in [1e-3, 3e-4, 1e-4, 3e-5, 1e-5]:
        X = base.copy()
        X[:, 1] = X[:, 0] + alpha * base[:, 1]
        # 重新 zscore 第二列 (模拟 pipeline 里的 zscore_winsorize)
        X[:, 1] = (X[:, 1] - X[:, 1].mean()) / X[:, 1].std(ddof=0)
        X_c = np.column_stack([np.ones(n), X])
        XtX = X_c.T @ X_c
        cond = np.linalg.cond(XtX)
        if config.OLS_COND_WARN_LIMIT < cond < config.OLS_COND_HARD_LIMIT:
            target_cond = cond
            chosen_X = X
            break

    assert chosen_X is not None, (
        f"测试构造失败: 未找到落在 "
        f"({config.OLS_COND_WARN_LIMIT:.0e}, {config.OLS_COND_HARD_LIMIT:.0e}) "
        f"区间的 cond, 调整 alpha 扫描范围"
    )

    y = rng.standard_normal(n)
    result = run_ols(y, chosen_X, ["f1", "f2", "f3"])

    assert result["status"] == "warn_high_cond"
    assert result["rank_x"] == 4  # 仍然满秩
    assert config.OLS_COND_WARN_LIMIT < result["cond_xtx"] < config.OLS_COND_HARD_LIMIT
