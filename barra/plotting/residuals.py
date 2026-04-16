"""
回归残差分布诊断
数据源: outputs/残差/残差_{year}.csv
"""
import sys
import os
import glob as globmod

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from scipy.stats import jarque_bera

matplotlib.rcParams["font.sans-serif"] = ["Arial Unicode MS", "SimHei", "PingFang SC"]
matplotlib.rcParams["axes.unicode_minus"] = False

from barra.config import OUTPUT_DIR, PLOT_DIR

WINDOW = 21


def _load_all_residuals() -> pd.DataFrame:
    """读取所有 residuals_{year}.csv 并拼接。"""
    pattern = os.path.join(OUTPUT_DIR, "残差", "残差_*.csv")
    files = sorted(globmod.glob(pattern))
    if not files:
        raise FileNotFoundError(f"未找到残差文件: {pattern}")
    dfs = []
    for f in files:
        df = pd.read_csv(f, parse_dates=["date"])
        dfs.append(df)
    combined = pd.concat(dfs, ignore_index=True)
    combined = combined.sort_values(["date", "InnerCode"]).reset_index(drop=True)
    return combined


def _compute_daily_stats(residuals: pd.DataFrame) -> pd.DataFrame:
    """逐日计算偏度、超额峰度、JB 拒绝率。"""
    dates = sorted(residuals["date"].unique())
    records = []
    for dt in dates:
        eps = residuals[residuals["date"] == dt]["epsilon"].dropna().values
        n = len(eps)
        if n < 10:
            records.append({
                "date": dt, "skewness": np.nan,
                "excess_kurtosis": np.nan, "jb_reject": np.nan,
            })
            continue

        mu = np.mean(eps)
        sigma = np.std(eps, ddof=1)
        if sigma == 0:
            records.append({
                "date": dt, "skewness": np.nan,
                "excess_kurtosis": np.nan, "jb_reject": np.nan,
            })
            continue

        z = (eps - mu) / sigma
        skew = np.mean(z ** 3)
        kurt = np.mean(z ** 4) - 3.0

        _, jb_pval = jarque_bera(eps)
        jb_reject = 1.0 if jb_pval < 0.05 else 0.0

        records.append({
            "date": dt, "skewness": skew,
            "excess_kurtosis": kurt, "jb_reject": jb_reject,
        })

    return pd.DataFrame(records)


def plot_skewness(stats: pd.DataFrame) -> None:
    """残差偏度 {WINDOW}日滚动均值。"""
    fig, ax = plt.subplots(figsize=(14, 5))
    rolling = stats["skewness"].rolling(WINDOW, min_periods=1).mean()
    ax.plot(stats["date"], rolling, linewidth=0.8, color="steelblue")
    ax.axhline(0.5, color="red", linewidth=0.6, linestyle="--")
    ax.axhline(-0.5, color="red", linewidth=0.6, linestyle="--")
    ax.axhline(0, color="grey", linewidth=0.4, linestyle="--")
    ax.set_title(f"残差偏度（{WINDOW}日滚动均值）")
    ax.set_ylabel("偏度")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "残差_偏度.png"), dpi=150)
    plt.show()


def plot_excess_kurtosis(stats: pd.DataFrame) -> None:
    """残差超额峰度 {WINDOW}日滚动均值。"""
    fig, ax = plt.subplots(figsize=(14, 5))
    rolling = stats["excess_kurtosis"].rolling(WINDOW, min_periods=1).mean()
    ax.plot(stats["date"], rolling, linewidth=0.8, color="steelblue")
    ax.axhline(0, color="red", linewidth=0.6, linestyle="--", label="正态分布基准")
    ax.set_title(f"残差超额峰度（{WINDOW}日滚动均值）")
    ax.set_ylabel("超额峰度")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "残差_超额峰度.png"), dpi=150)
    plt.show()


def plot_jb_rejection(stats: pd.DataFrame) -> None:
    """JB 检验拒绝率 {WINDOW}日滚动。"""
    fig, ax = plt.subplots(figsize=(14, 5))
    rolling = stats["jb_reject"].rolling(WINDOW, min_periods=1).mean()
    ax.plot(stats["date"], rolling, linewidth=0.8, color="steelblue",
            label=f"{WINDOW}日滚动 JB 拒绝率")
    ax.axhline(0.05, color="red", linewidth=0.8, linestyle="--", label="5% 基准线")
    ax.set_title(f"Jarque-Bera 正态性检验拒绝率（{WINDOW}日滚动，α=5%）")
    ax.set_ylabel("拒绝率")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "残差_JB拒绝率.png"), dpi=150)
    plt.show()


def main() -> None:
    os.makedirs(PLOT_DIR, exist_ok=True)
    residuals = _load_all_residuals()

    print("[残差诊断] 计算逐日统计量...")
    stats = _compute_daily_stats(residuals)
    stats["date"] = pd.to_datetime(stats["date"])
    stats = stats.sort_values("date").reset_index(drop=True)

    plot_skewness(stats)
    plot_excess_kurtosis(stats)
    plot_jb_rejection(stats)

    print(f"[残差诊断] 图表已保存至 {PLOT_DIR}")


if __name__ == "__main__":
    main()
