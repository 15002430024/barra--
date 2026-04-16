"""
因子收益率可视化
数据源: outputs/因子收益率.csv
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams["font.sans-serif"] = ["Arial Unicode MS", "SimHei", "PingFang SC"]
matplotlib.rcParams["axes.unicode_minus"] = False

from barra.config import OUTPUT_DIR, PLOT_DIR, FACTOR_LIST

WINDOW = 21


def _load_factor_returns() -> pd.DataFrame:
    path = os.path.join(OUTPUT_DIR, "因子收益率.csv")
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


def plot_lambda_timeseries(df: pd.DataFrame) -> None:
    """每个因子 λ 时序图 (21日滚动均值)。"""
    n = len(FACTOR_LIST)
    ncols = 2
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3 * nrows), sharex=True)
    axes = axes.flatten()

    for i, fac in enumerate(FACTOR_LIST):
        ax = axes[i]
        rolling = df[fac].rolling(WINDOW, min_periods=1).mean()
        ax.plot(df["date"], rolling, linewidth=0.8, color="steelblue")
        ax.axhline(0, color="grey", linewidth=0.5, linestyle="--")
        ax.set_title(f"{fac} 因子收益率（{WINDOW}日滚动均值）")
        ax.set_ylabel("λ")

    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "因子收益率_时序.png"), dpi=150)
    plt.show()


def plot_cumulative_returns(df: pd.DataFrame) -> None:
    """各因子累积收益 cumsum(λ)。"""
    fig, ax = plt.subplots(figsize=(14, 6))
    for fac in FACTOR_LIST:
        ax.plot(df["date"], df[fac].cumsum(), linewidth=0.8, label=fac)
    ax.axhline(0, color="grey", linewidth=0.5, linestyle="--")
    ax.set_title("累积因子收益率")
    ax.set_ylabel("cumsum(λ)")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "因子收益率_累积.png"), dpi=150)
    plt.show()


def plot_rolling_mean(df: pd.DataFrame) -> None:
    """每个因子 21 日滚动均值。"""
    n = len(FACTOR_LIST)
    ncols = 2
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3 * nrows), sharex=True)
    axes = axes.flatten()

    for i, fac in enumerate(FACTOR_LIST):
        ax = axes[i]
        rolling = df[fac].rolling(WINDOW, min_periods=1).mean()
        ax.plot(df["date"], rolling, linewidth=0.8, color="steelblue")
        ax.axhline(0, color="grey", linewidth=0.5, linestyle="--")
        ax.set_title(f"{fac} {WINDOW}日滚动均值")
        ax.set_ylabel("均值(λ)")

    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "因子收益率_滚动均值.png"), dpi=150)
    plt.show()


def plot_distribution(df: pd.DataFrame) -> None:
    """每个因子 λ 分布直方图。"""
    n = len(FACTOR_LIST)
    ncols = 2
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3 * nrows))
    axes = axes.flatten()

    for i, fac in enumerate(FACTOR_LIST):
        ax = axes[i]
        vals = df[fac].dropna().values
        ax.hist(vals, bins=50, edgecolor="black", linewidth=0.3, color="steelblue")
        ax.axvline(0, color="red", linewidth=0.8, linestyle="--")
        ax.set_title(f"{fac} 收益率分布 (n={len(vals)})")
        ax.set_xlabel("λ")
        ax.set_ylabel("频数")

    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "因子收益率_分布.png"), dpi=150)
    plt.show()


def main() -> None:
    os.makedirs(PLOT_DIR, exist_ok=True)
    df = _load_factor_returns()

    plot_lambda_timeseries(df)
    plot_cumulative_returns(df)
    plot_rolling_mean(df)
    plot_distribution(df)

    print(f"[因子收益率] 图表已保存至 {PLOT_DIR}")


if __name__ == "__main__":
    main()
