"""
回归诊断可视化 + Newey-West / |t| 汇总表
数据源: outputs/回归诊断.csv, outputs/因子收益率.csv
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

from barra.config import OUTPUT_DIR, PLOT_DIR, FACTOR_LIST, NW_LAGS
from barra.regression.cross_sectional import newey_west_tstat

WINDOW = 21


def _load_diagnostics() -> pd.DataFrame:
    path = os.path.join(OUTPUT_DIR, "回归诊断.csv")
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


def _load_factor_returns() -> pd.DataFrame:
    path = os.path.join(OUTPUT_DIR, "因子收益率.csv")
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


def plot_r_squared(diag: pd.DataFrame) -> None:
    """R² {WINDOW}日滚动均值时序图。"""
    fig, ax = plt.subplots(figsize=(14, 5))
    rolling = diag["r_squared"].rolling(WINDOW, min_periods=1).mean()
    ax.plot(diag["date"], rolling, linewidth=0.9, color="steelblue")
    mean_val = diag["r_squared"].mean()
    ax.axhline(mean_val, color="red", linewidth=0.7, linestyle="--",
               label=f"全时段均值 {mean_val:.3f}")
    ax.set_title(f"截面 R²（{WINDOW}日滚动均值）")
    ax.set_ylabel("R²")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "诊断_R2时序.png"), dpi=150)
    plt.show()


def plot_t_stat_timeseries(diag: pd.DataFrame) -> None:
    """|t| {WINDOW}日滚动均值, 每个因子一个子图, 1.96 参考线。"""
    n = len(FACTOR_LIST)
    ncols = 2
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3 * nrows), sharex=True)
    axes = axes.flatten()

    for i, fac in enumerate(FACTOR_LIST):
        ax = axes[i]
        col = f"t_{fac}"
        abs_t = diag[col].abs()
        rolling = abs_t.rolling(WINDOW, min_periods=1).mean()
        ax.plot(diag["date"], rolling, linewidth=0.8, color="steelblue")
        ax.axhline(1.96, color="red", linewidth=0.7, linestyle="--", label="1.96")
        mean_val = abs_t.mean()
        ax.axhline(mean_val, color="orange", linewidth=0.6, linestyle=":",
                   label=f"均值 {mean_val:.2f}")
        ax.set_title(f"{fac} |t|（{WINDOW}日滚动均值）")
        ax.set_ylabel("|t|")
        ax.legend(loc="upper right", fontsize=7)

    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "诊断_t值时序.png"), dpi=150)
    plt.show()


def plot_n_stocks(diag: pd.DataFrame) -> None:
    """回归样本量时序图。"""
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(diag["date"], diag["n_stocks"], linewidth=0.6, color="steelblue")
    ax.set_title("截面回归样本量")
    ax.set_ylabel("股票数")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "诊断_样本量.png"), dpi=150)
    plt.show()


def print_newey_west_summary(fr: pd.DataFrame) -> None:
    """Newey-West 汇总表。"""
    print("\n" + "=" * 60)
    print(f"Newey-West 汇总 (滞后阶数={NW_LAGS})")
    print("=" * 60)
    print(f"{'因子':<12} {'均值(λ)':>14} {'NW t值':>12}")
    print("-" * 40)
    for fac in ["intercept"] + list(FACTOR_LIST):
        vals = fr[fac].dropna().values
        mu = np.mean(vals)
        nw_t = newey_west_tstat(vals, lag=NW_LAGS)
        print(f"{fac:<12} {mu:>14.6f} {nw_t:>12.3f}")
    print("=" * 60)


def print_mean_abs_t_summary(diag: pd.DataFrame) -> None:
    """mean(|t|) 汇总表。"""
    print("\n" + "=" * 60)
    print("截面 |t| 均值汇总")
    print("=" * 60)
    print(f"{'因子':<12} {'mean(|t|)':>12}")
    print("-" * 26)
    for fac in FACTOR_LIST:
        col = f"t_{fac}"
        mean_abs_t = diag[col].abs().mean()
        print(f"{fac:<12} {mean_abs_t:>12.3f}")
    print("=" * 60)


def main() -> None:
    os.makedirs(PLOT_DIR, exist_ok=True)
    diag = _load_diagnostics()
    fr = _load_factor_returns()

    plot_r_squared(diag)
    plot_t_stat_timeseries(diag)
    plot_n_stocks(diag)
    print_newey_west_summary(fr)
    print_mean_abs_t_summary(diag)

    print(f"\n[诊断] 图表已保存至 {PLOT_DIR}")


if __name__ == "__main__":
    main()
