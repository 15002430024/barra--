"""
因子暴露相关性分析
数据源: outputs/因子暴露/暴露_{year}.csv
"""
import sys
import os
import glob as globmod
from itertools import combinations

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams["font.sans-serif"] = ["Arial Unicode MS", "SimHei", "PingFang SC"]
matplotlib.rcParams["axes.unicode_minus"] = False

from barra.config import OUTPUT_DIR, PLOT_DIR, FACTOR_LIST


def _load_all_exposures() -> pd.DataFrame:
    """读取所有 exposures_{year}.csv 并拼接。"""
    pattern = os.path.join(OUTPUT_DIR, "因子暴露", "暴露_*.csv")
    files = sorted(globmod.glob(pattern))
    if not files:
        raise FileNotFoundError(f"未找到因子暴露文件: {pattern}")
    dfs = []
    for f in files:
        df = pd.read_csv(f, parse_dates=["date"])
        dfs.append(df)
    combined = pd.concat(dfs, ignore_index=True)
    combined = combined.sort_values(["date", "InnerCode"]).reset_index(drop=True)
    return combined


def _compute_pairwise_corr(exposures: pd.DataFrame) -> pd.DataFrame:
    """逐日计算截面 Pearson 相关。"""
    pairs = list(combinations(FACTOR_LIST, 2))
    dates = sorted(exposures["date"].unique())

    records = []
    for dt in dates:
        sub = exposures[exposures["date"] == dt]
        for f1, f2 in pairs:
            s1 = sub[f1].values
            s2 = sub[f2].values
            mask = np.isfinite(s1) & np.isfinite(s2)
            if mask.sum() < 10:
                corr = np.nan
            else:
                corr = np.corrcoef(s1[mask], s2[mask])[0, 1]
            records.append({"date": dt, "pair": f"{f1}__{f2}", "corr": corr})

    return pd.DataFrame(records)


def _compute_autocorr(exposures: pd.DataFrame) -> pd.DataFrame:
    """逐日计算每个因子 t vs t-1 的 Spearman rank 相关。"""
    dates = sorted(exposures["date"].unique())
    records = []

    for i in range(1, len(dates)):
        dt_prev = dates[i - 1]
        dt_curr = dates[i]
        sub_prev = exposures[exposures["date"] == dt_prev].set_index("InnerCode")
        sub_curr = exposures[exposures["date"] == dt_curr].set_index("InnerCode")
        common = sub_prev.index.intersection(sub_curr.index)
        if len(common) < 10:
            continue
        for fac in FACTOR_LIST:
            v_prev = sub_prev.loc[common, fac].values
            v_curr = sub_curr.loc[common, fac].values
            mask = np.isfinite(v_prev) & np.isfinite(v_curr)
            if mask.sum() < 10:
                rho = np.nan
            else:
                from scipy.stats import spearmanr
                rho, _ = spearmanr(v_prev[mask], v_curr[mask])
            records.append({"date": dt_curr, "factor": fac, "autocorr": rho})

    return pd.DataFrame(records)


def plot_pairwise_corr(corr_df: pd.DataFrame) -> None:
    """截面 Pearson 相关时序图。"""
    pairs = sorted(corr_df["pair"].unique())
    n = len(pairs)
    ncols = 3
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(18, 3 * nrows), sharex=True)
    axes = axes.flatten()

    for i, pair in enumerate(pairs):
        ax = axes[i]
        sub = corr_df[corr_df["pair"] == pair].sort_values("date")
        ax.plot(sub["date"], sub["corr"], linewidth=0.5, color="steelblue")
        ax.axhline(0.5, color="red", linewidth=0.6, linestyle="--")
        ax.axhline(-0.5, color="red", linewidth=0.6, linestyle="--")
        ax.axhline(0, color="grey", linewidth=0.4, linestyle="--")
        f1, f2 = pair.split("__")
        mean_abs = sub["corr"].abs().mean()
        ax.set_title(f"{f1} × {f2}  (mean|r|={mean_abs:.2f})", fontsize=9)
        ax.set_ylabel("相关系数")
        ax.set_ylim(-1, 1)

    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("因子截面相关性时序", fontsize=14, y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "相关性_截面两两.png"), dpi=150)
    plt.show()


def plot_autocorr(autocorr_df: pd.DataFrame) -> None:
    """因子自相关 (t vs t-1 Spearman) 时序图。"""
    n = len(FACTOR_LIST)
    ncols = 2
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3 * nrows), sharex=True)
    axes = axes.flatten()

    for i, fac in enumerate(FACTOR_LIST):
        ax = axes[i]
        sub = autocorr_df[autocorr_df["factor"] == fac].sort_values("date")
        ax.plot(sub["date"], sub["autocorr"], linewidth=0.5, color="steelblue")
        ax.axhline(0.9, color="green", linewidth=0.6, linestyle="--", label="0.9 优秀")
        ax.axhline(0.8, color="orange", linewidth=0.6, linestyle="--", label="0.8 可接受")
        mean_val = sub["autocorr"].mean()
        ax.set_title(f"{fac} 自相关性 (Spearman, 均值={mean_val:.3f})")
        ax.set_ylabel("ρ")
        ax.set_ylim(0, 1.05)
        ax.legend(loc="lower right", fontsize=7)

    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "相关性_因子自相关.png"), dpi=150)
    plt.show()


def save_corr_summary(corr_df: pd.DataFrame) -> None:
    """保存汇总 CSV。"""
    pairs = sorted(corr_df["pair"].unique())
    rows = []
    for pair in pairs:
        sub = corr_df[corr_df["pair"] == pair]["corr"].dropna()
        abs_corr = sub.abs()
        rows.append({
            "因子对": pair.replace("__", " × "),
            "mean|corr|": abs_corr.mean(),
            "max|corr|": abs_corr.max(),
            "P95|corr|": abs_corr.quantile(0.95),
            ">0.5占比": (abs_corr > 0.5).mean(),
        })
    summary = pd.DataFrame(rows)
    out_path = os.path.join(PLOT_DIR, "相关性_汇总.csv")
    summary.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\n[相关性] 汇总已保存至 {out_path}")
    print(summary.to_string(index=False))


def main() -> None:
    os.makedirs(PLOT_DIR, exist_ok=True)
    exposures = _load_all_exposures()

    print("[相关性] 计算截面两两相关...")
    corr_df = _compute_pairwise_corr(exposures)
    plot_pairwise_corr(corr_df)

    print("[相关性] 计算因子自相关...")
    autocorr_df = _compute_autocorr(exposures)
    plot_autocorr(autocorr_df)

    save_corr_summary(corr_df)

    print(f"[相关性] 图表已保存至 {PLOT_DIR}")


if __name__ == "__main__":
    main()
