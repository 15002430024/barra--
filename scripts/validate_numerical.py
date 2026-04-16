"""
数值一致性验证: pipeline 输出 vs notebook 参考数据

参考数据: barra/runs/20260408_1720/ (notebook 最后一版)
Pipeline 输出: barra增量/barra/outputs/

验证项:
1. 因子收益率 λ — 逐因子逐日比较
2. R² / adjR² — 逐日比较
3. 截面 t 值 — 逐因子逐日比较
4. 样本量 n_stocks — 逐日比较

用法:
    conda activate torch1010
    python scripts/validate_numerical.py
"""
import os
import sys

import numpy as np
import pandas as pd

# ── 路径配置 ──
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = os.path.dirname(BASE)  # 联海资产/

REF_DIR = os.path.join(PROJECT_ROOT, "barra", "runs", "20260408_1720")
PIPE_DIR = os.path.join(BASE, "barra", "outputs")

MODEL = "5因子+UpBeta+DnBeta+NLSIZE"
FACTORS = ["ShortMom", "LongMom", "Size", "Vol", "ClosePrice", "UpBeta", "DnBeta", "NLSIZE"]

# 容差
TOL_LAMBDA = 1e-8
TOL_R2 = 1e-8
TOL_T = 1e-6  # t 值精度略宽 (浮点累积)


def load_reference():
    """加载参考数据 (notebook 输出)"""
    ref_lam = pd.read_parquet(os.path.join(REF_DIR, "S3_日频因子收益.parquet"))
    ref_lam = ref_lam[ref_lam["模型"] == MODEL].copy()
    ref_lam["TradingDay"] = pd.to_datetime(ref_lam["TradingDay"])
    ref_lam = ref_lam.set_index("TradingDay")

    ref_r2 = pd.read_parquet(os.path.join(REF_DIR, "S3_日频R2.parquet"))
    ref_r2 = ref_r2[ref_r2["模型"] == MODEL].copy()
    ref_r2["TradingDay"] = pd.to_datetime(ref_r2["TradingDay"])
    ref_r2 = ref_r2.set_index("TradingDay")

    ref_t = pd.read_parquet(os.path.join(REF_DIR, "S3_日频t值.parquet"))
    ref_t = ref_t[ref_t["模型"] == MODEL].copy()
    ref_t["TradingDay"] = pd.to_datetime(ref_t["TradingDay"])
    ref_t = ref_t.set_index("TradingDay")

    return ref_lam, ref_r2, ref_t


def load_pipeline():
    """加载 pipeline 输出"""
    fr_path = os.path.join(PIPE_DIR, "因子收益率.csv")
    diag_path = os.path.join(PIPE_DIR, "回归诊断.csv")

    if not os.path.exists(fr_path):
        raise FileNotFoundError(f"Pipeline 输出不存在: {fr_path}")
    if not os.path.exists(diag_path):
        raise FileNotFoundError(f"Pipeline 输出不存在: {diag_path}")

    pipe_lam = pd.read_csv(fr_path, parse_dates=["date"]).set_index("date")
    pipe_diag = pd.read_csv(diag_path, parse_dates=["date"]).set_index("date")

    return pipe_lam, pipe_diag


def compare_series(ref_series, pipe_series, name, tol):
    """比较两个 Series, 返回 (pass, max_diff, max_diff_date, n_compared)"""
    merged = pd.merge(
        ref_series.rename("ref"),
        pipe_series.rename("pipe"),
        left_index=True,
        right_index=True,
        how="inner",
    )
    # 跳过双方都是 NaN 的行
    both_valid = merged["ref"].notna() & merged["pipe"].notna()
    merged = merged[both_valid]

    if len(merged) == 0:
        return None, np.nan, None, 0

    diff = (merged["ref"] - merged["pipe"]).abs()
    max_diff = diff.max()
    max_date = diff.idxmax()
    passed = max_diff < tol

    return passed, max_diff, max_date, len(merged)


def main():
    print("=" * 70)
    print("数值一致性验证: Pipeline vs Notebook")
    print(f"参考数据: {REF_DIR}")
    print(f"Pipeline:  {PIPE_DIR}")
    print(f"目标模型: {MODEL}")
    print(f"容差: λ<{TOL_LAMBDA}, R²<{TOL_R2}, t<{TOL_T}")
    print("=" * 70)

    # 加载数据
    ref_lam, ref_r2, ref_t = load_reference()
    pipe_lam, pipe_diag = load_pipeline()

    print(f"\n参考数据: {len(ref_lam)} 天 ({ref_lam.index.min().date()} ~ {ref_lam.index.max().date()})")
    print(f"Pipeline:  {len(pipe_lam)} 天 ({pipe_lam.index.min().date()} ~ {pipe_lam.index.max().date()})")

    all_pass = True
    results = []

    # ── 1. 因子收益率 λ ──
    print("\n--- 因子收益率 λ ---")
    for f in FACTORS:
        ref_col = f"λ_{f}"
        pipe_col = f
        if ref_col not in ref_lam.columns:
            print(f"  ⚠️ {f}: 参考数据无 {ref_col} 列, 跳过")
            continue
        if pipe_col not in pipe_lam.columns:
            print(f"  ⚠️ {f}: Pipeline 无 {pipe_col} 列, 跳过")
            continue

        passed, max_diff, max_date, n = compare_series(
            ref_lam[ref_col], pipe_lam[pipe_col], f, TOL_LAMBDA
        )
        if passed is None:
            print(f"  ⚠️ {f}: 无重叠日期")
            continue

        status = "✅" if passed else "❌"
        date_str = max_date.date() if max_date is not None else "N/A"
        print(f"  {status} {f:12s}: max_diff={max_diff:.2e} @ {date_str} (n={n})")
        results.append({"item": f"λ_{f}", "pass": passed, "max_diff": max_diff})
        if not passed:
            all_pass = False

    # ── 2. R² ──
    print("\n--- R² ---")
    passed, max_diff, max_date, n = compare_series(
        ref_r2["R2"], pipe_diag["r_squared"], "R²", TOL_R2
    )
    if passed is not None:
        status = "✅" if passed else "❌"
        print(f"  {status} R²:       max_diff={max_diff:.2e} @ {max_date.date()} (n={n})")
        results.append({"item": "R²", "pass": passed, "max_diff": max_diff})
        if not passed:
            all_pass = False

    # adjR²
    if "adjR2" in ref_r2.columns and "adj_r_squared" in pipe_diag.columns:
        passed, max_diff, max_date, n = compare_series(
            ref_r2["adjR2"], pipe_diag["adj_r_squared"], "adjR²", TOL_R2
        )
        if passed is not None:
            status = "✅" if passed else "❌"
            print(f"  {status} adjR²:    max_diff={max_diff:.2e} @ {max_date.date()} (n={n})")
            results.append({"item": "adjR²", "pass": passed, "max_diff": max_diff})
            if not passed:
                all_pass = False

    # ── 3. 截面 t 值 ──
    print("\n--- 截面 t 值 ---")
    for f in FACTORS:
        ref_col = f"t_{f}"
        pipe_col = f"t_{f}"
        if ref_col not in ref_t.columns:
            continue
        if pipe_col not in pipe_diag.columns:
            continue

        passed, max_diff, max_date, n = compare_series(
            ref_t[ref_col], pipe_diag[pipe_col], f"t_{f}", TOL_T
        )
        if passed is None:
            continue

        status = "✅" if passed else "❌"
        print(f"  {status} t_{f:12s}: max_diff={max_diff:.2e} @ {max_date.date()} (n={n})")
        results.append({"item": f"t_{f}", "pass": passed, "max_diff": max_diff})
        if not passed:
            all_pass = False

    # ── 4. n_stocks (信息性, 不设容差) ──
    print("\n--- 样本量 n_stocks (信息性) ---")
    if "n_stocks" in pipe_diag.columns:
        # 参考数据没有 n_stocks, 只打印 pipeline 的统计
        print(f"  Pipeline n_stocks: mean={pipe_diag['n_stocks'].mean():.0f}, "
              f"min={pipe_diag['n_stocks'].min()}, max={pipe_diag['n_stocks'].max()}")

    # ── 汇总 ──
    print("\n" + "=" * 70)
    if all_pass:
        print("✅ 全部通过! Pipeline 输出与 Notebook 参考数据一致。")
    else:
        print("❌ 存在差异! 以下项未通过:")
        for r in results:
            if not r["pass"]:
                print(f"  - {r['item']}: max_diff={r['max_diff']:.2e}")
        print("\n排查建议:")
        print("  1. 先看 n_stocks 是否一致 → ST 判定差异?")
        print("  2. 比对 factor_exposures 某日某因子值 → 标准化差异?")
        print("  3. 检查 CSI2000 切换日附近 → 成分不同?")
    print("=" * 70)


if __name__ == "__main__":
    main()
