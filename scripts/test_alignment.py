"""
对齐测试: 用 notebook 完全相同的输入数据跑 pipeline, 对比输出

步骤:
1. 从 notebook 的本地 parquet 构建 pipeline 的 cache (不走 DB)
2. 调用 pipeline 的 load_cache + run_pipeline
3. 对比 pipeline 输出与 notebook 参考值 (runs/20260408_1720/)

用法:
    conda activate torch1010
    cd 联海资产/barra增量
    python scripts/test_alignment.py
"""
import os
import sys
import json
import shutil
import time

import numpy as np
import pandas as pd

# 设置路径
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)  # barra增量/
PROJECT_DIR = os.path.dirname(BASE_DIR)  # 联海资产/

sys.path.insert(0, BASE_DIR)

from barra import config
from barra import config as cfg
from barra.data.loader import load_cache, _build_st_daily, _build_membership_matrix, CSI2000_SWITCH_DATE
from barra.pipeline import run_pipeline

# ── notebook 数据路径 ──
NB_DIR = os.path.join(PROJECT_DIR, "barra")
MARKET_PARQUET = os.path.join(NB_DIR, "market_data_2014.parquet")
FILTER_PARQUET = os.path.join(NB_DIR, "market_filter_fields.parquet")
ST_PARQUET = os.path.join(NB_DIR, "st_ipo_data.parquet")
LISTED_PARQUET = os.path.join(NB_DIR, "listed_state.parquet")
INDEX_BASIC_PARQUET = os.path.join(NB_DIR, "index_basic_info.parquet")
INDEX_COMP_PARQUET = os.path.join(NB_DIR, "index_components.parquet")

# ── 参考数据 ──
REF_DIR = os.path.join(NB_DIR, "runs", "20260408_1720")

# ── 因子列表 (pipeline 的 8 因子模型) ──
FACTORS = ["ShortMom", "LongMom", "Size", "Vol", "ClosePrice", "UpBeta", "DnBeta", "NLSIZE"]


def build_cache_from_notebook():
    """
    从 notebook 的本地 parquet 构建 pipeline 所需的 cache dict。
    不经过 loader.py 的 init_cache/load_cache, 直接用 notebook 的原始数据。
    """
    print("=" * 60)
    print("从 notebook parquet 构建 cache...")
    print("=" * 60)
    t0 = time.time()

    # 1. 行情基础数据
    print("  加载行情基础数据...")
    df_base = pd.read_parquet(MARKET_PARQUET)
    df_base["TradingDay"] = pd.to_datetime(df_base["TradingDay"])

    # 2. 过滤字段
    print("  加载过滤字段...")
    df_filter = pd.read_parquet(FILTER_PARQUET)
    df_filter["TradingDay"] = pd.to_datetime(df_filter["TradingDay"])

    # 3. 合并
    df = df_base.merge(df_filter, on=["TradingDay", "InnerCode"], how="left")
    df["AdjPrice"] = df["ClosePrice"] * df["AdjFactor"]

    # 4. Pivot 宽表
    print("  Pivot 宽表...")
    price = df.pivot(index="TradingDay", columns="InnerCode", values="AdjPrice").sort_index()
    close = df.pivot(index="TradingDay", columns="InnerCode", values="ClosePrice").sort_index()
    mva = df.pivot(index="TradingDay", columns="InnerCode", values="MVAFloat").sort_index()
    trade_status = df.pivot(index="TradingDay", columns="InnerCode", values="TradeStatus").sort_index()
    ipo_days = df.pivot(index="TradingDay", columns="InnerCode", values="IpoDateCount").sort_index()
    swing_status = df.pivot(index="TradingDay", columns="InnerCode", values="SwingStatus").sort_index()

    tradedates = price.index
    inner_codes = price.columns

    # 对数收益率
    log_ret = np.log(price / price.shift(1))
    log_ret = log_ret.replace([np.inf, -np.inf], np.nan)

    # 5. ST 数据 — 直接用 notebook 的 st_ipo_data.parquet
    print("  加载 ST 数据 (notebook 原始)...")
    st_df = pd.read_parquet(ST_PARQUET)
    st_df["TradingDay"] = pd.to_datetime(st_df["TradingDay"])
    st_df["is_st"] = st_df["SecuAbbr"].str.contains("ST", case=False, na=False).astype(int)
    is_st = st_df.pivot(index="TradingDay", columns="InnerCode", values="is_st").sort_index()
    is_st = is_st.reindex(columns=inner_codes, fill_value=0).reindex(index=tradedates, fill_value=0)

    # 6. ListedState
    print("  加载 ListedState...")
    listed_df = pd.read_parquet(LISTED_PARQUET)
    inner_to_listed = listed_df.set_index("InnerCode")["ListedState"].to_dict()
    listed_ok = np.array([inner_to_listed.get(c, 0) in (1, 5) for c in inner_codes])

    # 7. 指数成分
    print("  加载指数成分...")
    index_basic_df = pd.read_parquet(INDEX_BASIC_PARQUET)
    comp_df = pd.read_parquet(INDEX_COMP_PARQUET)
    comp_df["InDate"] = pd.to_datetime(comp_df["InDate"])
    comp_df["OutDate"] = pd.to_datetime(comp_df["OutDate"])

    inner_to_secu = index_basic_df.set_index("InnerCode")["SecuCode"].to_dict()

    _ic = cfg.INDEX_CODES
    idx_300 = [ic for ic, sc in inner_to_secu.items() if sc == _ic["CSI300"]][0]
    idx_500 = [ic for ic, sc in inner_to_secu.items() if sc == _ic["CSI500"]][0]
    idx_1000 = [ic for ic, sc in inner_to_secu.items() if sc == _ic["CSI1000"]][0]
    idx_2000_old = [ic for ic, sc in inner_to_secu.items() if sc == cfg.INDEX_CODES["CSI2000_OLD"]][0]
    idx_2000_new = [ic for ic, sc in inner_to_secu.items() if sc == cfg.INDEX_CODES["CSI2000_NEW"]][0]

    is_csi300 = _build_membership_matrix(comp_df, idx_300, tradedates, inner_codes)
    is_csi500 = _build_membership_matrix(comp_df, idx_500, tradedates, inner_codes)
    is_csi1000 = _build_membership_matrix(comp_df, idx_1000, tradedates, inner_codes)

    is_csi2000_old = _build_membership_matrix(comp_df, idx_2000_old, tradedates, inner_codes)
    is_csi2000_new = _build_membership_matrix(comp_df, idx_2000_new, tradedates, inner_codes)
    switch_mask = tradedates >= CSI2000_SWITCH_DATE
    is_csi2000 = is_csi2000_old.copy()
    is_csi2000.loc[switch_mask] = is_csi2000_new.loc[switch_mask].values

    elapsed = time.time() - t0
    print(f"  完成! 矩阵: {price.shape[0]} 天 × {price.shape[1]} 股票, 耗时 {elapsed:.1f}s")

    return {
        "price": price,
        "close": close,
        "mva": mva,
        "log_ret": log_ret,
        "trade_status": trade_status,
        "ipo_days": ipo_days,
        "swing_status": swing_status,
        "is_st": is_st,
        "listed_ok": listed_ok,
        "is_csi300": is_csi300,
        "is_csi500": is_csi500,
        "is_csi1000": is_csi1000,
        "is_csi2000": is_csi2000,
        "tradedates": tradedates.tolist(),
        "inner_codes": inner_codes,
    }


def load_reference():
    """加载 notebook 参考数据"""
    model = "5因子+UpBeta+DnBeta+NLSIZE"

    ref_lam = pd.read_parquet(os.path.join(REF_DIR, "S3_日频因子收益.parquet"))
    ref_lam = ref_lam[ref_lam["模型"] == model].copy()
    ref_lam["TradingDay"] = pd.to_datetime(ref_lam["TradingDay"])
    ref_lam = ref_lam.set_index("TradingDay")

    ref_r2 = pd.read_parquet(os.path.join(REF_DIR, "S3_日频R2.parquet"))
    ref_r2 = ref_r2[ref_r2["模型"] == model].copy()
    ref_r2["TradingDay"] = pd.to_datetime(ref_r2["TradingDay"])
    ref_r2 = ref_r2.set_index("TradingDay")

    ref_t = pd.read_parquet(os.path.join(REF_DIR, "S3_日频t值.parquet"))
    ref_t = ref_t[ref_t["模型"] == model].copy()
    ref_t["TradingDay"] = pd.to_datetime(ref_t["TradingDay"])
    ref_t = ref_t.set_index("TradingDay")

    return ref_lam, ref_r2, ref_t


def validate(pipe_lam, pipe_diag, ref_lam, ref_r2, ref_t):
    """对比 pipeline 输出与参考值"""
    print("\n" + "=" * 60)
    print("数值对比")
    print("=" * 60)

    all_pass = True

    # λ 对比
    print("\n--- 因子收益率 λ ---")
    for f in FACTORS:
        ref_col = f"λ_{f}"
        if ref_col not in ref_lam.columns or f not in pipe_lam.columns:
            print(f"  ⚠️ {f}: 列缺失, 跳过")
            continue

        merged = pd.merge(
            ref_lam[[ref_col]].rename(columns={ref_col: "ref"}),
            pipe_lam[[f]].rename(columns={f: "pipe"}),
            left_index=True, right_index=True, how="inner",
        )
        both_valid = merged["ref"].notna() & merged["pipe"].notna()
        merged = merged[both_valid]
        if len(merged) == 0:
            print(f"  ⚠️ {f}: 无重叠有效日期")
            continue

        diff = (merged["ref"] - merged["pipe"]).abs()
        max_diff = diff.max()
        max_date = diff.idxmax()
        mean_diff = diff.mean()
        ok = max_diff < 1e-8
        status = "✅" if ok else "❌"
        print(f"  {status} {f:12s}: max={max_diff:.2e} mean={mean_diff:.2e} @ {max_date.date()} (n={len(merged)})")
        if not ok:
            all_pass = False
            # 打印最大差异日的详细值
            print(f"       ref={merged.loc[max_date, 'ref']:.12f}  pipe={merged.loc[max_date, 'pipe']:.12f}")

    # R² 对比
    print("\n--- R² ---")
    merged = pd.merge(
        ref_r2[["R2"]].rename(columns={"R2": "ref"}),
        pipe_diag[["r_squared"]].rename(columns={"r_squared": "pipe"}),
        left_index=True, right_index=True, how="inner",
    )
    both_valid = merged["ref"].notna() & merged["pipe"].notna()
    merged = merged[both_valid]
    if len(merged) > 0:
        diff = (merged["ref"] - merged["pipe"]).abs()
        max_diff = diff.max()
        max_date = diff.idxmax()
        ok = max_diff < 1e-8
        status = "✅" if ok else "❌"
        print(f"  {status} R²:       max={max_diff:.2e} @ {max_date.date()} (n={len(merged)})")
        if not ok:
            all_pass = False

    # t 值对比
    print("\n--- 截面 t 值 ---")
    for f in FACTORS:
        ref_col = f"t_{f}"
        pipe_col = f"t_{f}"
        if ref_col not in ref_t.columns or pipe_col not in pipe_diag.columns:
            continue

        merged = pd.merge(
            ref_t[[ref_col]].rename(columns={ref_col: "ref"}),
            pipe_diag[[pipe_col]].rename(columns={pipe_col: "pipe"}),
            left_index=True, right_index=True, how="inner",
        )
        both_valid = merged["ref"].notna() & merged["pipe"].notna()
        merged = merged[both_valid]
        if len(merged) == 0:
            continue
        diff = (merged["ref"] - merged["pipe"]).abs()
        max_diff = diff.max()
        max_date = diff.idxmax()
        ok = max_diff < 1e-6
        status = "✅" if ok else "❌"
        print(f"  {status} t_{f:12s}: max={max_diff:.2e} @ {max_date.date()} (n={len(merged)})")
        if not ok:
            all_pass = False

    # n_stocks
    print("\n--- 样本量 ---")
    print(f"  Pipeline n_stocks: mean={pipe_diag['n_stocks'].mean():.0f}, "
          f"min={int(pipe_diag['n_stocks'].min())}, max={int(pipe_diag['n_stocks'].max())}")

    print("\n" + "=" * 60)
    if all_pass:
        print("✅ 全部通过! Pipeline 与 Notebook 计算逻辑完全一致。")
    else:
        print("❌ 存在差异, 需排查。")
    print("=" * 60)
    return all_pass


def main():
    # 清空 pipeline 输出目录
    output_dir = config.OUTPUT_DIR
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "残差"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "因子暴露"), exist_ok=True)
    os.makedirs(config.PLOT_DIR, exist_ok=True)

    # 1. 构建 cache (从 notebook parquet, 不走 DB)
    cache = build_cache_from_notebook()

    # 2. 跑 pipeline
    print("\n" + "=" * 60)
    print("运行 pipeline...")
    print("=" * 60)
    run_pipeline(cache)

    # 3. 加载 pipeline 输出
    pipe_lam = pd.read_csv(
        os.path.join(output_dir, "因子收益率.csv"), parse_dates=["date"]
    ).set_index("date")
    pipe_diag = pd.read_csv(
        os.path.join(output_dir, "回归诊断.csv"), parse_dates=["date"]
    ).set_index("date")

    print(f"\nPipeline 输出: {len(pipe_lam)} 天")

    # 4. 加载参考值
    ref_lam, ref_r2, ref_t = load_reference()
    print(f"参考数据: {len(ref_lam)} 天")

    # 5. 对比
    validate(pipe_lam, pipe_diag, ref_lam, ref_r2, ref_t)


if __name__ == "__main__":
    main()
