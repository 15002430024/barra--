"""
Barra 多因子风险模型 — 主入口: 每日运行的编排脚本

用法:
    python pipeline.py --init --start 2014-01-01   # 首次初始化
    python pipeline.py                              # 日常增量
    python pipeline.py --plot                       # 画图
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

# 将 barra/ 的父目录加入 sys.path, 使 `from barra import ...` 可用
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from barra import config
from barra.data.loader import init_cache, update_cache, load_cache
from barra.factors import common, short_mom, long_mom, size, vol, close_price, updn_beta, nlsize
from barra.regression.cross_sectional import run_ols


# ---------------------------------------------------------------------------
# 输出文件路径
# ---------------------------------------------------------------------------

def _factor_returns_path():
    return os.path.join(config.OUTPUT_DIR, "因子收益率.csv")


def _diagnostics_path():
    return os.path.join(config.OUTPUT_DIR, "回归诊断.csv")


def _residuals_path(year: int):
    return os.path.join(config.OUTPUT_DIR, "残差", f"残差_{year}.csv")


def _exposures_path(year: int):
    return os.path.join(config.OUTPUT_DIR, "因子暴露", f"暴露_{year}.csv")


# ---------------------------------------------------------------------------
# 读取已计算的最后日期
# ---------------------------------------------------------------------------

def _get_last_date_from_csv(path: str) -> pd.Timestamp:
    """读取单个 CSV 的最后日期"""
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, usecols=["date"], parse_dates=["date"])
    if len(df) == 0:
        return None
    return df["date"].max()


def _get_last_computed_date() -> pd.Timestamp:
    """
    取所有输出文件中最小的最后日期, 保证所有文件都写到了同一天。
    如果某个文件缺失则视为从未计算过。
    """
    dates = []
    for path in [_factor_returns_path(), _diagnostics_path()]:
        d = _get_last_date_from_csv(path)
        if d is None:
            return None
        dates.append(d)
    # 取最小值: 确保所有文件都至少写到了这一天
    return min(dates)


# ---------------------------------------------------------------------------
# 追加写入 CSV
# ---------------------------------------------------------------------------

def _sort_csv_desc(path: str):
    """读取 CSV, 按 date 列降序排序 (最新在前), 覆盖写回"""
    if not os.path.exists(path):
        return
    df = pd.read_csv(path)
    if "date" not in df.columns or len(df) == 0:
        return
    df["date"] = pd.to_datetime(df["date"])
    df.sort_values("date", ascending=False, inplace=True)
    df.to_csv(path, index=False)


def _append_csv(path: str, row_dict: dict, write_header: bool):
    """追加一行到 CSV"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df = pd.DataFrame([row_dict])
    df.to_csv(path, mode="a", header=write_header, index=False)


def _append_residuals(date: pd.Timestamp, inner_codes_subset, residuals: np.ndarray):
    """追加当日残差到按年分文件"""
    year = date.year
    path = _residuals_path(year)
    write_header = not os.path.exists(path)

    rows = pd.DataFrame({
        "date": date,
        "InnerCode": inner_codes_subset,
        "epsilon": residuals,
    })
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rows.to_csv(path, mode="a", header=write_header, index=False)


def _append_exposures(date: pd.Timestamp, inner_codes, exposure_dict: dict):
    """追加当日因子暴露到按年分文件"""
    year = date.year
    path = _exposures_path(year)
    write_header = not os.path.exists(path)

    row = {"date": date, "InnerCode": inner_codes}
    row.update(exposure_dict)
    df = pd.DataFrame(row)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, mode="a", header=write_header, index=False)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def run_pipeline(cache: dict):
    """
    核心编排: 确定待计算日期 → 逐日算因子 → 回归 → 追加结果

    Args:
        cache: load_cache() 返回的数据字典
    """
    # 解包数据
    price_np = cache["price"].values
    close_np = cache["close"].values
    mva_np = cache["mva"].values
    ret_np = cache["log_ret"].values
    trade_status = cache["trade_status"].values
    ipo_days_arr = cache["ipo_days"].values
    swing_status = cache["swing_status"].values
    is_st_arr = cache["is_st"].values
    listed_ok = cache["listed_ok"]
    is_csi300 = cache["is_csi300"].values
    is_csi500 = cache["is_csi500"].values
    is_csi1000 = cache["is_csi1000"].values
    is_csi2000 = cache["is_csi2000"].values
    tradedates = cache["tradedates"]
    inner_codes = cache["inner_codes"]

    T, N = ret_np.shape

    # ── Step 1: 确定待计算日期 ──
    last_computed = _get_last_computed_date()
    regression_start = pd.Timestamp(config.REGRESSION_START)

    # 找到回归起始日在 tradedates 中的位置
    warmup = next(
        (i for i, d in enumerate(tradedates) if d >= regression_start), None
    )
    if warmup is None:
        raise ValueError(f"数据中没有 >= {config.REGRESSION_START} 的日期")

    # Beta 需要 241 天热身, 因子取 t-2
    min_history = config.BETA_WINDOW - 1
    if warmup - 2 < min_history:
        raise ValueError(
            f"数据不足: warmup={warmup}, t-2={warmup-2}, "
            f"需要 >= {min_history} (Beta 热身)"
        )

    if last_computed is not None:
        new_dates = [
            (i, d) for i, d in enumerate(tradedates)
            if d > last_computed and i >= warmup
        ]
    else:
        new_dates = [(i, d) for i, d in enumerate(tradedates) if i >= warmup]

    if not new_dates:
        print("已是最新, 无需计算")
        return

    print(f"待计算: {len(new_dates)} 个交易日")
    print(f"  起始: {new_dates[0][1].date()}")
    print(f"  截止: {new_dates[-1][1].date()}")

    # ── Step 2: 预计算全历史市场收益率 ──
    print("预计算市场收益率...")
    mkt_ret_arr = np.full(T, np.nan)
    for t in range(T):
        mkt_ret_arr[t] = common.market_return(ret_np[t], mva_np[t])
    n_valid_mkt = np.sum(~np.isnan(mkt_ret_arr))
    print(f"  市场收益率: {n_valid_mkt}/{T} 天有效")

    # ── Step 3: 预计算全历史 Vol 权重 (模块内缓存) ──
    # Vol 权重在模块内按需初始化, 无需额外操作

    # ── Step 4: 判断是否需要写 CSV header ──
    fr_header = not os.path.exists(_factor_returns_path())
    diag_header = not os.path.exists(_diagnostics_path())

    # ── Step 5: 逐日计算 ──
    t_start = time.time()
    factor_names = config.FACTOR_LIST

    for day_count, (pos, date) in enumerate(new_dates):
        # ---- 幂等性: 跳过已写入的日期 ----
        # (已在 new_dates 构建时通过 last_computed 过滤)

        # ---- 5a. 回归: 因子取 t-2, 收益率取 t ----
        t_minus_2 = pos - 2
        if t_minus_2 < 0:
            continue

        # t-2 日的因子原始值
        raw_sm_t2 = short_mom.compute(t_minus_2, price_np)
        raw_lm_t2 = long_mom.compute(t_minus_2, price_np)
        raw_sz_t2 = size.compute(t_minus_2, mva_np)
        raw_vol_t2 = vol.compute(t_minus_2, ret_np)
        raw_cp_t2 = close_price.compute(t_minus_2, close_np)
        ub_t2, db_t2 = updn_beta.compute(t_minus_2, ret_np, mkt_ret_arr)

        # t-2 日标准化 (Size 先于 NLSIZE)
        std_sz_t2 = common.zscore_winsorize(raw_sz_t2)
        std_sm_t2 = common.zscore_winsorize(raw_sm_t2)
        std_lm_t2 = common.zscore_winsorize(raw_lm_t2)
        std_vol_t2 = common.zscore_winsorize(raw_vol_t2)
        std_cp_t2 = common.zscore_winsorize(raw_cp_t2)
        std_ub_t2 = common.zscore_winsorize(ub_t2)
        std_db_t2 = common.zscore_winsorize(db_t2)

        # t-2 日 CSI3800 mask (用于 NLSIZE)
        base_mask_t2 = (
            listed_ok
            & (trade_status[t_minus_2] == 1)
            & (ipo_days_arr[t_minus_2] >= config.MIN_IPO_DAYS)
            & (swing_status[t_minus_2] == 1)
            & (~is_st_arr[t_minus_2].astype(bool))
        )
        csi3800_mask_t2 = base_mask_t2 & (
            is_csi300[t_minus_2] | is_csi500[t_minus_2]
            | is_csi1000[t_minus_2] | is_csi2000[t_minus_2]
        )
        std_nl_t2 = nlsize.compute(t_minus_2, std_sz_t2, csi3800_mask_t2)

        # 构建 t-2 因子暴露矩阵
        exposure_t2 = {
            "ShortMom": std_sm_t2,
            "LongMom": std_lm_t2,
            "Size": std_sz_t2,
            "Vol": std_vol_t2,
            "ClosePrice": std_cp_t2,
            "UpBeta": std_ub_t2,
            "DnBeta": std_db_t2,
            "NLSIZE": std_nl_t2,
        }

        X_all = np.column_stack([exposure_t2[f] for f in factor_names])  # (N, k)
        y = ret_np[pos]  # (N,) 收益率 t 日

        # ---- 样本池: 与 notebook Cell 15 一致 ----
        # universe_mask: TradeStatus/IPO/Swing/ST 取 t 日 (收益率当日)
        # CSI3800: universe_mask & 成分股取 t-2 日
        universe_mask = (
            listed_ok
            & (trade_status[pos] == 1)
            & (ipo_days_arr[pos] >= config.MIN_IPO_DAYS)
            & (swing_status[pos] == 1)
            & (~is_st_arr[pos].astype(bool))
        )
        pool_mask = universe_mask & (
            is_csi300[t_minus_2] | is_csi500[t_minus_2]
            | is_csi1000[t_minus_2] | is_csi2000[t_minus_2]
        )

        # 剔除 y 或 X 任一列为 NaN 的行
        valid = pool_mask & ~np.isnan(y) & ~np.isnan(X_all).any(axis=1)
        n_valid = valid.sum()

        if n_valid < 50:
            continue

        y_sub = y[valid]
        X_sub = X_all[valid]
        codes_sub = inner_codes[valid]

        # ---- 5e. OLS 回归 (fail-fast + 上下文包装) ----
        try:
            result = run_ols(y_sub, X_sub, factor_names)
        except Exception as e:
            raise RuntimeError(
                f"run_ols 失败: date={date.date()}, pos={pos}, "
                f"n_valid={int(n_valid)}, factors={factor_names}"
            ) from e

        # ---- 5f. 追加结果到 CSV ----
        # factor_returns.csv
        fr_row = {"date": date.strftime("%Y-%m-%d")}
        fr_row.update(result["lambdas"])
        _append_csv(_factor_returns_path(), fr_row, write_header=fr_header)
        fr_header = False

        # diagnostics.csv
        diag_row = {
            "date": date.strftime("%Y-%m-%d"),
            "r_squared": result["r_squared"],
            "adj_r_squared": result["adj_r_squared"],
            "n_stocks": result["n_stocks"],
            "f_stat": result["f_stat"],
            "cond_xtx": result["cond_xtx"],
            "rank_x": result["rank_x"],
            "status": result["status"],
        }
        for name in factor_names:
            diag_row[f"t_{name}"] = result["t_stats"].get(name, np.nan)
        _append_csv(_diagnostics_path(), diag_row, write_header=diag_header)
        diag_header = False

        # residuals
        _append_residuals(date, codes_sub.values, result["residuals"])

        # factor_exposures: 保存 t-2 日暴露 (与回归输入一致)
        _append_exposures(date, inner_codes.values, exposure_t2)

        # ---- 打印摘要 ----
        if day_count % 50 == 0 or day_count == len(new_dates) - 1:
            elapsed = time.time() - t_start
            speed = (day_count + 1) / elapsed if elapsed > 0 else 0
            lam_str = ", ".join(
                f"{f}={result['lambdas'][f]:.5f}" for f in factor_names[:3]
            )
            print(
                f"  [{day_count+1}/{len(new_dates)}] {date.date()}: "
                f"R²={result['r_squared']:.3f}, n={result['n_stocks']}, "
                f"{lam_str}... ({speed:.1f} 天/s)"
            )

    elapsed = time.time() - t_start
    print(f"\n完成! 共计算 {len(new_dates)} 天, 耗时 {elapsed:.0f}s")

    # ── Step 6: 所有 CSV 按日期降序排列 (最新在前) ──
    _sort_csv_desc(_factor_returns_path())
    _sort_csv_desc(_diagnostics_path())
    for year in range(new_dates[0][1].year, new_dates[-1][1].year + 1):
        _sort_csv_desc(_residuals_path(year))
        _sort_csv_desc(_exposures_path(year))


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Barra 多因子风险模型增量管线")
    parser.add_argument("--init", action="store_true", help="首次初始化 (拉全量行情)")
    parser.add_argument("--start", type=str, default=None,
                        help="初始化起始日期 (默认 config.DATA_START)")
    parser.add_argument("--plot", action="store_true", help="画图模式")
    args = parser.parse_args()

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    os.makedirs(os.path.join(config.OUTPUT_DIR, "残差"), exist_ok=True)
    os.makedirs(os.path.join(config.OUTPUT_DIR, "因子暴露"), exist_ok=True)
    os.makedirs(config.PLOT_DIR, exist_ok=True)

    if args.plot:
        from barra.plotting import factor_returns as plot_fr
        from barra.plotting import diagnostics as plot_diag
        from barra.plotting import correlation as plot_corr
        from barra.plotting import residuals as plot_resid
        plot_fr.main()
        plot_diag.main()
        plot_corr.main()
        plot_resid.main()
        return

    if args.init:
        init_cache(args.start)

    # 增量更新数据
    new_last = update_cache()
    if new_last is None and not args.init:
        # 数据无更新, 但可能 outputs 还没跑完
        pass

    # 加载缓存并运行回归
    cache = load_cache()
    run_pipeline(cache)


if __name__ == "__main__":
    main()
