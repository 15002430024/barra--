"""
数据层: SQL Server 数据拉取 (初始化 + 增量) + 本地 parquet 缓存管理

缓存结构:
    cache/
    ├── market_daily.parquet     # 长表: TradingDay, InnerCode, ClosePrice, AdjFactor, MVAFloat, ...
    ├── st_daily.parquet         # 长表: TradingDay, InnerCode, SecuAbbr
    ├── listed_state.parquet     # SecuMain: InnerCode, ListedState
    ├── index_basic.parquet      # 指数基本信息
    ├── index_comp.parquet       # 指数成分: IndexInnerCode, InnerCode, InDate, OutDate
    └── meta.json                # {"last_date": "2026-04-09"}
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pymssql

from barra import config


# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------

def _connect_quant():
    return pymssql.connect(
        config.QUANT_DB_HOST, config.QUANT_DB_USER,
        config.QUANT_DB_PASS, config.QUANT_DB_NAME,
        timeout=300,
    )


def _connect_jydb():
    return pymssql.connect(
        config.JYDB_HOST, config.JYDB_USER,
        config.JYDB_PASS, config.JYDB_NAME,
        timeout=120,
    )


def _meta_path():
    return os.path.join(config.CACHE_DIR, "meta.json")


def _read_meta():
    p = _meta_path()
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def _write_meta(last_date: str):
    os.makedirs(config.CACHE_DIR, exist_ok=True)
    with open(_meta_path(), "w") as f:
        json.dump({"last_date": last_date}, f)


# ---------------------------------------------------------------------------
# 行情数据拉取
# ---------------------------------------------------------------------------

def _fetch_market(conn, start_date: str, end_date: str = None) -> pd.DataFrame:
    """从 Quant.Factor.MarketInfoNew 拉取行情数据 (分年拉取避免超时)"""
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date) if end_date else pd.Timestamp.now()

    chunks = []
    for year in range(start.year, end.year + 1):
        y_start = max(start, pd.Timestamp(f"{year}-01-01"))
        y_end = min(end, pd.Timestamp(f"{year}-12-31"))
        t0 = time.time()
        sql = f"""
        SELECT TradingDay, InnerCode, ClosePrice, AdjFactor, MVAFloat,
               TradeStatus, IpoDateCount, SwingStatus, SecuAbbr
        FROM Factor.MarketInfoNew
        WHERE TradingDay >= '{y_start.strftime('%Y%m%d')}'
          AND TradingDay <= '{y_end.strftime('%Y%m%d')}'
        """
        chunk = pd.read_sql(sql, conn)
        chunks.append(chunk)
        print(f"  行情 {year}: {len(chunk):,} 行, {time.time()-t0:.0f}s")

    if not chunks:
        return pd.DataFrame()
    df = pd.concat(chunks, ignore_index=True)
    df["TradingDay"] = pd.to_datetime(df["TradingDay"])
    return df


# ---------------------------------------------------------------------------
# ST 数据拉取 (逐日 SecuAbbr)
# ---------------------------------------------------------------------------

def _fetch_st_data(conn_jydb, inner_codes, start_date: str, end_date: str = None):
    """
    从 JYDB.dbo.LC_ExgNameList (证券曾用名表) 拉取历史 SecuAbbr 变更记录。
    每条记录表示从 EffectDate 起该股票使用的简称。
    后续 _build_st_daily() 用 SecuAbbr 是否含 "ST" 构建逐日 ST 布尔宽表。

    注意: 此表是否完整需内网验证 (validate_st_source.py)。
    如果不可用, 需回退到 notebook 原有的 st_ipo_data.parquet。
    """
    ic_str = ",".join(str(c) for c in inner_codes)
    sql = f"""
    SELECT InnerCode, EffectDate, SecuAbbr
    FROM dbo.LC_ExgNameList
    WHERE InnerCode IN ({ic_str})
    ORDER BY InnerCode, EffectDate
    """
    name_df = pd.read_sql(sql, conn_jydb)
    name_df["EffectDate"] = pd.to_datetime(name_df["EffectDate"])
    return name_df


def _build_st_daily(name_history_df, tradedates, inner_codes):
    """
    从证券曾用名历史构建逐日 is_st 布尔宽表。
    逻辑: 在每个 EffectDate 区间内, SecuAbbr 是否含 "ST"。
    """
    # 构建宽表 (T, N) bool
    T = len(tradedates)
    col_to_idx = {c: i for i, c in enumerate(inner_codes)}
    is_st = np.zeros((T, len(inner_codes)), dtype=bool)
    dates_arr = np.array(tradedates, dtype="datetime64[ns]")

    for ic, grp in name_history_df.groupby("InnerCode"):
        cidx = col_to_idx.get(ic)
        if cidx is None:
            continue
        grp = grp.sort_values("EffectDate").reset_index(drop=True)
        for i, row in grp.iterrows():
            start = row["EffectDate"].to_datetime64()
            if i + 1 < len(grp):
                end = grp.iloc[i + 1]["EffectDate"].to_datetime64()
                mask = (dates_arr >= start) & (dates_arr < end)
            else:
                mask = dates_arr >= start
            if "ST" in str(row["SecuAbbr"]).upper():
                is_st[mask, cidx] = True

    return pd.DataFrame(is_st, index=tradedates, columns=inner_codes)


# ---------------------------------------------------------------------------
# 指数成分股
# ---------------------------------------------------------------------------

# 从 config 读取指数代码和 CSI2000 切换日期
CSI2000_SWITCH_DATE = pd.Timestamp(config.CSI2000_SWITCH_DATE)

INDEX_MAP = {
    config.INDEX_CODES["CSI300"]:      "沪深300",
    config.INDEX_CODES["CSI500"]:      "中证500",
    config.INDEX_CODES["CSI1000"]:     "中证1000",
    config.INDEX_CODES["CSI2000_OLD"]: "中证2000(老)",
    config.INDEX_CODES["CSI2000_NEW"]: "中证2000(新)",
}


def _fetch_index_data(conn_jydb):
    """拉取指数基本信息和成分股数据"""
    secu_codes_str = ",".join(f"'{c}'" for c in INDEX_MAP.keys())

    # Step 1: 查找指数的 InnerCode
    sql_basic = f"""
    SELECT InnerCode, SecuCode, SecuAbbr
    FROM dbo.SecuMain
    WHERE SecuCode IN ({secu_codes_str})
      AND SecuCategory = 4
    """
    index_basic_df = pd.read_sql(sql_basic, conn_jydb)

    # 取各指数 InnerCode
    index_inner_codes = {}
    for _, row in index_basic_df.iterrows():
        sc = row["SecuCode"]
        if sc in INDEX_MAP and sc not in index_inner_codes:
            index_inner_codes[sc] = row["InnerCode"]

    if len(index_inner_codes) != len(INDEX_MAP):
        raise ValueError(
            f"未找到全部 {len(INDEX_MAP)} 个指数, 已找到: {index_inner_codes}"
        )

    inner_code_list = list(index_inner_codes.values())
    inner_code_str = ",".join(str(c) for c in inner_code_list)

    # Step 2: 拉取 LC_IndexComponent 全历史成分
    sql_comp = f"""
    SELECT IndexInnerCode, SecuInnerCode, InDate, OutDate
    FROM dbo.LC_IndexComponent
    WHERE IndexInnerCode IN ({inner_code_str})
    """
    comp_df = pd.read_sql(sql_comp, conn_jydb)
    comp_df.rename(columns={"SecuInnerCode": "InnerCode"}, inplace=True)
    comp_df["InDate"] = pd.to_datetime(comp_df["InDate"])
    comp_df["OutDate"] = pd.to_datetime(comp_df["OutDate"])

    return index_basic_df, comp_df


def _fetch_listed_state(conn_jydb):
    """拉取 ListedState"""
    sql = """
    SELECT InnerCode, ListedState
    FROM dbo.SecuMain
    WHERE SecuCategory = 1
    """
    return pd.read_sql(sql, conn_jydb)


def _build_membership_matrix(comp_df, target_index_inner_code, dates, cols):
    """构建单个指数的 (T, N) 布尔成分股矩阵"""
    sub = comp_df[comp_df["IndexInnerCode"] == target_index_inner_code].copy()
    col_set = set(cols)
    sub = sub[sub["InnerCode"].isin(col_set)]

    mat = np.zeros((len(dates), len(cols)), dtype=bool)
    col_to_idx = {c: i for i, c in enumerate(cols)}
    dates_arr = dates.values

    for _, row in sub.iterrows():
        stock_col = col_to_idx.get(row["InnerCode"])
        if stock_col is None:
            continue
        in_date = row["InDate"].to_datetime64()
        mask = dates_arr >= in_date
        if pd.notna(row["OutDate"]):
            out_date = row["OutDate"].to_datetime64()
            mask = mask & (dates_arr < out_date)
        mat[mask, stock_col] = True

    return pd.DataFrame(mat, index=dates, columns=cols)


# ---------------------------------------------------------------------------
# 公开接口
# ---------------------------------------------------------------------------

def init_cache(start_date: str = None):
    """
    首次运行: 从 SQL Server 拉全量数据, 写入 parquet 缓存。

    Args:
        start_date: 行情起始日期, 默认用 config.DATA_START
    """
    if start_date is None:
        start_date = config.DATA_START
    os.makedirs(config.CACHE_DIR, exist_ok=True)

    print("=" * 60)
    print(f"初始化缓存: 从 {start_date} 开始")
    print("=" * 60)

    # 1. 行情数据
    print("\n[1/4] 拉取行情数据...")
    conn = _connect_quant()
    market_df = _fetch_market(conn, start_date)
    conn.close()
    market_path = os.path.join(config.CACHE_DIR, "market_daily.parquet")
    market_df.to_parquet(market_path, index=False)
    print(f"  → {market_path} ({len(market_df):,} 行)")

    # 2. JYDB 数据: 指数成分 + ListedState + ST
    print("\n[2/4] 拉取 JYDB 数据 (指数成分/ListedState)...")
    conn_jydb = _connect_jydb()

    index_basic_df, comp_df = _fetch_index_data(conn_jydb)
    index_basic_df.to_parquet(
        os.path.join(config.CACHE_DIR, "index_basic.parquet"), index=False
    )
    comp_df.to_parquet(
        os.path.join(config.CACHE_DIR, "index_comp.parquet"), index=False
    )
    print(f"  指数成分: {len(comp_df):,} 行")

    listed_df = _fetch_listed_state(conn_jydb)
    listed_df.to_parquet(
        os.path.join(config.CACHE_DIR, "listed_state.parquet"), index=False
    )
    print(f"  ListedState: {len(listed_df)} 行")

    # 3. ST: 已包含在行情数据 SecuAbbr 字段中, 无需单独拉取
    conn_jydb.close()

    # 4. 更新 meta
    last_date = market_df["TradingDay"].max().strftime("%Y-%m-%d")
    _write_meta(last_date)
    print(f"\n[4/4] meta.json: last_date={last_date}")
    print("初始化完成!")


def update_cache() -> str:
    """
    增量更新: 拉 last_date+1 至今的数据, 追加到 parquet。

    Returns:
        新增的最后日期字符串, 或 None 表示无新数据
    """
    meta = _read_meta()
    if meta is None:
        raise RuntimeError("缓存不存在, 请先运行 init_cache()")

    last_date = meta["last_date"]
    next_date = (pd.Timestamp(last_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    print(f"增量更新: 从 {next_date} 开始 (上次截止: {last_date})")

    # 1. 增量行情
    conn = _connect_quant()
    new_market = _fetch_market(conn, next_date)
    conn.close()

    if len(new_market) == 0:
        print("无新数据, 已是最新")
        return None

    new_last = new_market["TradingDay"].max()
    if new_last <= pd.Timestamp(last_date):
        raise ValueError(
            f"新数据最大日期 {new_last.date()} <= last_date {last_date}, 日期不连续"
        )

    # 追加行情
    market_path = os.path.join(config.CACHE_DIR, "market_daily.parquet")
    old_market = pd.read_parquet(market_path)
    combined = pd.concat([old_market, new_market], ignore_index=True)
    # 去重 (安全措施)
    combined.drop_duplicates(subset=["TradingDay", "InnerCode"], keep="last", inplace=True)
    combined.to_parquet(market_path, index=False)
    print(f"  行情追加: +{len(new_market):,} 行, 总计 {len(combined):,} 行")

    # 2. 增量更新指数成分 (成分变动不频繁, 直接全量重拉)
    conn_jydb = _connect_jydb()
    index_basic_df, comp_df = _fetch_index_data(conn_jydb)
    index_basic_df.to_parquet(
        os.path.join(config.CACHE_DIR, "index_basic.parquet"), index=False
    )
    comp_df.to_parquet(
        os.path.join(config.CACHE_DIR, "index_comp.parquet"), index=False
    )

    # 3. ST: 已包含在行情数据 SecuAbbr 字段中, 无需单独拉取

    # 4. ListedState 重拉 (可能有新退市)
    listed_df = _fetch_listed_state(conn_jydb)
    listed_df.to_parquet(
        os.path.join(config.CACHE_DIR, "listed_state.parquet"), index=False
    )
    conn_jydb.close()

    # 5. 更新 meta
    new_last_str = new_last.strftime("%Y-%m-%d")
    _write_meta(new_last_str)
    print(f"  meta.json 更新: {last_date} → {new_last_str}")

    return new_last_str


def load_cache() -> dict:
    """
    读取本地缓存, 构建宽表并返回。

    Returns:
        dict with keys:
            "price"        : DataFrame (T, N) 后复权价
            "close"        : DataFrame (T, N) 收盘价
            "mva"          : DataFrame (T, N) 流通市值
            "log_ret"      : DataFrame (T, N) 对数日收益率
            "trade_status" : DataFrame (T, N)
            "ipo_days"     : DataFrame (T, N)
            "swing_status" : DataFrame (T, N)
            "is_st"        : DataFrame (T, N) bool
            "listed_ok"    : ndarray (N,) bool
            "is_csi300"    : DataFrame (T, N) bool
            "is_csi500"    : DataFrame (T, N) bool
            "is_csi1000"   : DataFrame (T, N) bool
            "is_csi2000"   : DataFrame (T, N) bool
            "tradedates"   : list of Timestamps
            "inner_codes"  : Index (N,)
    """
    meta = _read_meta()
    if meta is None:
        raise RuntimeError("缓存不存在, 请先运行 init_cache()")

    print(f"加载缓存 (截止 {meta['last_date']})...")
    t0 = time.time()

    # ── 行情数据 ──
    market_df = pd.read_parquet(os.path.join(config.CACHE_DIR, "market_daily.parquet"))
    market_df["TradingDay"] = pd.to_datetime(market_df["TradingDay"])

    # 后复权价
    market_df["AdjPrice"] = market_df["ClosePrice"] * market_df["AdjFactor"]

    # Pivot 为宽表
    price = market_df.pivot(
        index="TradingDay", columns="InnerCode", values="AdjPrice"
    ).sort_index()
    close = market_df.pivot(
        index="TradingDay", columns="InnerCode", values="ClosePrice"
    ).sort_index()
    mva = market_df.pivot(
        index="TradingDay", columns="InnerCode", values="MVAFloat"
    ).sort_index()
    trade_status = market_df.pivot(
        index="TradingDay", columns="InnerCode", values="TradeStatus"
    ).sort_index()
    ipo_days = market_df.pivot(
        index="TradingDay", columns="InnerCode", values="IpoDateCount"
    ).sort_index()
    swing_status = market_df.pivot(
        index="TradingDay", columns="InnerCode", values="SwingStatus"
    ).sort_index()

    tradedates = price.index
    inner_codes = price.columns

    # 对数日收益率
    log_ret = np.log(price / price.shift(1))
    log_ret = log_ret.replace([np.inf, -np.inf], np.nan)

    # ── ST 数据 ──
    # 唯一来源: market_daily.parquet 的 SecuAbbr 列 (MarketInfoNew 逐日提供)
    # init_cache 和 update_cache 拉取时已包含 SecuAbbr, 无需额外文件
    if "SecuAbbr" not in market_df.columns:
        raise ValueError(
            "market_daily.parquet 缺少 SecuAbbr 列, 请重新运行 --init 从数据库拉取"
        )
    market_df["is_st"] = market_df["SecuAbbr"].str.contains(
        "ST", case=False, na=False
    ).astype(int)
    is_st = market_df.pivot(
        index="TradingDay", columns="InnerCode", values="is_st"
    ).sort_index()
    is_st = is_st.reindex(columns=inner_codes, fill_value=0).reindex(
        index=tradedates, fill_value=0
    )

    # ── ListedState ──
    # ListedState 是 SecuMain 中的静态字段 (不随日期变化):
    #   1=正常上市, 5=退市, 9=未上市
    # 保留 1+5: 退市股在历史区间有 TradeStatus==1 的日子仍参与回归, 避免幸存者偏差
    # 剔除 9: 未上市证券 (如待审IPO) 从整个历史排除
    # 与 notebook 一致: listed_ok 是 (N,) 静态向量
    listed_df = pd.read_parquet(
        os.path.join(config.CACHE_DIR, "listed_state.parquet")
    )
    inner_to_listed = listed_df.set_index("InnerCode")["ListedState"].to_dict()
    listed_ok = np.array(
        [inner_to_listed.get(c, 0) in (1, 5) for c in inner_codes]
    )

    # ── 指数成分股布尔宽表 ──
    index_basic_df = pd.read_parquet(
        os.path.join(config.CACHE_DIR, "index_basic.parquet")
    )
    comp_df = pd.read_parquet(
        os.path.join(config.CACHE_DIR, "index_comp.parquet")
    )
    comp_df["InDate"] = pd.to_datetime(comp_df["InDate"])
    comp_df["OutDate"] = pd.to_datetime(comp_df["OutDate"])

    # InnerCode -> SecuCode 映射
    inner_to_secu = index_basic_df.set_index("InnerCode")["SecuCode"].to_dict()

    _ic = config.INDEX_CODES
    idx_300 = [ic for ic, sc in inner_to_secu.items() if sc == _ic["CSI300"]][0]
    idx_500 = [ic for ic, sc in inner_to_secu.items() if sc == _ic["CSI500"]][0]
    idx_1000 = [ic for ic, sc in inner_to_secu.items() if sc == _ic["CSI1000"]][0]
    idx_2000_old = [ic for ic, sc in inner_to_secu.items() if sc == _ic["CSI2000_OLD"]][0]
    idx_2000_new = [ic for ic, sc in inner_to_secu.items() if sc == _ic["CSI2000_NEW"]][0]

    is_csi300 = _build_membership_matrix(comp_df, idx_300, tradedates, inner_codes)
    is_csi500 = _build_membership_matrix(comp_df, idx_500, tradedates, inner_codes)
    is_csi1000 = _build_membership_matrix(comp_df, idx_1000, tradedates, inner_codes)

    # CSI2000: 切换拼接
    is_csi2000_old = _build_membership_matrix(
        comp_df, idx_2000_old, tradedates, inner_codes
    )
    is_csi2000_new = _build_membership_matrix(
        comp_df, idx_2000_new, tradedates, inner_codes
    )
    switch_mask = tradedates >= CSI2000_SWITCH_DATE
    is_csi2000 = is_csi2000_old.copy()
    is_csi2000.loc[switch_mask] = is_csi2000_new.loc[switch_mask].values

    elapsed = time.time() - t0
    print(f"  价格矩阵: {price.shape[0]} 交易日 × {price.shape[1]} 只股票")
    print(f"  加载耗时: {elapsed:.1f}s")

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
