"""
ST 数据来源验证脚本

在内网执行, 验证 JYDB.dbo.LC_ExgNameList 是否可用于构建 ST 状态。
如果不可用, 打印回退建议。

用法:
    conda activate torch1010
    python scripts/validate_st_source.py
"""
import sys
import os
import pymssql
import pandas as pd
import numpy as np

# ── 连接配置 (从 config 读取) ──
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from barra import config
JYDB_HOST = config.JYDB_HOST
JYDB_USER = config.JYDB_USER
JYDB_PASS = config.JYDB_PASS
JYDB_NAME = config.JYDB_NAME

# 参考数据: notebook 的 st_ipo_data.parquet
REF_PARQUET = "/Users/shiyunshuo/Desktop/pythonproject/联海资产/barra/st_ipo_data.parquet"


def main():
    print("=" * 60)
    print("ST 数据来源验证")
    print("=" * 60)

    # ── Check 1: LC_ExgNameList 表是否存在 ──
    print("\n[Check 1] LC_ExgNameList 表是否存在...")
    try:
        conn = pymssql.connect(JYDB_HOST, JYDB_USER, JYDB_PASS, JYDB_NAME, timeout=30)
        df_test = pd.read_sql("SELECT TOP 5 InnerCode, EffectDate, SecuAbbr FROM dbo.LC_ExgNameList", conn)
        print(f"  ✅ 表存在, 示例数据:\n{df_test}")
    except Exception as e:
        print(f"  ❌ 表不存在或无权限: {e}")
        print("\n回退方案:")
        print("  A. 复用 notebook 的 st_ipo_data.parquet (init_cache 时复制)")
        print("  B. 用 Quant.LC_SpecialTrade (nlsize.py 脚本中用过)")
        print("  C. 确认 Quant.Factor.MarketInfoNew 是否有 IsST 字段")
        conn.close()
        return

    # ── Check 2: 数据量 ──
    print("\n[Check 2] 数据量...")
    df_count = pd.read_sql(
        "SELECT COUNT(*) AS cnt FROM dbo.LC_ExgNameList WHERE InnerCode < 10000", conn
    )
    cnt = df_count["cnt"].iloc[0]
    print(f"  InnerCode < 10000 的记录数: {cnt}")
    if cnt == 0:
        print("  ❌ 数据为空!")
        conn.close()
        return
    print(f"  ✅ 数据量正常")

    # ── Check 3: 含 ST 的记录 ──
    print("\n[Check 3] 含 ST 的记录...")
    df_st = pd.read_sql(
        "SELECT TOP 20 InnerCode, EffectDate, SecuAbbr "
        "FROM dbo.LC_ExgNameList "
        "WHERE SecuAbbr LIKE '%ST%' "
        "ORDER BY EffectDate DESC",
        conn,
    )
    print(f"  含 ST 的记录数 (TOP 20):\n{df_st}")
    if len(df_st) == 0:
        print("  ❌ 没有 ST 记录!")
        conn.close()
        return

    # ── Check 4: 与参考数据交叉验证 ──
    print("\n[Check 4] 与 st_ipo_data.parquet 交叉验证...")
    try:
        ref = pd.read_parquet(REF_PARQUET)
        ref["TradingDay"] = pd.to_datetime(ref["TradingDay"])
    except FileNotFoundError:
        print(f"  ⚠️ 参考文件不存在: {REF_PARQUET}")
        print("  跳过交叉验证")
        conn.close()
        return

    # 取 2020-01-02 做比较
    test_date = pd.Timestamp("2020-01-02")
    ref_day = ref[ref["TradingDay"] == test_date]
    ref_st_codes = set(
        ref_day[ref_day["SecuAbbr"].str.contains("ST", case=False, na=False)]["InnerCode"]
    )
    print(f"  参考 (st_ipo_data.parquet) {test_date.date()}: {len(ref_st_codes)} 只 ST 股票")

    # 从 LC_ExgNameList 构建同日 ST 集合
    # 逻辑: 取 EffectDate <= test_date 的最新一条记录
    name_df = pd.read_sql(
        f"SELECT InnerCode, EffectDate, SecuAbbr FROM dbo.LC_ExgNameList "
        f"WHERE EffectDate <= '{test_date.strftime('%Y-%m-%d')}'",
        conn,
    )
    name_df["EffectDate"] = pd.to_datetime(name_df["EffectDate"])
    # 取每个 InnerCode 最新一条
    latest = name_df.sort_values("EffectDate").groupby("InnerCode").last().reset_index()
    exg_st_codes = set(
        latest[latest["SecuAbbr"].str.contains("ST", case=False, na=False)]["InnerCode"]
    )
    print(f"  LC_ExgNameList 构建 {test_date.date()}: {len(exg_st_codes)} 只 ST 股票")

    # 比较
    only_ref = ref_st_codes - exg_st_codes
    only_exg = exg_st_codes - ref_st_codes
    overlap = ref_st_codes & exg_st_codes

    print(f"\n  交集: {len(overlap)}")
    print(f"  仅参考有: {len(only_ref)}")
    print(f"  仅 ExgNameList 有: {len(only_exg)}")

    if len(only_ref) == 0 and len(only_exg) == 0:
        print("\n  ✅ 完全一致!")
    elif len(only_ref) <= 5 and len(only_exg) <= 5:
        print(f"\n  ⚠️ 有少量差异 (可接受)")
        if only_ref:
            print(f"    仅参考有: {only_ref}")
        if only_exg:
            print(f"    仅 ExgNameList 有: {only_exg}")
    else:
        print(f"\n  ❌ 差异较大, 建议使用参考 parquet 方案")
        if only_ref:
            print(f"    仅参考有 (前10): {list(only_ref)[:10]}")
        if only_exg:
            print(f"    仅 ExgNameList 有 (前10): {list(only_exg)[:10]}")

    conn.close()
    print("\n验证完成!")


if __name__ == "__main__":
    main()
