"""② RFM 与行为特征工程。"""
import numpy as np
import pandas as pd


def build_user_features(
    df: pd.DataFrame,
    returns_df: pd.DataFrame = None,
    snapshot_date=None,
) -> pd.DataFrame:
    """按客户聚合，输出用户级特征表。

    df: 特征观察期内的正常交易数据（需含 revenue 列）。
    returns_df: 客户退货次数表（CustomerID, return_count）。
    snapshot_date: 特征期截止日，用于计算 Recency；默认取数据最大日期。
    """
    if df.empty:
        raise ValueError("特征期数据为空，请检查时间窗口设置。")
    if snapshot_date is None:
        snapshot_date = df["InvoiceDate"].max()

    g = df.groupby("CustomerID")
    feat = pd.DataFrame(index=g.size().index)

    # --- RFM 核心 ---
    feat["frequency"] = g["InvoiceNo"].nunique()
    feat["monetary"] = g["revenue"].sum()
    feat["recency_days"] = (snapshot_date - g["InvoiceDate"].max()).dt.total_seconds() / 86400.0

    # --- 行为特征 ---
    feat["n_products"] = g["StockCode"].nunique()
    feat["active_days"] = g["InvoiceDate"].apply(lambda s: s.dt.date.nunique())
    feat["total_quantity"] = g["Quantity"].sum()
    feat["avg_order_value"] = feat["monetary"] / feat["frequency"]
    feat["avg_items_per_order"] = feat["total_quantity"] / feat["frequency"]
    feat["avg_unit_price"] = g["UnitPrice"].mean()

    # --- 退货次数（来自取消单） ---
    if returns_df is not None and not returns_df.empty:
        r = returns_df.set_index("CustomerID")["return_count"]
        feat["return_count"] = r.reindex(feat.index).fillna(0)
    else:
        feat["return_count"] = 0

    feat = feat.reset_index()
    feat = feat.replace([np.inf, -np.inf], np.nan).fillna(0)
    return feat
