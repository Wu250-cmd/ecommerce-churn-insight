"""③ 流失标签定义。

口径（落地阶段①确认方案）：
  从数据集末尾往前取 12 个月，前 10 个月为特征观察期，后 2 个月为结果期；
  特征期有购买、结果期无购买 => churn = 1（流失），否则 churn = 0。
"""
import pandas as pd
import config


def get_windows(df: pd.DataFrame) -> dict:
    """根据数据最大日期计算特征期与结果期边界。"""
    max_date = df["InvoiceDate"].max()
    outcome_start = max_date - pd.DateOffset(months=config.OUTCOME_WINDOW_MONTHS)
    feature_start = outcome_start - pd.DateOffset(months=config.FEATURE_WINDOW_MONTHS)
    return {
        "max_date": max_date,
        "outcome_start": outcome_start,
        "feature_start": feature_start,
    }


def attach_labels(feat_df: pd.DataFrame, outcome_df: pd.DataFrame) -> pd.DataFrame:
    """根据结果期是否有购买，为特征表打流失标签。"""
    buyers = set(outcome_df["CustomerID"].unique()) if not outcome_df.empty else set()
    out = feat_df.copy()
    out["churn"] = (~out["CustomerID"].isin(buyers)).astype(int)
    return out
