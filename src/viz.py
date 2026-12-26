"""⑦ 可视化图表输出。"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import config

# 中文字体回退（缺字体时 matplotlib 会警告，但图表仍可生成）
plt.rcParams["font.sans-serif"] = [
    "SimHei", "Noto Sans CJK SC", "WenQuanYi Micro Hei", "DejaVu Sans"
]
plt.rcParams["axes.unicode_minus"] = False
sns.set_theme(style="whitegrid")


def plot_all(labeled_df: pd.DataFrame, importance_df: pd.DataFrame, output_dir=None):
    out = Path(output_dir) if output_dir else config.OUTPUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    df = labeled_df.copy()

    # 图1：整体流失率
    fig, ax = plt.subplots(figsize=(6, 4))
    rate = df["churn"].mean()
    ax.bar(["Retained", "Churned"], [1 - rate, rate], color=["#4C78A8", "#E45756"])
    ax.set_title("Churn Rate Overview")
    ax.set_ylabel("Ratio")
    fig.tight_layout()
    fig.savefig(out / "churn_rate.png", dpi=config.FIG_DPI)
    plt.close(fig)

    # 图2：按消费金额分层的流失率
    try:
        df["monetary_tier"] = pd.qcut(
            df["monetary"], 4, labels=["Q4-low", "Q3", "Q2", "Q1-high"], duplicates="drop"
        )
        tier = df.groupby("monetary_tier", observed=True)["churn"].mean().reset_index()
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(tier["monetary_tier"].astype(str), tier["churn"], color="#F58518")
        ax.set_title("Churn Rate by Monetary Tier")
        ax.set_ylabel("Churn Rate")
        fig.tight_layout()
        fig.savefig(out / "churn_by_monetary.png", dpi=config.FIG_DPI)
        plt.close(fig)
    except Exception as e:
        print(f"[viz] 分层图跳过: {e}")

    # 图3：Recency vs Monetary 散点
    fig, ax = plt.subplots(figsize=(7, 5))
    for churn, color, label in [(0, "#4C78A8", "Retained"), (1, "#E45756", "Churned")]:
        sub = df[df["churn"] == churn]
        ax.scatter(sub["recency_days"], sub["monetary"], s=8, alpha=0.35, color=color, label=label)
    ax.set_xlabel("Recency (days)")
    ax.set_ylabel("Monetary")
    ax.set_title("RFM: Recency vs Monetary")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "rfm_scatter.png", dpi=config.FIG_DPI)
    plt.close(fig)

    # 图4：特征重要性
    imp = importance_df.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(imp["feature"], imp["gain"], color="#54A24B")
    ax.set_title("Feature Importance (LightGBM Gain)")
    fig.tight_layout()
    fig.savefig(out / "feature_importance.png", dpi=config.FIG_DPI)
    plt.close(fig)

    print(f"[viz] 图表已保存到 {out}")
