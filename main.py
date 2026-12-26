"""主流程：一键运行流失预警与精细化运营分析。

用法：
  python main.py                    # 使用 data/ 下的真实数据集
  python main.py --demo             # 生成模拟数据跑通全流程（仅用于代码自检）
  python main.py --skip-llm         # 强制离线模板画像
  python main.py --skip-vector      # 跳过向量库与 lookalike 检索
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import config

from src import clean as m_clean
from src import feature as m_feature
from src import label as m_label
from src import model as m_model
from src import profile as m_profile
from src import vector as m_vector
from src import viz as m_viz


def parse_args():
    p = argparse.ArgumentParser(description="电商用户流失预警与精细化运营")
    p.add_argument("--skip-llm", action="store_true", help="跳过大模型，使用离线模板画像")
    p.add_argument("--skip-vector", action="store_true", help="跳过向量库与 lookalike 检索")
    p.add_argument("--data-file", type=str, default=None, help="指定原始数据文件路径")
    p.add_argument("--top-n", type=int, default=None, help="画像生成用户数（默认 config.PROFILE_TOP_N）")
    p.add_argument("--demo", action="store_true", help="用内置模拟数据跑通流程（仅用于验证代码可运行）")
    return p.parse_args()


def generate_demo_data(path: Path) -> Path:
    """生成符合 UCI Online Retail II 结构的模拟交易数据（仅供代码自检，非真实数据）。"""
    rng = np.random.default_rng(config.RANDOM_SEED)
    n_users, start = 800, pd.Timestamp("2010-01-01")
    end = pd.Timestamp("2011-12-09")
    total_days = (end - start).days
    rows = []

    for uid in range(10000, 10000 + n_users):
        n_tx = int(rng.integers(3, 30))
        recent_bias = rng.random() < 0.3
        for _ in range(n_tx):
            low = max(1, total_days - 180) if recent_bias else 0
            offset = int(rng.integers(low, total_days))
            dt = start + pd.Timedelta(days=offset, hours=int(rng.integers(8, 20)))
            rows.append({
                "InvoiceNo": str(int(rng.integers(100000, 999999))),
                "StockCode": str(int(rng.integers(10000, 99999))),
                "Description": f"DEMO PRODUCT {int(rng.integers(1, 500))}",
                "Quantity": int(rng.integers(1, 12)),
                "InvoiceDate": dt,
                "UnitPrice": round(float(rng.uniform(1, 50)), 2),
                "CustomerID": str(uid),
                "Country": "United Kingdom",
            })

    df = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"[demo] 已生成模拟数据 {len(df):,} 行 -> {path}（非真实数据，仅供自检）")
    return path


def main():
    args = parse_args()
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---------- 0. 数据加载与清洗 ----------
    data_path = args.data_file
    if args.demo:
        data_path = generate_demo_data(config.DATA_DIR / "demo_retail.csv")
    raw = m_clean.load_raw_data(data_path)
    clean_df = m_clean.clean_data(raw)

    # ---------- 1. 时间窗口 ----------
    win = m_label.get_windows(clean_df)
    print(f"[window] 特征期 {win['feature_start'].date()} ~ {win['outcome_start'].date()}")
    print(f"[window] 结果期 {win['outcome_start'].date()} ~ {win['max_date'].date()}")

    feat_data = clean_df[
        (clean_df["InvoiceDate"] >= win["feature_start"])
        & (clean_df["InvoiceDate"] < win["outcome_start"])
    ]
    outcome_data = clean_df[clean_df["InvoiceDate"] >= win["outcome_start"]]
    returns_raw = raw[raw["InvoiceDate"] < win["outcome_start"]]
    returns = m_clean.get_customer_returns(returns_raw)

    # ---------- 2. 特征与标签 ----------
    feats = m_feature.build_user_features(feat_data, returns, snapshot_date=win["outcome_start"])
    labeled = m_label.attach_labels(feats, outcome_data)
    labeled.to_csv(config.OUTPUT_DIR / "user_features_labeled.csv", index=False, encoding="utf-8-sig")
    print(f"[label] 样本 {len(labeled)} 人，流失率 {labeled['churn'].mean():.2%}")

    # ---------- 3. 流失预测模型 ----------
    model, metrics, importance, shap_imp = m_model.train_and_evaluate(labeled, config.OUTPUT_DIR)
    pd.DataFrame([metrics]).to_csv(config.OUTPUT_DIR / "model_metrics.csv", index=False)
    importance.to_csv(config.OUTPUT_DIR / "feature_importance.csv", index=False, encoding="utf-8-sig")
    if shap_imp is not None:
        shap_imp.to_csv(config.OUTPUT_DIR / "shap_importance.csv", index=False, encoding="utf-8-sig")

    # ---------- 4. 用户画像 ----------
    profiles = m_profile.generate_profiles(labeled, top_n=args.top_n, use_template=args.skip_llm)
    profiles.to_csv(config.OUTPUT_DIR / "user_profiles.csv", index=False, encoding="utf-8-sig")

    # ---------- 5. 向量检索 ----------
    if not args.skip_vector:
        m_vector.build_and_query(profiles, config.OUTPUT_DIR)

    # ---------- 6. 可视化 ----------
    m_viz.plot_all(labeled, importance, config.OUTPUT_DIR)

    print(f"[done] 全流程完成，产物见 {config.OUTPUT_DIR}")


if __name__ == "__main__":
    main()
