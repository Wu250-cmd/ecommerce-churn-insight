"""④ 流失预测模型（LightGBM + SHAP 可解释）。"""
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score,
    recall_score, f1_score, classification_report,
)
import config


def train_and_evaluate(labeled_df: pd.DataFrame, output_dir=None):
    """训练流失预测模型，返回 (model, metrics, importance, shap_importance)。"""
    feature_cols = [c for c in labeled_df.columns if c not in ("CustomerID", "churn")]
    X = labeled_df[feature_cols].astype(float)
    y = labeled_df["churn"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_SEED,
        stratify=y,
    )

    model = lgb.LGBMClassifier(**config.LGBM_PARAMS)
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics = {
        "AUC": roc_auc_score(y_test, proba),
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1": f1_score(y_test, pred, zero_division=0),
    }
    print("[model] 测试集指标:", {k: round(v, 4) for k, v in metrics.items()})
    print(classification_report(y_test, pred, target_names=["未流失", "流失"], digits=4))

    importance = pd.DataFrame({
        "feature": feature_cols,
        "gain": model.booster_.feature_importance(importance_type="gain"),
    }).sort_values("gain", ascending=False).reset_index(drop=True)

    # ---- SHAP 可解释（失败不影响主流程） ----
    shap_importance = None
    try:
        import shap
        sample_X = X_test.sample(min(config.SHAP_SAMPLE_N, len(X_test)), random_state=config.RANDOM_SEED)
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(sample_X)
        if isinstance(sv, list):
            arr = np.asarray(sv[-1])
        else:
            arr = np.asarray(sv)
            if arr.ndim == 3:
                arr = arr[:, :, 1]
        shap_importance = pd.DataFrame({
            "feature": feature_cols,
            "mean_abs_shap": np.abs(arr).mean(axis=0),
        }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

        try:
            out = Path(output_dir) if output_dir else config.OUTPUT_DIR
            out.mkdir(parents=True, exist_ok=True)
            import matplotlib.pyplot as plt
            shap.summary_plot(sv, sample_X, max_display=12, show=False)
            plt.tight_layout()
            plt.savefig(out / "shap_summary.png", dpi=config.FIG_DPI, bbox_inches="tight")
            plt.close()
        except Exception as e:
            print(f"[model] SHAP 图保存跳过: {e}")
    except Exception as e:
        print(f"[model] SHAP 解释跳过: {e}")

    return model, metrics, importance, shap_importance
