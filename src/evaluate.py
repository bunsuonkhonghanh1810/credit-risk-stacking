import json
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import (
    ARTIFACTS_DIR,
    EVALUATION_REPORT_PATH,
    RISK_THRESHOLDS,
    THRESHOLD_CONFIG_PATH,
)


def compute_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "confusion_matrix": cm.tolist(),
    }


def find_optimal_threshold(y_true, y_prob):
    thresholds = np.arange(0.05, 0.96, 0.01)
    best_threshold = 0.5
    best_f1 = -1.0

    for thresh in thresholds:
        y_pred = (y_prob >= thresh).astype(int)
        score = f1_score(y_true, y_pred, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_threshold = float(thresh)

    best_metrics = compute_metrics(y_true, y_prob, threshold=best_threshold)
    return round(best_threshold, 4), round(float(best_f1), 4), best_metrics


def evaluate_and_save(fe_pipeline, raw_pipeline, X_val, y_val, X_test, y_test):
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    val_probs = fe_pipeline.predict_proba(X_val)[:, 1]
    best_threshold, best_val_f1, val_tuned_metrics = find_optimal_threshold(y_val, val_probs)
    val_default_metrics = compute_metrics(y_val, val_probs, threshold=0.5)

    threshold_config = {
        "optimal_threshold": best_threshold,
        "default_threshold": 0.5,
        "validation_f1_at_optimal": best_val_f1,
        "validation_f1_at_default": val_default_metrics["f1_score"],
        "risk_levels": RISK_THRESHOLDS,
    }
    with open(THRESHOLD_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(threshold_config, f, indent=2)

    raw_test_probs = raw_pipeline.predict_proba(X_test)[:, 1]
    fe_test_probs = fe_pipeline.predict_proba(X_test)[:, 1]

    ablation_study = {
        "raw_stacking_default_threshold": compute_metrics(y_test, raw_test_probs, threshold=0.5),
        "preprocessed_fe_stacking_default_threshold": compute_metrics(y_test, fe_test_probs, threshold=0.5),
        "preprocessed_fe_stacking_tuned_threshold": compute_metrics(y_test, fe_test_probs, threshold=best_threshold),
    }

    X_test_fe = fe_pipeline.named_steps["feature_engineer"].transform(X_test)
    stacking_clf = fe_pipeline.named_steps["stacking"]

    component_comparison = {}
    for name, estimator in stacking_clf.named_estimators_.items():
        comp_probs = estimator.predict_proba(X_test_fe)[:, 1]
        component_comparison[name] = compute_metrics(y_test, comp_probs, threshold=0.5)

    component_comparison["stacking_ensemble_default_threshold"] = ablation_study[
        "preprocessed_fe_stacking_default_threshold"
    ]
    component_comparison["stacking_ensemble_tuned_threshold"] = ablation_study[
        "preprocessed_fe_stacking_tuned_threshold"
    ]

    report = {
        "dataset_split": {
            "validation_samples": int(len(y_val)),
            "test_samples": int(len(y_test)),
            "test_positive_rate": round(float(y_test.mean()), 4),
        },
        "threshold_tuning": {
            "optimal_threshold": best_threshold,
            "validation_default": val_default_metrics,
            "validation_tuned": val_tuned_metrics,
        },
        "ablation_study": ablation_study,
        "component_vs_stacking": component_comparison,
    }

    with open(EVALUATION_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("Optimal Threshold (Validation):", best_threshold)
    print("\n--- Ablation Study (Test Set) ---")
    for name, metrics in ablation_study.items():
        print(
            f"{name}: F1={metrics['f1_score']}, ROC-AUC={metrics['roc_auc']}, PR-AUC={metrics['pr_auc']}, Precision={metrics['precision']}, Recall={metrics['recall']}"
        )

    print("\n--- Component Models vs Stacking (Test Set) ---")
    for name, metrics in component_comparison.items():
        print(
            f"{name}: F1={metrics['f1_score']}, ROC-AUC={metrics['roc_auc']}, PR-AUC={metrics['pr_auc']}, Precision={metrics['precision']}, Recall={metrics['recall']}"
        )

    return report
