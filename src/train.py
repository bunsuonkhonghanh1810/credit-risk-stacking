import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    ARTIFACTS_DIR,
    DATA_PATH,
    MODEL_PATH,
    RANDOM_STATE,
    RAW_FEATURES,
    TARGET_COL,
    TEST_SIZE,
    VAL_SIZE,
)
from src.evaluate import evaluate_and_save
from src.model_builder import build_stacking_pipeline


def load_and_split_data():
    df = pd.read_csv(DATA_PATH)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    X = df[RAW_FEATURES].copy()
    y = df[TARGET_COL].astype(int)

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    val_ratio = VAL_SIZE / (1.0 - TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=val_ratio,
        stratify=y_train_val,
        random_state=RANDOM_STATE,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def run_training():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split_data()

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = float(neg_count / pos_count)

    print(
        f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}, scale_pos_weight={scale_pos_weight:.2f}"
    )

    print("Training Stacking Ensemble with Preprocessing & Feature Engineering...")
    fe_pipeline = build_stacking_pipeline(
        scale_pos_weight=scale_pos_weight,
        use_feature_engineering=True,
    )
    fe_pipeline.fit(X_train, y_train)
    joblib.dump(fe_pipeline, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")

    print("Training Raw Baseline Stacking Ensemble for Ablation Study...")
    raw_pipeline = build_stacking_pipeline(
        scale_pos_weight=scale_pos_weight,
        use_feature_engineering=False,
    )
    raw_pipeline.fit(X_train, y_train)

    evaluate_and_save(fe_pipeline, raw_pipeline, X_val, y_val, X_test, y_test)


if __name__ == "__main__":
    run_training()
