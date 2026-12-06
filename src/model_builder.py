from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import StackingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import CV_FOLDS, RANDOM_STATE
from src.feature_engineering import CreditFeatureEngineer
from src.preprocessing import (
    build_raw_scaled_preprocessor,
    build_scaled_preprocessor,
    build_tree_preprocessor,
)


def build_stacking_pipeline(scale_pos_weight=1.0, use_feature_engineering=True):
    tree_prep_dt = build_tree_preprocessor()
    tree_prep_xgb = build_tree_preprocessor()
    scaled_prep_nb = (
        build_scaled_preprocessor()
        if use_feature_engineering
        else build_raw_scaled_preprocessor()
    )
    scaled_prep_svm = (
        build_scaled_preprocessor()
        if use_feature_engineering
        else build_raw_scaled_preprocessor()
    )

    dt_pipe = Pipeline(
        steps=[
            ("preprocessor", tree_prep_dt),
            (
                "classifier",
                DecisionTreeClassifier(
                    max_depth=6,
                    min_samples_leaf=50,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    nb_pipe = Pipeline(
        steps=[
            ("preprocessor", scaled_prep_nb),
            ("classifier", GaussianNB()),
        ]
    )

    svm_pipe = Pipeline(
        steps=[
            ("preprocessor", scaled_prep_svm),
            (
                "classifier",
                CalibratedClassifierCV(
                    estimator=LinearSVC(
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        max_iter=2000,
                    ),
                    cv=3,
                    method="sigmoid",
                ),
            ),
        ]
    )

    xgb_pipe = Pipeline(
        steps=[
            ("preprocessor", tree_prep_xgb),
            (
                "classifier",
                XGBClassifier(
                    n_estimators=200,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    scale_pos_weight=scale_pos_weight,
                    eval_metric="logloss",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    estimators = [
        ("decision_tree", dt_pipe),
        ("naive_bayes", nb_pipe),
        ("svm", svm_pipe),
        ("xgboost", xgb_pipe),
    ]

    meta_model = MLPClassifier(
        hidden_layer_sizes=(16, 8),
        activation="relu",
        max_iter=300,
        early_stopping=True,
        random_state=RANDOM_STATE,
    )

    stacking_clf = StackingClassifier(
        estimators=estimators,
        final_estimator=meta_model,
        cv=CV_FOLDS,
        stack_method="predict_proba",
        n_jobs=-1,
    )

    if use_feature_engineering:
        return Pipeline(
            steps=[
                ("feature_engineer", CreditFeatureEngineer()),
                ("stacking", stacking_clf),
            ]
        )

    return Pipeline(
        steps=[
            ("stacking", stacking_clf),
        ]
    )
