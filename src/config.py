from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "cs-training.csv"
TEST_DATA_PATH = BASE_DIR / "data" / "cs-test.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "stacking_model.joblib"
EVALUATION_REPORT_PATH = ARTIFACTS_DIR / "evaluation_report.json"
THRESHOLD_CONFIG_PATH = ARTIFACTS_DIR / "threshold_config.json"

TARGET_COL = "SeriousDlqin2yrs"

RAW_FEATURES = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]

DELINQUENCY_COLS = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
]

ENGINEERED_FEATURES = [
    "is_income_missing",
    "is_dependents_missing",
    "monthly_debt",
    "income_per_dependent",
    "total_delinquencies",
    "weighted_delinquency",
    "has_90_days_late",
    "utilization_clipped",
]

ALL_FEATURES = RAW_FEATURES + ENGINEERED_FEATURES

RANDOM_STATE = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15
CV_FOLDS = 5

RISK_THRESHOLDS = {
    "low_max": 0.30,
    "medium_max": 0.60,
}
