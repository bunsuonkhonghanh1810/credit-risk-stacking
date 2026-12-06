import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import ALL_FEATURES, DELINQUENCY_COLS, RAW_FEATURES


class CreditFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self, util_quantile=0.995, debt_quantile=0.99):
        self.util_quantile = util_quantile
        self.debt_quantile = debt_quantile

    def _to_dataframe(self, X):
        if isinstance(X, pd.DataFrame):
            df = X[RAW_FEATURES].copy()
        else:
            df = pd.DataFrame(X, columns=RAW_FEATURES)
        return df.apply(pd.to_numeric, errors="coerce")

    def fit(self, X, y=None):
        df = self._to_dataframe(X)

        valid_ages = df.loc[df["age"] > 0, "age"]
        self.age_median_ = float(valid_ages.median()) if len(valid_ages) > 0 else 45.0

        self.income_median_ = float(df["MonthlyIncome"].median())
        self.dependents_median_ = float(df["NumberOfDependents"].median())

        self.util_upper_ = float(df["RevolvingUtilizationOfUnsecuredLines"].quantile(self.util_quantile))
        self.debt_ratio_upper_ = float(df["DebtRatio"].quantile(self.debt_quantile))

        self.delinq_medians_ = {}
        for col in DELINQUENCY_COLS:
            valid_vals = df.loc[~df[col].isin([96, 98]), col]
            self.delinq_medians_[col] = float(valid_vals.median()) if len(valid_vals) > 0 else 0.0

        return self

    def transform(self, X):
        df = self._to_dataframe(X)

        df["is_income_missing"] = df["MonthlyIncome"].isna().astype(int)
        df["is_dependents_missing"] = df["NumberOfDependents"].isna().astype(int)

        df.loc[df["age"] <= 0, "age"] = self.age_median_

        for col in DELINQUENCY_COLS:
            df.loc[df[col].isin([96, 98]), col] = np.nan
            df[col] = df[col].fillna(self.delinq_medians_[col])

        df["utilization_clipped"] = df["RevolvingUtilizationOfUnsecuredLines"].clip(lower=0.0, upper=self.util_upper_)
        df["RevolvingUtilizationOfUnsecuredLines"] = df["utilization_clipped"]
        df["DebtRatio"] = df["DebtRatio"].clip(lower=0.0, upper=self.debt_ratio_upper_)

        income_filled = df["MonthlyIncome"].fillna(self.income_median_)
        dependents_filled = df["NumberOfDependents"].fillna(self.dependents_median_)

        df["monthly_debt"] = df["DebtRatio"] * income_filled
        df["income_per_dependent"] = income_filled / (dependents_filled + 1.0)

        p30 = df["NumberOfTime30-59DaysPastDueNotWorse"]
        p60 = df["NumberOfTime60-89DaysPastDueNotWorse"]
        p90 = df["NumberOfTimes90DaysLate"]

        df["total_delinquencies"] = p30 + p60 + p90
        df["weighted_delinquency"] = p30 * 1.0 + p60 * 2.0 + p90 * 3.0
        df["has_90_days_late"] = (p90 > 0).astype(int)

        return df[ALL_FEATURES]
