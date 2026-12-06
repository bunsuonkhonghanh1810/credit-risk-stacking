import json
from contextlib import asynccontextmanager
from typing import Dict, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.config import (
    EVALUATION_REPORT_PATH,
    MODEL_PATH,
    RAW_FEATURES,
    RISK_THRESHOLDS,
    THRESHOLD_CONFIG_PATH,
)

app_state = {
    "model": None,
    "threshold_config": None,
    "evaluation_report": None,
}


def load_artifacts():
    if MODEL_PATH.exists():
        app_state["model"] = joblib.load(MODEL_PATH)
    if THRESHOLD_CONFIG_PATH.exists():
        with open(THRESHOLD_CONFIG_PATH, "r", encoding="utf-8") as f:
            app_state["threshold_config"] = json.load(f)
    if EVALUATION_REPORT_PATH.exists():
        with open(EVALUATION_REPORT_PATH, "r", encoding="utf-8") as f:
            app_state["evaluation_report"] = json.load(f)


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_artifacts()
    yield
    app_state.clear()


app = FastAPI(
    title="Credit Risk Stacking Ensemble API",
    version="1.0.0",
    lifespan=lifespan,
)


class CreditApplication(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    RevolvingUtilizationOfUnsecuredLines: float = Field(..., ge=0.0)
    age: int = Field(..., ge=0, le=120)
    NumberOfTime30_59DaysPastDueNotWorse: int = Field(
        ..., ge=0, alias="NumberOfTime30-59DaysPastDueNotWorse"
    )
    DebtRatio: float = Field(..., ge=0.0)
    MonthlyIncome: Optional[float] = Field(default=None, ge=0.0)
    NumberOfOpenCreditLinesAndLoans: int = Field(..., ge=0)
    NumberOfTimes90DaysLate: int = Field(..., ge=0)
    NumberRealEstateLoansOrLines: int = Field(..., ge=0)
    NumberOfTime60_89DaysPastDueNotWorse: int = Field(
        ..., ge=0, alias="NumberOfTime60-89DaysPastDueNotWorse"
    )
    NumberOfDependents: Optional[float] = Field(default=None, ge=0.0)


class PredictionResponse(BaseModel):
    prediction: int
    risk_level: str
    default_probability: float
    threshold_used: float
    component_probabilities: Dict[str, float]


def classify_risk_level(probability, risk_levels):
    low_max = risk_levels.get("low_max", RISK_THRESHOLDS["low_max"])
    medium_max = risk_levels.get("medium_max", RISK_THRESHOLDS["medium_max"])
    if probability < low_max:
        return "Low"
    if probability < medium_max:
        return "Medium"
    return "High"


@app.get("/health")
def health_check():
    model_loaded = app_state["model"] is not None
    threshold_loaded = app_state["threshold_config"] is not None
    status = "healthy" if (model_loaded and threshold_loaded) else "degraded"
    return {
        "status": status,
        "model_loaded": model_loaded,
        "threshold_config_loaded": threshold_loaded,
        "evaluation_report_loaded": app_state["evaluation_report"] is not None,
    }


@app.get("/metrics")
def get_metrics():
    if app_state["evaluation_report"] is None:
        raise HTTPException(
            status_code=404,
            detail="Evaluation report not found. Run training first.",
        )
    return app_state["evaluation_report"]


@app.post("/predict", response_model=PredictionResponse)
def predict_credit_risk(application: CreditApplication):
    model = app_state["model"]
    threshold_config = app_state["threshold_config"]

    if model is None or threshold_config is None:
        raise HTTPException(
            status_code=503,
            detail="Model or threshold configuration is not loaded.",
        )

    payload = application.model_dump(by_alias=True)
    input_df = pd.DataFrame([payload], columns=RAW_FEATURES)

    default_prob = float(model.predict_proba(input_df)[0, 1])
    threshold_used = float(threshold_config.get("optimal_threshold", 0.5))
    prediction = 1 if default_prob >= threshold_used else 0

    risk_levels = threshold_config.get("risk_levels", RISK_THRESHOLDS)
    risk_level = classify_risk_level(default_prob, risk_levels)

    X_fe = model.named_steps["feature_engineer"].transform(input_df)
    stacking_clf = model.named_steps["stacking"]
    component_probabilities = {}
    for name, estimator in stacking_clf.named_estimators_.items():
        component_probabilities[name] = round(
            float(estimator.predict_proba(X_fe)[0, 1]), 4
        )

    return PredictionResponse(
        prediction=prediction,
        risk_level=risk_level,
        default_probability=round(default_prob, 4),
        threshold_used=round(threshold_used, 4),
        component_probabilities=component_probabilities,
    )
