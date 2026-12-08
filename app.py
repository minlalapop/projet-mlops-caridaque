import logging
import os
from contextlib import asynccontextmanager
from threading import Lock
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, ValidationInfo, field_validator

from src.data.preprocessing import transform
from src.explainability.shap_analysis import top_factors
from src.explainability.shap_explainer import explain, verify_output
from src.models.bundle import load_bundle
from src.utils.config import CATEGORIES, FEATURES, RANGES

logger = logging.getLogger(__name__)
DISCLAIMER = "This prediction is for educational purposes only and is not a medical diagnosis."


class Patient(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    age: int
    sex: int
    cp: int
    trestbps: int
    chol: int
    fbs: int
    restecg: int
    thalach: int
    exang: int
    oldpeak: float
    slope: int
    ca: int | None
    thal: int | None

    @field_validator(*FEATURES)
    @classmethod
    def validate_domain(cls, value, info: ValidationInfo):
        name = info.field_name
        if value is None:
            return value
        if name in CATEGORIES and value not in CATEGORIES[name]:
            raise ValueError(f"Codes autorisés : {CATEGORIES[name]}")
        if name in RANGES and not RANGES[name][0] <= value <= RANGES[name][1]:
            raise ValueError(f"Intervalle autorisé : {RANGES[name]}")
        return value


class Factor(BaseModel):
    feature: str
    shap_value: float
    impact: Literal["increases_risk", "decreases_risk", "neutral"]


class Prediction(BaseModel):
    prediction: Literal[0, 1]
    risk_probability: float
    model_version: str
    explainer_version: str
    run_id: str
    threshold: float
    shap_output_space: Literal["positive_class_log_odds"]
    top_factors: list[Factor]
    disclaimer: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.bundle = None
    app.state.explanation_lock = Lock()
    try:
        app.state.bundle = load_bundle(os.getenv("CARDIAC_RUN_ID"), os.getenv("CARDIAC_MODEL_VERSION"))
        logger.info("Bundle MLflow chargé, run %s", app.state.bundle.manifest["run_id"])
    except Exception:
        logger.exception("Échec du chargement du bundle MLflow")
    yield


app = FastAPI(title="Pipeline MLOps explicable Cleveland", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, error: RequestValidationError):
    details = [{key: issue[key] for key in ("loc", "type", "msg")} for issue in error.errors()]
    return JSONResponse(status_code=422, content={"detail": details})


def require_bundle(request: Request):
    bundle = request.app.state.bundle
    if bundle is None:
        raise HTTPException(status_code=503, detail="Bundle MLflow indisponible.")
    return bundle


@app.get("/health")
def health(request: Request):
    bundle = require_bundle(request)
    return {"status": "ready", **{name: bundle.manifest[name]
            for name in ("model_version", "explainer_version", "run_id")}}


@app.post("/predict", response_model=Prediction)
def predict(patient: Patient, request: Request):
    bundle = require_bundle(request)
    try:
        frame = pd.DataFrame([patient.model_dump()], columns=FEATURES, dtype=float)
        frame = transform(frame, bundle.manifest["fill"])
        probability = float(bundle.model.predict_proba(frame)[0, 1])
        with request.app.state.explanation_lock:
            values, base = explain(bundle.explainer, frame)
        verify_output(bundle.model, frame, values, base)
    except Exception as error:
        logger.error("Échec de l’inférence ou du calcul SHAP (%s)", type(error).__name__)
        raise HTTPException(status_code=500, detail="Erreur de calcul de la prédiction explicable.") from error
    threshold = bundle.manifest["threshold"]
    return Prediction(
        prediction=int(probability >= threshold), risk_probability=probability, threshold=threshold,
        model_version=bundle.manifest["model_version"], explainer_version=bundle.manifest["explainer_version"],
        run_id=bundle.manifest["run_id"], shap_output_space="positive_class_log_odds",
        top_factors=top_factors(values[0]), disclaimer=DISCLAIMER,
    )
