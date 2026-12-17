"""FastAPI app that serves the census income classifier.

Endpoints
---------
GET  /         welcome message
POST /predict  income prediction (``<=50K`` or ``>50K``) for one person
"""
from typing import Literal

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from starter.ml.config import CAT_FEATURES, ENCODER_PATH, LB_PATH, MODEL_PATH
from starter.ml.model import load_artifact, predict_labels

EXAMPLE = {
    "age": 52,
    "workclass": "Self-emp-inc",
    "fnlgt": 287927,
    "education": "HS-grad",
    "education-num": 9,
    "marital-status": "Married-civ-spouse",
    "occupation": "Exec-managerial",
    "relationship": "Wife",
    "race": "White",
    "sex": "Female",
    "capital-gain": 15024,
    "capital-loss": 0,
    "hours-per-week": 40,
    "native-country": "United-States",
}


class CensusData(BaseModel):
    """One person's census record. Hyphenated column names are used as aliases."""

    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={"examples": [EXAMPLE]},
    )

    age: int = Field(..., examples=[52])
    workclass: str = Field(..., examples=["Self-emp-inc"])
    fnlgt: int = Field(..., examples=[287927])
    education: str = Field(..., examples=["HS-grad"])
    education_num: int = Field(..., alias="education-num", examples=[9])
    marital_status: str = Field(..., alias="marital-status", examples=["Married-civ-spouse"])
    occupation: str = Field(..., examples=["Exec-managerial"])
    relationship: str = Field(..., examples=["Wife"])
    race: str = Field(..., examples=["White"])
    sex: str = Field(..., examples=["Female"])
    capital_gain: int = Field(..., alias="capital-gain", examples=[15024])
    capital_loss: int = Field(..., alias="capital-loss", examples=[0])
    hours_per_week: int = Field(..., alias="hours-per-week", examples=[40])
    native_country: str = Field(..., alias="native-country", examples=["United-States"])


class Prediction(BaseModel):
    """Model output."""

    prediction: Literal["<=50K", ">50K"]


app = FastAPI(
    title="Census Income Classifier",
    description="Predicts whether a person earns more than $50K per year.",
    version="1.0.0",
)

model = load_artifact(MODEL_PATH)
encoder = load_artifact(ENCODER_PATH)
lb = load_artifact(LB_PATH)


@app.get("/")
async def welcome() -> dict[str, str]:
    """Return a greeting."""
    return {"message": "Welcome to the Census Income Classifier API!"}


@app.post("/predict")
async def predict(data: CensusData) -> Prediction:
    """Predict the salary class for one census record."""
    row = pd.DataFrame([data.model_dump(by_alias=True)])
    label = predict_labels(model, encoder, lb, row, CAT_FEATURES)[0]
    return Prediction(prediction=str(label))
