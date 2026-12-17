"""Tests for the FastAPI app."""
from fastapi.testclient import TestClient

from main import app

client = TestClient(app)

HIGH_INCOME = {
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

LOW_INCOME = {
    "age": 23,
    "workclass": "Private",
    "fnlgt": 122272,
    "education": "HS-grad",
    "education-num": 9,
    "marital-status": "Never-married",
    "occupation": "Handlers-cleaners",
    "relationship": "Own-child",
    "race": "White",
    "sex": "Male",
    "capital-gain": 0,
    "capital-loss": 0,
    "hours-per-week": 30,
    "native-country": "United-States",
}


def test_get_root():
    """GET / returns 200 and the welcome message."""
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "Welcome to the Census Income Classifier API!"}


def test_post_predict_above_50k():
    """POST /predict returns >50K for a high-income profile."""
    response = client.post("/predict", json=HIGH_INCOME)
    assert response.status_code == 200
    assert response.json() == {"prediction": ">50K"}


def test_post_predict_at_most_50k():
    """POST /predict returns <=50K for a low-income profile."""
    response = client.post("/predict", json=LOW_INCOME)
    assert response.status_code == 200
    assert response.json() == {"prediction": "<=50K"}


def test_post_predict_rejects_missing_field():
    """POST /predict returns 422 when a required field is missing."""
    payload = dict(LOW_INCOME)
    payload.pop("education-num")
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
