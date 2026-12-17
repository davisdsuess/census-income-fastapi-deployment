"""Send one POST request to the deployed API and print the result.

Usage::

    python live_post.py                      # uses LIVE_URL below
    LIVE_URL=https://my-app.onrender.com python live_post.py
"""
import os

import requests

# Replace with the URL of the deployed Render service, or set LIVE_URL.
LIVE_URL = os.environ.get("LIVE_URL", "https://census-income-fastapi.onrender.com")

SAMPLE = {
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


def main() -> None:
    """POST the sample record to /predict and print status code and prediction."""
    response = requests.post(f"{LIVE_URL.rstrip('/')}/predict", json=SAMPLE, timeout=60)
    print(f"Status code: {response.status_code}")
    print(f"Inference result: {response.json()}")


if __name__ == "__main__":
    main()
