# Census Income Classifier: FastAPI on Render with CI/CD

Project 3 of the Udacity **Machine Learning DevOps Engineer** Nanodegree (nd0821):
*Deploying an ML Model to a Cloud Application Platform with FastAPI*.

A random forest predicts whether a person earns more than $50K per year from the UCI
Census Income data. The model is tested, evaluated on data slices, documented with a
model card, served through a FastAPI REST API and shipped through a GitHub Actions CI
pipeline that gates continuous deployment on Render.

- **Repository platform:** GitHub
- **Repository URL:** https://github.com/davisdsuess/census-income-fastapi-deployment
- **Live API:** `<LIVE_URL>` (set after the Render service is created, see [Deployment](#deployment))

## Repository layout

```
.
├── .github/workflows/ci.yml   # CI: flake8 + pytest on push / PR to main (Python 3.13)
├── data/
│   ├── census.csv             # raw data from the starter (spaces after every comma)
│   └── census_clean.csv       # cleaned data (spaces removed, column names unchanged)
├── model/
│   ├── model.pkl              # trained RandomForestClassifier
│   ├── encoder.pkl            # fitted OneHotEncoder
│   ├── lb.pkl                 # fitted LabelBinarizer
│   └── metrics.json           # test-set metrics of the saved model
├── screenshots/               # rubric screenshots
├── starter/
│   ├── clean_data.py          # removes the spaces from census.csv
│   ├── train_model.py         # trains, evaluates, writes slice_output.txt, saves artifacts
│   └── ml/
│       ├── config.py          # feature names and artifact paths
│       ├── data.py            # process_data (one-hot encoding, label binarizing)
│       └── model.py           # train/save/load, inference, metrics, slice metrics
├── tests/
│   ├── test_model.py          # 6 unit tests for the ML functions
│   └── test_api.py            # 4 API tests (GET, POST >50K, POST <=50K, POST 422)
├── main.py                    # FastAPI app
├── live_post.py               # POSTs to the live API with requests
├── model_card.md              # model card
├── slice_output.txt           # metrics for every value of every categorical feature
├── render.yaml                # Render Blueprint (auto-deploy only after checks pass)
├── sanitycheck.py             # Udacity rubric helper
├── requirements.txt
└── setup.py
```

## Setup

Python 3.13 is used for development, CI and Render.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

`requirements.txt` was trimmed from the starter list to the packages the project uses
(the Jupyter, Aequitas and Flask pins were removed), and `flake8` and `joblib` were added.

## Data

`data/census.csv` has a space after every comma. `python -m starter.clean_data` strips
every field and writes `data/census_clean.csv`; the column names (with hyphens) are not
changed. Values of `?` (missing `workclass`, `occupation`, `native-country`) are kept as
their own category.

## Train the model

```bash
python -m starter.train_model
```

The script splits the data 80/20 (stratified, `random_state=42`), fits the encoder,
label binarizer and a `RandomForestClassifier`, prints the test metrics, writes
`slice_output.txt` and saves the artifacts to `model/`.

Test-set metrics of the committed model (6,513 rows):

| Precision | Recall | F1 |
|-----------|--------|--------|
| 0.7928 | 0.5880 | 0.6752 |

See [model_card.md](model_card.md) for details and [slice_output.txt](slice_output.txt)
for the performance on each value of `education` and of the other categorical features.

The model artifacts are ignored by the starter `.gitignore`; the required files were
added individually with `git add -f model/model.pkl model/encoder.pkl model/lb.pkl`
(the same for `data/census_clean.csv` and each screenshot).

## Tests and lint

```bash
pytest -v                    # 10 tests
flake8 .                     # config in setup.cfg (max line length 100)
python sanitycheck.py        # enter: tests/test_api.py
```

## API

```bash
uvicorn main:app --reload
```

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Welcome message |
| POST | `/predict` | Returns `{"prediction": "<=50K"}` or `{"prediction": ">50K"}` |

The request body is validated with the Pydantic model `CensusData`. Hyphenated column
names (`education-num`, `marital-status`, `capital-gain`, `capital-loss`,
`hours-per-week`, `native-country`) are mapped with field aliases, so the CSV column
names are used unchanged in the JSON body. Example values are shown in the interactive
docs at `/docs` ([screenshot](screenshots/example.png)).

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "age": 52, "workclass": "Self-emp-inc", "fnlgt": 287927, "education": "HS-grad",
  "education-num": 9, "marital-status": "Married-civ-spouse",
  "occupation": "Exec-managerial", "relationship": "Wife", "race": "White",
  "sex": "Female", "capital-gain": 15024, "capital-loss": 0, "hours-per-week": 40,
  "native-country": "United-States"}'
# {"prediction":">50K"}
```

## Continuous integration

`.github/workflows/ci.yml` runs on every push and pull request to `main`/`master`:
Python 3.13 → install requirements → `flake8 .` → `pytest -v`.

## Deployment

The app is deployed on [Render](https://render.com) from the `main` branch, using the
Blueprint in `render.yaml`:

- build: `pip install -r requirements.txt && pip install -e .`
- start: `uvicorn main:app --host 0.0.0.0 --port $PORT`
- `autoDeployTrigger: checksPass`: Render deploys a new commit on `main` only after
  the GitHub checks (the CI workflow with flake8 and pytest) have passed.
- No deployment credentials are stored in the repository; Render connects to GitHub
  through its GitHub app.

Query the live API:

```bash
LIVE_URL=<LIVE_URL> python live_post.py
```

## Screenshots

| File | Content | Status |
|------|---------|--------|
| `screenshots/example.png` | FastAPI docs with the request example | done |
| `screenshots/continuous_integration.png` | passing GitHub Actions run | pending |
| `screenshots/continuous_deployment.png` | Render auto-deploy "After CI checks pass" enabled | pending |
| `screenshots/live_get.png` | browser showing GET `/` on the live URL | pending |
| `screenshots/live_post.png` | output of `live_post.py` against the live URL | pending |

## License

Starter code © Udacity, see [LICENSE.txt](LICENSE.txt).
