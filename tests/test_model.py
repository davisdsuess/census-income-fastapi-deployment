"""Unit tests for the data processing and model functions."""
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelBinarizer, OneHotEncoder

from starter.ml.config import CAT_FEATURES, DATA_PATH, LABEL
from starter.ml.data import process_data
from starter.ml.model import (compute_model_metrics, compute_slice_metrics,
                              inference, load_artifact, save_artifact,
                              train_model)


@pytest.fixture(scope="module")
def sample():
    """A small, reproducible sample of the cleaned census data."""
    data = pd.read_csv(DATA_PATH)
    return data.sample(n=1000, random_state=0)


@pytest.fixture(scope="module")
def processed(sample):
    """The sample processed in training mode."""
    return process_data(sample, categorical_features=CAT_FEATURES, label=LABEL,
                        training=True)


@pytest.fixture(scope="module")
def trained(processed):
    """A model trained on the processed sample."""
    X, y, _, _ = processed
    return train_model(X, y)


def test_process_data(sample, processed):
    """process_data returns aligned arrays and fitted encoders."""
    X, y, encoder, lb = processed
    assert isinstance(X, np.ndarray)
    assert X.shape[0] == y.shape[0] == len(sample)
    assert set(np.unique(y)) <= {0, 1}
    assert isinstance(encoder, OneHotEncoder)
    assert isinstance(lb, LabelBinarizer)


def test_train_model_returns_random_forest(trained):
    """train_model returns a fitted RandomForestClassifier."""
    assert isinstance(trained, RandomForestClassifier)
    assert hasattr(trained, "estimators_")


def test_inference_shape_and_values(trained, processed):
    """inference returns one binary prediction per row."""
    X, _, _, _ = processed
    preds = inference(trained, X)
    assert preds.shape == (X.shape[0],)
    assert set(np.unique(preds)) <= {0, 1}


def test_compute_model_metrics():
    """Metrics are correct on a hand-checked example."""
    y = np.array([1, 1, 0, 0])
    preds = np.array([1, 0, 1, 0])
    precision, recall, fbeta = compute_model_metrics(y, preds)
    assert precision == pytest.approx(0.5)
    assert recall == pytest.approx(0.5)
    assert fbeta == pytest.approx(0.5)


def test_compute_slice_metrics(sample, processed, trained):
    """One row of metrics for every unique value of the sliced feature."""
    _, _, encoder, lb = processed
    result = compute_slice_metrics(sample, "education", trained, encoder, lb,
                                   CAT_FEATURES)
    assert len(result) == sample["education"].nunique()
    assert result["n"].sum() == len(sample)
    assert result[["precision", "recall", "f1"]].apply(
        lambda col: col.between(0, 1).all()).all()


def test_save_and_load_artifact(tmp_path, trained, processed):
    """A saved model loads back and gives identical predictions."""
    X, _, _, _ = processed
    path = save_artifact(trained, tmp_path / "model.pkl")
    loaded = load_artifact(path)
    np.testing.assert_array_equal(inference(loaded, X), inference(trained, X))
