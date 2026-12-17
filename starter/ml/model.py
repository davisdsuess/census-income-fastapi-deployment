"""Model training, persistence, inference and evaluation helpers."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import fbeta_score, precision_score, recall_score

from starter.ml.data import process_data


def train_model(X_train, y_train):
    """
    Trains a machine learning model and returns it.

    Inputs
    ------
    X_train : np.ndarray
        Training data.
    y_train : np.ndarray
        Labels.
    Returns
    -------
    model : RandomForestClassifier
        Trained machine learning model.
    """
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=16,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def compute_model_metrics(y, preds):
    """
    Validates the trained machine learning model using precision, recall, and
    F1.

    Inputs
    ------
    y : np.ndarray
        Known labels, binarized.
    preds : np.ndarray
        Predicted labels, binarized.
    Returns
    -------
    precision : float
    recall : float
    fbeta : float
    """
    fbeta = fbeta_score(y, preds, beta=1, zero_division=1)
    precision = precision_score(y, preds, zero_division=1)
    recall = recall_score(y, preds, zero_division=1)
    return precision, recall, fbeta


def inference(model, X):
    """ Run model inferences and return the predictions.

    Inputs
    ------
    model : RandomForestClassifier
        Trained machine learning model.
    X : np.ndarray
        Data used for prediction.
    Returns
    -------
    preds : np.ndarray
        Predictions from the model.
    """
    return model.predict(X)


def save_artifact(obj, path):
    """Serialise a model or fitted encoder to ``path`` with joblib."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path, compress=3)
    return path


def load_artifact(path):
    """Load a model or fitted encoder that was saved with :func:`save_artifact`."""
    return joblib.load(path)


def compute_slice_metrics(data, feature, model, encoder, lb, categorical_features,
                          label="salary"):
    """
    Computes precision, recall and F1 for every unique value of ``feature``.

    Inputs
    ------
    data : pd.DataFrame
        Raw (unprocessed) data including the label column.
    feature : str
        Name of the categorical column whose value is held fixed.
    model : RandomForestClassifier
        Trained model.
    encoder : OneHotEncoder
        Fitted encoder.
    lb : LabelBinarizer
        Fitted label binarizer.
    categorical_features : list[str]
        Names of the categorical columns.
    label : str
        Name of the label column.
    Returns
    -------
    results : pd.DataFrame
        One row per slice with columns feature, value, n, precision, recall, f1.
    """
    rows = []
    for value in sorted(data[feature].unique()):
        subset = data[data[feature] == value]
        X_slice, y_slice, _, _ = process_data(
            subset, categorical_features=categorical_features, label=label,
            training=False, encoder=encoder, lb=lb,
        )
        preds = inference(model, X_slice)
        precision, recall, fbeta = compute_model_metrics(y_slice, preds)
        rows.append({
            "feature": feature,
            "value": value,
            "n": int(len(subset)),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(fbeta),
        })
    return pd.DataFrame(rows)


def format_slice_metrics(results):
    """Turns the output of :func:`compute_slice_metrics` into printable text."""
    lines = []
    for feature, group in results.groupby("feature", sort=False):
        lines.append(f"=== Feature: {feature} ===")
        for row in group.itertuples(index=False):
            lines.append(
                f"{feature} = {row.value} | n = {row.n} | "
                f"precision = {row.precision:.4f} | recall = {row.recall:.4f} | "
                f"f1 = {row.f1:.4f}"
            )
        lines.append("")
    return "\n".join(lines)


def predict_labels(model, encoder, lb, data, categorical_features):
    """Runs inference on raw rows and returns the decoded labels (e.g. ``">50K"``)."""
    X, _, _, _ = process_data(
        data, categorical_features=categorical_features, label=None,
        training=False, encoder=encoder, lb=lb,
    )
    preds = inference(model, X)
    return lb.inverse_transform(np.asarray(preds))
