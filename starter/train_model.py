"""Script to train the census income model.

Loads the cleaned census data, makes a stratified 80/20 train-test split,
fits the encoder, label binarizer and a random forest, evaluates the model on
the test split, writes per-slice metrics to ``slice_output.txt`` and saves the
model and preprocessing artifacts to ``model/``.

Run from the project root::

    python -m starter.train_model
"""
import json

import pandas as pd
from sklearn.model_selection import train_test_split

from starter.clean_data import clean_census
from starter.ml.config import (CAT_FEATURES, DATA_PATH, ENCODER_PATH, LABEL,
                               LB_PATH, MODEL_DIR, MODEL_PATH,
                               SLICE_OUTPUT_PATH)
from starter.ml.data import process_data
from starter.ml.model import (compute_model_metrics, compute_slice_metrics,
                              format_slice_metrics, inference, save_artifact,
                              train_model)


def main():
    """Train, evaluate and persist the model and its artifacts."""
    if not DATA_PATH.exists():
        clean_census()
    data = pd.read_csv(DATA_PATH)

    train, test = train_test_split(
        data, test_size=0.20, random_state=42, stratify=data[LABEL]
    )

    X_train, y_train, encoder, lb = process_data(
        train, categorical_features=CAT_FEATURES, label=LABEL, training=True
    )
    X_test, y_test, _, _ = process_data(
        test, categorical_features=CAT_FEATURES, label=LABEL, training=False,
        encoder=encoder, lb=lb,
    )

    model = train_model(X_train, y_train)

    precision, recall, fbeta = compute_model_metrics(y_test, inference(model, X_test))
    metrics = {
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(fbeta), 4),
    }
    print("Test metrics:", json.dumps(metrics))

    save_artifact(model, MODEL_PATH)
    save_artifact(encoder, ENCODER_PATH)
    save_artifact(lb, LB_PATH)
    with open(MODEL_DIR / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    # Slice metrics on the held-out test data. Education comes first, followed
    # by the remaining categorical features.
    ordered = ["education"] + [f for f in CAT_FEATURES if f != "education"]
    slices = pd.concat(
        [compute_slice_metrics(test, feature, model, encoder, lb, CAT_FEATURES)
         for feature in ordered],
        ignore_index=True,
    )
    with open(SLICE_OUTPUT_PATH, "w", encoding="utf-8") as fh:
        fh.write(
            "Model performance on slices of the test data (n = number of rows "
            "in the slice).\n\n"
        )
        fh.write(format_slice_metrics(slices))
    print(f"Slice metrics written to {SLICE_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
