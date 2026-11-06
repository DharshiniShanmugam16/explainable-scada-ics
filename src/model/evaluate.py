"""
Scores the frozen model against the FULL labeled test set.

WHAT: Loads data/processed/test_labeled.csv (both normal and attack rows,
      with a ground-truth `label` column), runs it through the trained
      model, and reports precision, recall, F1, and ROC-AUC.

WHY: This is the number you say out loud when a visitor asks "how accurate
     is it?" Also your last chance to catch a badly-tuned threshold before
     freezing the model.

Run: python -m src.model.evaluate
"""

import csv
import json
import os

import numpy as np
from tensorflow import keras

from src.model.autoencoder import make_windows
from src.model.threshold import compute_reconstruction_error, classify

TEST_DATA_PATH = "data/processed/test_scaled.csv"
MODEL_PATH = "models/saved/lstm_autoencoder.keras"
LEGACY_MODEL_PATH = "models/saved/lstm_autoencoder.h5"
CONFIG_PATH = "models/saved/config.json"
REPORT_PATH = "reports/evaluation_report.json"
LEGACY_REPORT_PATH = "reports/model_report.json"


def load_dataset(path: str, feature_columns):
    rows = []
    labels = []
    with open(path, newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        missing = [c for c in ["label", *feature_columns] if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"Missing expected columns in {path}: {missing}")
        for row in reader:
            rows.append([float(row[c]) for c in feature_columns])
            labels.append(int(float(row["label"])))
    return np.asarray(rows, dtype=np.float32), np.asarray(labels, dtype=int)


def precision_score(y_true, y_pred):
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    return tp / (tp + fp) if (tp + fp) else 0.0


def recall_score(y_true, y_pred):
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    return tp / (tp + fn) if (tp + fn) else 0.0


def f1_score(y_true, y_pred):
    p = precision_score(y_true, y_pred)
    r = recall_score(y_true, y_pred)
    return 2 * p * r / (p + r) if (p + r) else 0.0


def confusion_matrix(y_true, y_pred):
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    tp = np.sum((y_true == 1) & (y_pred == 1))
    return np.array([[tn, fp], [fn, tp]], dtype=int)


def roc_auc_score(y_true, scores):
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    total = 0.0
    for p in pos:
        total += np.sum((neg < p)) + 0.5 * np.sum((neg == p))
    return total / (len(pos) * len(neg))


def window_labels(labels: np.ndarray, window_size: int) -> np.ndarray:
    """
    A window is labeled ANOMALY if ANY reading inside it was part of an
    attack. Must use the same window_size/stride as make_windows.
    """
    n = len(labels) - window_size + 1
    return np.array([1 if labels[i:i + window_size].max() > 0 else 0 for i in range(n)])


def save_eval_report(report):
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2)
    with open(LEGACY_REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2)


def main():
    steps = []
    with open(CONFIG_PATH) as f:
        config = json.load(f)

    print("\n=== Step 1: Load saved model and test data ===")
    model_file = MODEL_PATH if os.path.exists(MODEL_PATH) else LEGACY_MODEL_PATH
    model = keras.models.load_model(model_file)
    data, labels = load_dataset(TEST_DATA_PATH, config["feature_columns"])
    steps.append({"step": "load_model_data", "status": "success", "detail": f"Loaded model={model_file}, rows={len(data)}, labels={len(labels)}"})

    print("\n=== Step 2: Build windows from test data ===")
    windows = make_windows(data, window_size=config["window_size"])
    true_labels = window_labels(labels, config["window_size"])
    steps.append({"step": "build_windows", "status": "success", "detail": f"Windows={len(windows)}, true_labels={len(true_labels)}"})

    print("\n=== Step 3: Compute reconstruction error ===")
    errors = compute_reconstruction_error(model, windows)
    steps.append({"step": "reconstruction_error", "status": "success", "detail": f"Error stats mean={np.mean(errors):.6f}, std={np.std(errors):.6f}"})

    print("\n=== Step 4: Classify anomalies using threshold ===")
    predictions = classify(errors, config["threshold"])
    cm = confusion_matrix(true_labels, predictions)
    steps.append({"step": "classification", "status": "success", "detail": f"threshold={config['threshold']:.6f}; predicted_anomalies={int(predictions.sum())}"})

    precision = precision_score(true_labels, predictions)
    recall = recall_score(true_labels, predictions)
    f1 = f1_score(true_labels, predictions)
    auc = roc_auc_score(true_labels, errors)

    print("Confusion matrix [[TN FP] [FN TP]]:")
    print(cm)
    print(f"Precision: {precision:.3f}")
    print(f"Recall:    {recall:.3f}")
    print(f"F1-score:  {f1:.3f}")
    print(f"ROC-AUC:   {auc:.3f}")

    report = {
        "pipeline": "LSTM Autoencoder Anomaly Detection",
        "stage": "evaluation",
        "status": "success",
        "model_file": model_file,
        "steps": steps,
        "dataset": {
            "source_file": TEST_DATA_PATH,
            "feature_columns": config["feature_columns"],
            "rows": int(len(data)),
            "windows": int(len(windows)),
            "true_anomalies": int(np.sum(true_labels)),
            "predicted_anomalies": int(np.sum(predictions)),
        },
        "summary": {
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "roc_auc": float(auc) if not np.isnan(auc) else None,
            "confusion_matrix": cm.tolist(),
            "threshold": float(config["threshold"]),
        },
    }
    save_eval_report(report)

    print("\nIf recall is low (missing attacks) -> lower k in train.py, retrain.")
    print("If precision is low (false alarms) -> raise k in train.py, retrain.")


if __name__ == "__main__":
    main()