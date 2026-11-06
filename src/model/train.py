"""
Trains the real LSTM Autoencoder on Ashish's real, scaled normal data.

WHAT: Loads data/processed/train_normal.csv, builds windows, trains the
      autoencoder, picks a threshold, and saves both the model and a
      config.json with everything needed to use it later.

WHY: This produces the ONE trained model file that Narain's SHAP explainer
     and Pranesh's dashboard both load.

Run: python -m src.model.train
"""

import csv
import json
import os

import numpy as np

from src.model.autoencoder import build_lstm_autoencoder, make_windows
from src.model.threshold import compute_reconstruction_error, pick_threshold

FEATURE_COLUMNS = ["pressure", "flow_rate", "temperature"]
TRAIN_DATA_PATH = "data/processed/train_scaled.csv"
WINDOW_SIZE = 30
EPOCHS = 20
BATCH_SIZE = 32
K_THRESHOLD = 3.0
MODEL_DIR = "models/saved"
REPORT_DIR = "reports"
MODEL_FILENAME = "lstm_autoencoder.keras"
TRAIN_REPORT_PATH = os.path.join(REPORT_DIR, "training_report.json")
MODEL_REPORT_PATH = os.path.join(REPORT_DIR, "model_report.json")


def save_report(report):
    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(TRAIN_REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2)
    with open(MODEL_REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved project summary reports: {TRAIN_REPORT_PATH} and {MODEL_REPORT_PATH}")


def load_normal_data() -> np.ndarray:
    rows = []
    with open(TRAIN_DATA_PATH, newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        missing = [c for c in FEATURE_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"Missing expected columns from Ashish's data: {missing}")
        for row in reader:
            rows.append([float(row[c]) for c in FEATURE_COLUMNS])

    if not rows:
        raise ValueError(f"No rows found in {TRAIN_DATA_PATH}")

    return np.asarray(rows, dtype=np.float32)


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    steps = []

    print("\n=== Step 1: Load normal training data ===")
    data = load_normal_data()
    steps.append({"step": "data_loading", "status": "success", "detail": f"Loaded {len(data)} rows from {TRAIN_DATA_PATH}"})

    print("\n=== Step 2: Create time windows ===")
    windows = make_windows(data, window_size=WINDOW_SIZE)
    steps.append({"step": "window_creation", "status": "success", "detail": f"Built {windows.shape[0]} windows of shape {windows.shape[1:]}"})
    print(f"Built {windows.shape[0]} windows of shape {windows.shape[1:]}")

    split = int(0.9 * len(windows))
    train_windows, val_windows = windows[:split], windows[split:]
    steps.append({"step": "train_validation_split", "status": "success", "detail": f"Train={len(train_windows)}, Validation={len(val_windows)}"})

    print("\n=== Step 3: Build LSTM autoencoder ===")
    model = build_lstm_autoencoder(window_size=WINDOW_SIZE, n_features=len(FEATURE_COLUMNS))
    model.summary()
    steps.append({"step": "model_build", "status": "success", "detail": "LSTM autoencoder constructed with latent bottleneck"})

    print("\n=== Step 4: Train the model ===")
    history = model.fit(
        train_windows, train_windows,
        validation_data=(val_windows, val_windows),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=1,
    )
    train_loss = float(history.history["loss"][-1])
    val_loss = float(history.history["val_loss"][-1])
    print("Final train loss:", train_loss)
    print("Final validation loss:", val_loss)
    steps.append({"step": "model_training", "status": "success", "detail": f"train_loss={train_loss:.6f}, val_loss={val_loss:.6f}"})

    print("\n=== Step 5: Pick anomaly threshold ===")
    val_errors = compute_reconstruction_error(model, val_windows)
    threshold = pick_threshold(val_errors, k=K_THRESHOLD)
    steps.append({"step": "threshold_selection", "status": "success", "detail": f"threshold={float(threshold):.6f}"})

    print("\n=== Step 6: Save model and config ===")
    model.save(os.path.join(MODEL_DIR, MODEL_FILENAME))
    config = {
        "window_size": WINDOW_SIZE,
        "feature_columns": FEATURE_COLUMNS,
        "threshold": float(threshold),
        "k_threshold": K_THRESHOLD,
        "model_file": MODEL_FILENAME,
    }
    with open(os.path.join(MODEL_DIR, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    steps.append({"step": "save_model", "status": "success", "detail": f"Saved {MODEL_FILENAME} and config.json in {MODEL_DIR}"})

    report = {
        "pipeline": "LSTM Autoencoder Anomaly Detection",
        "stage": "training",
        "status": "success",
        "model_name": MODEL_FILENAME,
        "steps": steps,
        "dataset": {
            "source_file": TRAIN_DATA_PATH,
            "feature_columns": FEATURE_COLUMNS,
            "rows_loaded": int(data.shape[0]),
            "windows_created": int(windows.shape[0]),
            "train_windows": int(train_windows.shape[0]),
            "validation_windows": int(val_windows.shape[0]),
        },
        "summary": {
            "window_size": WINDOW_SIZE,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
            "threshold": float(threshold),
            "model_file": MODEL_FILENAME,
            "k_threshold": float(K_THRESHOLD),
        },
    }
    save_report(report)

    print("Done. Model + config saved to", MODEL_DIR)
    print("The trained model is ready to load for evaluation and reporting.")


if __name__ == "__main__":
    main()