import csv
import json
import os
import random
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.data.load_data import load_dataset

PROCESSED_DIR = os.path.join("data", "processed")
MODELS_DIR = os.path.join("models", "saved")


def min_max_scale(values, minimum, maximum):
    if maximum == minimum:
        return 0.0
    return (values - minimum) / (maximum - minimum)


def preprocess_data():
    """Cleans, splits, and scales the dataset for the LSTM Autoencoder."""
    print("Loading mapped dataset...")
    rows = load_dataset()

    features = ["pressure", "flow_rate", "temperature", "command"]

    def parse_float(value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0

    normal_rows = [row for row in rows if str(row.get("label", "0")).strip() == "0"]
    attack_rows = [row for row in rows if str(row.get("label", "0")).strip() == "1"]

    train_size = int(len(normal_rows) * 0.8)
    train_rows = normal_rows[:train_size]
    test_rows = normal_rows[train_size:] + attack_rows
    rng = random.Random(42)
    rng.shuffle(test_rows)

    print(f"Training Set (Normal Only): {len(train_rows)} rows")
    print(f"Testing Set (Mixed): {len(test_rows)} rows")

    minimums = []
    maximums = []
    for feature in features:
        values = [parse_float(row.get(feature, 0)) for row in train_rows]
        minimums.append(min(values) if values else 0.0)
        maximums.append(max(values) if values else 1.0)

    scaler = {"feature_columns": features, "mins": minimums, "maxs": maximums}

    def scale_row(row):
        scaled = {}
        for idx, feature in enumerate(features):
            scaled[feature] = min_max_scale(parse_float(row.get(feature, 0)), minimums[idx], maximums[idx])
        scaled["label"] = row.get("label", "0")
        scaled["attack_type"] = row.get("attack_type", "normal")
        return scaled

    train_scaled = [scale_row(row) for row in train_rows]
    test_scaled = [scale_row(row) for row in test_rows]

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    fieldnames = [*features, "label", "attack_type"]
    with open(os.path.join(PROCESSED_DIR, "train_scaled.csv"), "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(train_scaled)

    with open(os.path.join(PROCESSED_DIR, "test_scaled.csv"), "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(test_scaled)

    with open(os.path.join(MODELS_DIR, "scaler.save"), "w") as scaler_file:
        json.dump(scaler, scaler_file, indent=2)

    print("Preprocessing complete. Scaled data saved to data/processed/")


if __name__ == "__main__":
    preprocess_data()