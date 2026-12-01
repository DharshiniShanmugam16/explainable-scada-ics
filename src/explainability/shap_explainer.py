"""SHAP explanations for anomalous LSTM autoencoder windows."""

from __future__ import annotations

import json
import os
import sys
import subprocess
from typing import Iterable, Optional

import numpy as np


def _run_in_project_environment() -> None:
    """Route module execution to .venv when terminal Python is outside it."""
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    if os.name == "nt":
        venv_python = os.path.join(project_root, ".venv", "Scripts", "python.exe")
    else:
        venv_python = os.path.join(project_root, ".venv", "bin", "python")

    if not os.path.exists(venv_python):
        return

    current_python = os.path.realpath(sys.executable).lower()
    selected_python = os.path.realpath(venv_python).lower()
    if current_python == selected_python:
        return

    completed = subprocess.run(
        [venv_python, "-m", "src.explainability.shap_explainer"],
        cwd=project_root,
    )
    raise SystemExit(completed.returncode)


class AutoencoderSHAPExplainer:
    """Explain reconstruction-error anomalies using a SHAP Kernel explainer."""

    def __init__(
        self,
        model,
        background_windows: np.ndarray,
        feature_names: Iterable[str],
        background_samples: int = 20,
    ):
        try:
            import shap
        except ImportError as exc:
            raise ImportError("SHAP is required. Install dependencies with: pip install -r requirements.txt") from exc

        background_windows = np.asarray(background_windows, dtype=np.float32)
        if background_windows.ndim != 3:
            raise ValueError("background_windows must have shape (samples, timesteps, features)")

        self.model = model
        self.feature_names = list(feature_names)
        self.window_shape = background_windows.shape[1:]
        self._shap = shap

        n_background = min(background_samples, len(background_windows))
        if n_background == 0:
            raise ValueError("background_windows cannot be empty")

        indices = np.linspace(0, len(background_windows) - 1, n_background, dtype=int)
        background = background_windows[indices].reshape(n_background, -1)

        def reconstruction_error(flat_windows: np.ndarray) -> np.ndarray:
            windows = np.asarray(flat_windows, dtype=np.float32).reshape((-1, *self.window_shape))
            reconstructed = self.model.predict(windows, verbose=0)
            return np.mean(np.square(windows - reconstructed), axis=(1, 2))

        self.explainer = shap.KernelExplainer(reconstruction_error, background)

    def explain(
        self,
        windows: np.ndarray,
        threshold: float,
        nsamples: int = 100,
        attack_types: Optional[Iterable[str]] = None,
    ) -> dict:
        """Return a JSON-ready explanation for anomalous windows only."""
        windows = np.asarray(windows, dtype=np.float32)
        if windows.ndim != 3:
            raise ValueError("windows must have shape (samples, timesteps, features)")

        errors = np.mean(
            np.square(windows - self.model.predict(windows, verbose=0)),
            axis=(1, 2),
        )
        anomaly_indices = np.flatnonzero(errors > threshold)
        if len(anomaly_indices) == 0:
            return {"status": "success", "anomaly_count": 0, "global_feature_importance": [], "explanations": []}

        anomaly_indices = anomaly_indices[:24]
        anomaly_windows = windows[anomaly_indices]
        flat_anomalies = anomaly_windows.reshape(len(anomaly_windows), -1)
        shap_values = self.explainer.shap_values(flat_anomalies, nsamples=nsamples)
        if isinstance(shap_values, list):
            shap_values = shap_values[0]
        shap_values = np.asarray(shap_values)

        timesteps, n_features = self.window_shape
        if len(self.feature_names) != n_features:
            raise ValueError("feature_names length must match the number of features")

        reshape_shape = (len(anomaly_windows), timesteps, n_features)
        by_feature = np.abs(shap_values.reshape(reshape_shape)).mean(axis=(0, 1))
        by_feature_total = float(by_feature.sum())

        if by_feature_total > 0:
            percent = by_feature / by_feature_total * 100.0
        else:
            percent = np.zeros_like(by_feature)

        global_importance = sorted(
            (
                {
                    "feature": name,
                    "importance": float(by_feature[index]),
                    "percentage": float(percent[index]),
                }
                for index, name in enumerate(self.feature_names)
            ),
            key=lambda item: item["importance"],
            reverse=True,
        )

        types = list(attack_types) if attack_types is not None else [None] * len(anomaly_indices)
        if len(types) == len(windows):
            types = [types[index] for index in anomaly_indices]
        explanations = []
        for offset, window_index in enumerate(anomaly_indices):
            window_values = shap_values[offset].reshape(timesteps, n_features)
            feature_contributions = []
            for feature_index, feature_name in enumerate(self.feature_names):
                contribution = float(np.abs(window_values[:, feature_index]).mean())
                signed_contribution = float(window_values[:, feature_index].sum())
                latest_value = float(anomaly_windows[offset, -1, feature_index])
                feature_contributions.append({
                    "feature": feature_name,
                    "mean_absolute_shap": contribution,
                    "signed_shap": signed_contribution,
                    "latest_value": latest_value,
                })

            feature_contributions.sort(key=lambda item: item["mean_absolute_shap"], reverse=True)
            attack_type = types[offset] if offset < len(types) else None
            explanations.append({
                "window_index": int(window_index),
                "reconstruction_error": float(errors[window_index]),
                "threshold": float(threshold),
                "severity": "high" if float(errors[window_index]) >= threshold * 2 else "medium",
                "attack_type": attack_type,
                "top_features": feature_contributions,
                "summary": self.build_summary(feature_contributions, attack_type),
            })

        return {
            "status": "success",
            "threshold": float(threshold),
            "anomaly_count": int(len(anomaly_indices)),
            "global_feature_importance": global_importance,
            "explanations": explanations,
        }

    @staticmethod
    def build_summary(feature_contributions: list[dict], attack_type: Optional[str]) -> str:
        if not feature_contributions:
            return "No contributing features were identified."
        top = feature_contributions[0]
        direction = "higher than normal" if top["signed_shap"] > 0 else "lower than normal"
        attack = f" ({attack_type})" if attack_type else ""
        return f"Anomalous behavior{attack} is mainly driven by {top['feature']} readings, which are {direction}."


def save_report(report: dict, path: str = "reports/shap_report.json") -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)


def main() -> None:
    import csv

    from tensorflow import keras

    config_path = "models/saved/config.json"
    test_path = "data/processed/test_scaled.csv"
    model_path = "models/saved/lstm_autoencoder.keras"

    with open(config_path, encoding="utf-8") as file:
        config = json.load(file)

    model = keras.models.load_model(model_path)
    feature_names = config["feature_columns"]
    rows = []
    attack_types = []
    row_labels = []
    with open(test_path, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            rows.append([float(row[name]) for name in feature_names])
            is_attack = int(float(row["label"])) == 1
            row_labels.append(is_attack)
            attack_types.append(row.get("attack_type", "unknown") if is_attack else "normal")

    data = np.asarray(rows, dtype=np.float32)
    windows = __import__("src.model.autoencoder", fromlist=["make_windows"]).make_windows(
        data, window_size=config["window_size"]
    )
    window_types = []
    window_is_attack = []
    window_size = config["window_size"]
    for start in range(len(windows)):
        label_window = row_labels[start:start + window_size]
        type_window = attack_types[start:start + window_size]
        is_attack = any(label_window)
        window_is_attack.append(is_attack)
        window_types.append(next((value for value in type_window if value != "normal"), "normal") if is_attack else "normal")

    normal_windows = windows[np.array([not is_attack for is_attack in window_is_attack])]
    background_windows = normal_windows if len(normal_windows) > 0 else windows
    explainer = AutoencoderSHAPExplainer(model, background_windows, feature_names, background_samples=20)
    report = explainer.explain(windows, config["threshold"], nsamples=100, attack_types=window_types)
    report["model"] = model_path
    report["feature_columns"] = feature_names
    save_report(report)
    print(json.dumps(report, indent=2)[:5000])


if __name__ == "__main__":
    _run_in_project_environment()
    main()
