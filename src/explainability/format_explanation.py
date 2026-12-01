"""Present SHAP anomaly explanations for terminal and dashboard clients."""

from typing import Iterable


def format_feature_list(features: Iterable[dict], limit: int = 3) -> str:
    items = list(features)[:limit]
    if not items:
        return "No feature attribution is available."
    parts = []
    for item in items:
        parts.append(f"{item['feature']} ({item.get('percentage', 0):.1f}% impact)")
    return ", ".join(parts)


def format_anomaly(anomaly: dict) -> str:
    return (
        f"Window {anomaly.get('window_index', '?')}: "
        f"{anomaly.get('summary', 'Anomalous behavior detected')} "
        f"Reconstruction error {float(anomaly.get('reconstruction_error', 0)):.6f}."
    )
