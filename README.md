# Explainable SCADA Intrusion Detection System

An explainable intrusion detection project for industrial control systems. The system uses an LSTM autoencoder to detect anomalous SCADA behavior and SHAP to explain which sensor features contribute most to an anomaly.

## Project Overview

- Data loading and preprocessing for SCADA/ICS sensor data
- LSTM autoencoder for anomaly detection
- Reconstruction-error threshold classification
- SHAP-based feature and window explanations
- Web dashboard for model, evaluation, and explainability results

## Main Components

- `src/data/` — dataset loading, preprocessing, scaling, and stream simulation
- `src/model/` — LSTM autoencoder, training, thresholding, and evaluation
- `src/explainability/` — SHAP explanations and explanation formatting
- `src/dashboard/` — dashboard application components
- `ui/` — browser dashboard interface
- `reports/` — generated training, evaluation, and SHAP reports
- `tests/` — preprocessing, model, and explainer tests

## Individual Contributions

### Dharshini Shanmugam (@DharshiniShanmugam16)

- Established the initial repository structure and project pipeline.
- Implemented SCADA data loading and mapped raw sensor fields into the project schema.
- Developed preprocessing for normal-versus-attack dataset separation, train/test splitting, and min-max scaling.
- Created overlapping time-window generation for the LSTM sequence model.
- Designed and trained the LSTM autoencoder using normal operating data and a latent bottleneck architecture.
- Implemented reconstruction-error calculation, anomaly threshold selection, model evaluation, and result reporting.

### Narain Surya (@narainsurya)

- Implemented the SHAP-based explainability module for anomalous LSTM windows.
- Added feature-level and window-level reconstruction-error explanations.
- Added SHAP report generation for anomaly count, feature importance, severity, and attack types.
- Integrated Explainable AI panels into the web dashboard.
- Added dashboard styling and loading logic for SHAP feature bars and anomaly insight cards.

## Run the Explainable AI Module

From the project root:

```powershell
python -m src.explainability.shap_explainer
```

This generates `reports/shap_report.json`.

## Run the Dashboard

```powershell
python -m http.server 8000
```

Open:

```text
http://localhost:8000/ui/
```
