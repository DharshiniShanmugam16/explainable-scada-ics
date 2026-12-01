# Explainable SCADA Intrusion Detection System

An explainable intrusion detection project for industrial control systems. The system uses an LSTM autoencoder to detect anomalous SCADA behavior and SHAP to explain which sensor features contribute most to an anomaly.

## Project Overview

- Data loading and preprocessing for SCADA/ICS sensor data
- LSTM autoencoder for anomaly detection
- Reconstruction-error threshold classification
- SHAP-based feature and window explanations
- Web dashboard for model, evaluation, and explainability results

## Research Reference

https://arxiv.org/pdf/2205.01930

## Main Components

- `src/model/` — autoencoder training, thresholding, and evaluation
- `src/explainability/` — SHAP explanations and explanation formatting
- `src/dashboard/` — dashboard application components
- `ui/` — browser dashboard interface
- `reports/` — generated training, evaluation, and SHAP reports
- `tests/` — preprocessing, model, and explainer tests

## Individual Contributions

### Dharshini Shanmugam (@DharshiniShanmugam16)

- Created the initial project repository and base project structure.

### Narain Surya (@narainsurya)

- Added the research-paper reference to the project documentation.
- Implemented the SHAP explainability module.
- Added SHAP feature-impact and anomalous-window report generation.
- Integrated explainable-AI sections into the web dashboard.
- Added SHAP dashboard styling and report loading support.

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
