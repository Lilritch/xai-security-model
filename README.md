# Explainable AI Intrusion Detection System

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/tests-9%20passing-brightgreen)](#testing)

An end-to-end security analytics prototype that detects suspicious network flows and explains every decision with SHAP, LIME, and an analyst-readable summary. The project connects model training, consistent feature transformation, explainable inference, a REST API, and an interactive dashboard in one reproducible workflow.

> This repository is a portfolio and research prototype trained on synthetic data shaped like UNSW-NB15. It demonstrates the engineering workflow; it is not a production security control and its synthetic-data metrics must not be interpreted as real-world detection performance.

![Global SHAP summary](plots/shap_summary.png)

## Why this project matters

Security teams cannot responsibly act on a black-box alert that only says “attack.” Analysts need to know which traffic characteristics drove the result, how strongly they mattered, and whether the explanation fits the surrounding evidence. This system returns all three:

- an XGBoost binary classification and calibrated class probabilities;
- SHAP contributions showing how each feature moved the model output;
- LIME rules describing the decision boundary near the submitted flow;
- a concise incident note with recommended analyst action;
- visual access through Streamlit and programmatic access through FastAPI.

The central engineering question is not merely *can a model classify a flow?* It is *can a person inspect, challenge, and operationalize that classification?*

## System architecture

```mermaid
flowchart LR
    A[Network-flow records] --> B[Feature preparation]
    B --> C[XGBoost training]
    C --> D[Model bundle]
    D --> E[FastAPI inference service]
    E --> F[SHAP explanation]
    E --> G[LIME explanation]
    F --> H[Analyst summary]
    G --> H
    E --> I[Streamlit dashboard]
    H --> I
    E --> J[SIEM / SOAR integration]
```

The serialized model bundle contains the classifier, categorical encoders, feature names, an explanation background sample, and held-out evaluation data. Training and inference share the same transformation module to reduce feature skew.

## Technology choices

| Layer | Technology | Role |
|---|---|---|
| Model | XGBoost | Nonlinear binary classification on tabular flow data |
| Features | pandas, scikit-learn | Schema enforcement and categorical encoding |
| Global/local XAI | SHAP | Direction and magnitude of feature contributions |
| Local XAI | LIME | Human-readable rules around one prediction |
| Serving | FastAPI, Pydantic | Typed prediction API and interactive OpenAPI docs |
| Interface | Streamlit, Plotly | Analyst controls and explanation visualizations |
| Quality | pytest | Regression tests for transformations and summaries |

## Data and model scope

The included generator creates 50,000 reproducible records with the feature structure used in UNSW-NB15-style network-flow analysis:

- 40,000 normal flows;
- 10,000 attack flows spanning DoS, reconnaissance, backdoor, exploit, fuzzer, and generic patterns;
- protocol, service, TCP state, volume, rate, timing, loss, window, and connection-history fields;
- a binary training target: `Normal` or `Attack`.

The current classifier achieved 100% accuracy, precision, recall, and F1 on its 10,000-row synthetic holdout set. This result reflects deliberately separable generated distributions—not production performance. A serious deployment must evaluate temporally separated real traffic, class imbalance, drift, adversarial behavior, false-positive cost, and site-specific baselines.

## Quick start

### 1. Create the environment

```bash
git clone https://github.com/YOUR_USERNAME/xai-security-model.git
cd xai-security-model
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

### 2. Train the model

```bash
python -m src.train
```

If `data/sample_traffic.csv` does not exist, training generates it automatically. The resulting bundle is written to `models/xai_ids_model.joblib`. Dataset and model artifacts are intentionally excluded from Git because they are reproducible and comparatively large.

### 3. Generate the global explanation

```bash
python -m scripts.generate_global_explanation --samples 200
```

This writes `plots/shap_summary.png`.

### 4. Run the services

Start FastAPI in one terminal:

```bash
uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

Start Streamlit in another:

```bash
streamlit run dashboard/app.py
```

Open:

- Dashboard: <http://localhost:8501>
- API documentation: <http://127.0.0.1:8000/docs>
- Health response: <http://127.0.0.1:8000/>

## API usage

Normal example:

```bash
curl http://127.0.0.1:8000/predict/normal-example
```

Attack example:

```bash
curl http://127.0.0.1:8000/predict/attack-example
```

Custom flow:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "proto": "icmp",
    "service": "-",
    "state": "INT",
    "spkts": 5000,
    "dpkts": 0,
    "sbytes": 2000000,
    "dbytes": 0,
    "rate": 95000.0,
    "sload": 1000000000.0,
    "sloss": 200,
    "dur": 0.001
  }'
```

The response includes the predicted label, confidence, both class probabilities, ranked SHAP contributions, LIME conditions, and a plain-English analyst summary.

## Understanding the explanations

### SHAP

SHAP assigns each feature a contribution relative to a model baseline. In this binary model, positive values push the output toward `Attack`; negative values push it toward `Normal`. The global summary orders features by overall influence, while each API response ranks the features for one flow.

### LIME

LIME generates perturbed samples near the submitted flow and fits a simpler local surrogate. Its conditions—for example, `Source Packets > 45`—provide an intuitive view of the model behavior around that particular observation. SHAP and LIME answer related but different questions, so disagreement between them is itself useful evidence for review.

## Real-world deployment path

In a real environment, a flow collector such as Zeek, Suricata, NetFlow, or cloud VPC Flow Logs would replace the synthetic generator. An ingestion service would map those records into the API schema. Predictions and explanations could then be routed to a SIEM or SOAR platform.

A production workflow could look like this:

1. collect and aggregate network-flow telemetry;
2. validate the schema and enrich flows with asset or identity context;
3. score candidate events through the API;
4. suppress low-confidence or duplicate alerts;
5. attach SHAP/LIME evidence to a SIEM incident;
6. require analyst confirmation before automated containment;
7. capture analyst feedback for monitoring and retraining.

Useful integration targets include Splunk, Microsoft Sentinel, Elastic Security, IBM QRadar, Palo Alto Cortex XSOAR, AWS Security Hub, and Google Security Operations.

## Production gaps and roadmap

- Train and validate on authorized real-world or official benchmark data.
- Use time-based validation and report ROC-AUC, PR-AUC, per-attack recall, and false positives per hour.
- Replace simple label encoding with a versioned preprocessing pipeline.
- Add authentication, authorization, rate limiting, structured logging, and request tracing.
- Validate input ranges and reject impossible or hostile payloads.
- Store model lineage, data versions, thresholds, and explanation versions.
- Add drift, latency, data-quality, and explanation-stability monitoring.
- Containerize the API and dashboard and add CI/CD security checks.
- Benchmark explanation latency and move expensive jobs to workers when necessary.
- Add human feedback and incident outcome tracking.

## Testing

```bash
pytest tests/ -v
```

The current suite covers categorical encoding, encoder reuse, feature ordering, missing-value handling, binary target behavior, and analyst-summary output.

## Repository structure

```text
api/                         FastAPI application and request schema
dashboard/                   Streamlit analyst interface
data/generate_data.py        Reproducible synthetic-flow generator
scripts/                     Operational utilities
src/feature_engineering.py   Shared feature transformation
src/train.py                 Training and model persistence
src/predict.py               Inference orchestration
src/explainer.py             SHAP, LIME, and analyst summaries
tests/                       Unit tests
plots/shap_summary.png       Global model explanation
```

## Skills demonstrated

This project demonstrates applied machine learning, feature engineering, explainable AI, network-security concepts, REST API design, interactive analytics, model serialization, reproducible experimentation, testing, and the ability to translate model output into an analyst decision workflow.

The same skills transfer to fraud detection, anti-money-laundering alert triage, cloud threat detection, insider-risk analytics, insurance anomaly detection, telecom abuse detection, healthcare audit monitoring, industrial IoT security, and model-risk or responsible-AI roles.
