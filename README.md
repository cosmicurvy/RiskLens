# RiskLens: Real-Time UPI Fraud Detection & Risk Analytics Platform

## Overview

RiskLens scores UPI transactions as they arrive and returns one of three decisions: **ALLOW**, **REVIEW** or **BLOCK**. It covers the path from data generation and model training to streaming, an API, a live dashboard and drift monitoring.

## Here is the demo of RiskLens Dashboard
https://github.com/user-attachments/assets/61f957b6-0df8-426b-8c27-eff72f3db00a

## Key features

- Real-time transaction streaming with Kafka
- XGBoost fraud model, plus a second XGBoost model that suggests the fraud scenario
- Simple, explainable decision rules
- FastAPI endpoint for submitting transactions
- Live Streamlit dashboard with a transaction inspector
- Data quality and drift reports with Evidently
- Docker Compose setup

## How it works

```
Producer / API → Kafka → Consumer → Features → Models → Risk engine
                                        │                   │
                                        └──── SQLite ←──────┤
                                                 │          └→ Kafka: tx-approved, tx-review, tx-blocked
                                                 └→ Dashboard and drift monitoring
```

1. A transaction is published to the `transactions` topic.
2. The consumer builds features using the user's earlier transactions.
3. The fraud model produces a score from 0 to 1.
4. If the score reaches the review threshold, the scenario model suggests one of: velocity abuse, suspicious device, account takeover or unusual amount.
5. The risk engine decides:

| Decision | Rule |
|---|---|
| BLOCK | Fraud score ≥ 0.554 |
| REVIEW | Fraud score ≥ 0.101, or an amount ≥ ₹25,000 with a new device or location mismatch |
| ALLOW | Everything else |

The fraud score is not a calibrated probability.

## Data

The generator simulates user habits and fraud behaviour with a fixed random seed. It was written with AI assistance.

| File | Rows | Period | Fraud rate |
|---|---|---|---|
| Training | 100,000 | January to June 2025 | 3.5% |
| Test | 10,000 | 1 July to 15 August 2025 | 3.5% |

The test file uses different users, merchants and devices. Some fraud is deliberately made to look like normal activity.

## Key findings

- **XGBoost reached a PR-AUC of 0.57** (ROC-AUC 0.91) on a separate test file with new users and a later period. A random model would score about 0.035 PR-AUC.
- **The thresholds caught 71% of fraud** (review or block, score ≥ 0.101) while flagging 6.6% of transactions.
- **74% of blocked transactions were fraud** (score ≥ 0.554), with 38% of all fraud blocked automatically.
- **Consistent features matter.** A mismatch between the training and inference feature code dropped test PR-AUC to 0.35. Matching them restored it to 0.57.
- **Isolation Forest was not used.** It scored 0.32 PR-AUC on the June holdout, against 0.58 for the XGBoost model at that stage.
- **ID columns were dropped.** In an earlier experiment, target-encoded merchant and device IDs raised June PR-AUC from 0.58 to 0.63, but the gain was not expected to hold for unseen IDs.
- **SHAP:** amount was the strongest feature, followed by time since the last transaction, merchant category, new device and amount compared with the user's average.

## Technology stack

| Area | Tools |
|---|---|
| Language | Python |
| Data and modelling | pandas, NumPy, scikit-learn, XGBoost, SHAP |
| Streaming | Apache Kafka (kafka-python) |
| API | FastAPI |
| Storage | SQLite |
| Dashboard | Streamlit, Plotly |
| Monitoring | Evidently |
| Deployment | Docker, Docker Compose |

## Getting Started

### Prerequisites

* Python 3.11 or a compatible version for your dependencies
* Apache Kafka
* Docker and Docker Compose (for containerized execution)
* Git

## Installation

**Requirements:** Python 3.11 and Docker.

```bash
git clone https://github.com/cosmicurvy/RiskLens.git
cd RiskLens
```

### Option 1: Docker

```bash
docker compose --profile app up --build
```

- Dashboard: http://localhost:8501
- API docs: http://localhost:8000/docs

Once the consumer is running, send test transactions from your computer:

```bash
pip install -r requirements.txt
python -m streaming.producer
```

Create a drift report:

```bash
docker compose run --rm monitoring
```

### Option 2: Run locally

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
docker compose up -d           # Kafka only
```

Then run each in a separate terminal, from the project folder:

```bash
python -m streaming.consumer
streamlit run dashboard/streamlit_app.py
uvicorn api:app --port 8000
python -m streaming.producer
```

## Limitations

- The generator creates some shortcuts: fraud is over-represented in P2P payments, and fraudster devices are used only for fraud.
- The models have not been validated on real data.
- The API trusts the device and location flags sent by the caller.
- SQLite and a single Kafka broker are suitable for a demo, not production.

> **Note:** all data is synthetic. The results show how the system behaves on simulated fraud, not on real UPI transactions.
