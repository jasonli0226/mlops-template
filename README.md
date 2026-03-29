# MLOps Template

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/downloads/)

A production-ready MLOps template that implements the full machine learning lifecycle: experiment tracking, model registry, serving, data validation, monitoring, and CI/CD. Built as a reference architecture for teams adopting MLOps practices.

## What's Inside

| Component | Tool | Purpose |
|-----------|------|---------|
| Experiment Tracking | MLflow | Log parameters, metrics, and artifacts |
| Model Registry | MLflow | Version models with staging/production lifecycle |
| Model Serving | FastAPI | REST API with Prometheus metrics |
| Data Validation | Great Expectations | 20+ quality checks before training |
| Monitoring | Prometheus + Grafana | Real-time metrics, alerts, and dashboards |
| Artifact Storage | MinIO | S3-compatible model and artifact storage |
| Metadata Store | PostgreSQL | MLflow backend for experiment metadata |
| CI/CD | GitHub Actions | Lint, test, build, deploy pipelines |

## Architecture

```mermaid
graph TD
    GHA[GitHub Actions<br/>CI/CD Pipelines]

    GHA --> Training[Training<br/>XGBoost / LightGBM]
    GHA --> Serving[Serving<br/>FastAPI]
    GHA --> Validation[Validation<br/>Great Expectations]

    Training --> MLflow[MLflow<br/>Registry]
    Serving --> MLflow
    Validation --> MLflow

    MLflow --> PostgreSQL[(PostgreSQL<br/>metadata)]
    MLflow --> MinIO[(MinIO<br/>artifacts)]

    Serving --> Prometheus[Prometheus<br/>metrics]
    Prometheus --> Grafana[Grafana<br/>dashboards]
```

## Quick Start

### Prerequisites

- Docker and Docker Compose
- Python 3.11+ (for local scripts)
- Make (optional, for convenience commands)

### 1. Clone and Configure

```bash
git clone https://github.com/YOUR_USERNAME/mlops-template.git
cd mlops-template
cp .env.example .env
make setup
```

### 2. Download the Dataset

This template uses the [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) dataset. Download it from Kaggle and place it at:

```
data/raw/telco_churn.csv
```

### 3. Train a Model

```bash
make train
```

This runs data validation, then trains an XGBoost model with MLflow tracking. View experiment results at http://localhost:5000.

### 4. Deploy to Production

```bash
# Promote model version 1 to production
make deploy VERSION=1

# Start the serving API
docker-compose up -d serving
```

### 5. Get Predictions

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": {
      "tenure": 12,
      "MonthlyCharges": 70.35,
      "Contract": "Month-to-month",
      "InternetService": "Fiber optic"
    }
  }'
```

## Services

| Service | URL | Credentials |
|---------|-----|-------------|
| MLflow | http://localhost:5000 | - |
| Prediction API | http://localhost:8000 | - |
| API Docs (Swagger) | http://localhost:8000/docs | - |
| Prometheus | http://localhost:9090 | - |
| Grafana | http://localhost:3000 | admin / admin |
| MinIO Console | http://localhost:9001 | minioadmin / minioadmin |

## Project Structure

```
mlops-template/
|-- services/
|   |-- training/          # XGBoost/LightGBM training with MLflow logging
|   |-- serving/           # FastAPI app with Prometheus metrics
|   |-- validation/        # Great Expectations data quality checks
|-- monitoring/
|   |-- prometheus.yml     # Scrape config and targets
|   |-- alerts.yml         # Alert rules (latency, errors, drift)
|   |-- grafana/           # Provisioned datasources and dashboards
|-- scripts/
|   |-- setup.sh           # First-time environment initialization
|   |-- train.sh           # Validate data + train model
|   |-- deploy.sh          # Promote model + reload serving
|   |-- promote_model.py   # Model stage transitions
|-- tests/
|   |-- unit/              # Schema, preprocessor, model loader tests
|   |-- integration/       # Integration test stubs
|-- data/
|   |-- raw/               # Source datasets
|   |-- processed/         # Transformed datasets
|-- docs/
|   |-- architecture.md    # Detailed architecture documentation
|-- .github/workflows/     # CI/CD pipeline definitions
|-- docker-compose.yml     # Service orchestration
|-- Makefile               # Developer convenience commands
```

## Commands

```bash
make setup          # Initialize environment (first time)
make up             # Start all services
make down           # Stop all services
make train          # Run data validation + model training
make deploy VERSION=1               # Deploy model v1 to production
make deploy VERSION=2 STAGE=Staging # Deploy to staging
make health         # Check service health
make logs           # Tail service logs
make ps             # List running services
make test-predict   # Send a test prediction request
make clean          # Remove all data and volumes (destructive)
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Health check with model status |
| `POST` | `/predict` | Get churn prediction for a customer |
| `POST` | `/reload` | Hot-reload the model without downtime |
| `GET` | `/metrics` | Prometheus metrics endpoint |
| `GET` | `/docs` | Interactive API documentation |

## Model Lifecycle

```
Train --> Register in MLflow --> Stage: None
                                  |
                          Promote to Staging
                                  |
                        Promote to Production --> Serving API loads model
                                  |
                              Archive
```

The training pipeline saves a `preprocessor.json` alongside the model to ensure identical feature engineering between training and inference. The serving API loads the preprocessor automatically when a model is loaded.

## Monitoring and Alerts

### Exported Metrics

- `model_predictions_total` - prediction count by model version and class
- `model_prediction_latency_seconds` - latency histogram (P50, P95, P99)
- `model_prediction_score` - prediction probability distribution
- `churn_predictions_total` - predictions by risk level (low/medium/high)
- `http_requests_total` - request count by method, endpoint, and status

### Alert Rules

| Alert | Condition | Severity |
|-------|-----------|----------|
| HighPredictionLatency | P95 latency > 500ms for 5m | Warning |
| NoPredictions | Zero predictions for 10m | Info |
| HighChurnRate | >30% high-risk predictions for 1h | Warning |
| ServiceDown | Service unreachable for 1m | Critical |
| HighErrorRate | >5% 5xx responses for 5m | Warning |

## CI/CD Pipelines

| Workflow | Trigger | Stages |
|----------|---------|--------|
| `ci.yml` | Push / PR to main | Lint (ruff, black, bandit) -> Test (pytest + coverage) -> Build (Docker) |
| `cd.yml` | Manual dispatch | Deploy to staging or production |
| `model-train.yml` | Manual dispatch | Train with configurable model type and hyperparameters |
| `model-promote.yml` | Manual dispatch | Promote a model version to a target stage |

## Local Development

```bash
# Training
pip install -r services/training/requirements.txt
python services/training/train.py --model-type xgboost --experiment telco-churn-experiments

# Serving
pip install -r services/serving/requirements.txt
uvicorn services.serving.app.main:app --reload

# Tests
pip install -r tests/requirements.txt
pytest tests/unit -v --cov
```

## Extending This Template

This template is designed to be forked and adapted. Common next steps:

- **Swap the dataset and model** - replace the Telco churn data with your own problem
- **Add data drift detection** - integrate Evidently AI or a custom drift monitor
- **Deploy to Kubernetes** - the Docker Compose services map cleanly to K8s resources:

  | Docker Compose | Kubernetes |
  |----------------|------------|
  | Service | Deployment + Service |
  | Volume | PersistentVolumeClaim |
  | Network | Service + Ingress |
  | Environment | ConfigMap + Secret |

- **Add A/B testing** - route traffic between model versions
- **Add feature store** - integrate Feast for feature management

## Tech Stack

- **ML**: XGBoost, LightGBM, scikit-learn, pandas, NumPy
- **Tracking**: MLflow
- **Serving**: FastAPI, Uvicorn, Pydantic
- **Validation**: Great Expectations
- **Monitoring**: Prometheus, Grafana
- **Storage**: PostgreSQL, MinIO
- **CI/CD**: GitHub Actions, ruff, black, bandit, mypy, pytest
- **Infrastructure**: Docker, Docker Compose

## Contributing

Contributions are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

## Acknowledgments

- [MLflow](https://mlflow.org/) - Experiment tracking and model registry
- [FastAPI](https://fastapi.tiangolo.com/) - High-performance API framework
- [Great Expectations](https://greatexpectations.io/) - Data validation
- [Prometheus](https://prometheus.io/) + [Grafana](https://grafana.com/) - Monitoring stack
- [Telco Customer Churn Dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) - Sample dataset
