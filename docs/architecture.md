# MLOps Template - Architecture Design

> **Project Goal:** Personal learning MLOps with technical depth priority
> **Created:** 2026-03-28

---

## Requirements Summary

| Aspect | Decision |
|--------|----------|
| **Goal** | Personal learning MLOps |
| **ML Framework** | XGBoost/LightGBM |
| **Components** | Full stack (tracking, registry, serving, monitoring, validation, CI/CD) |
| **Deployment** | Docker Compose → Kubernetes migration path |
| **Dataset** | Telco Customer Churn (Kaggle) |

---

## Architecture: Microservices with Clear Boundaries

```
┌──────────────────────────────────────────────────────────┐
│                     Docker Compose                        │
├──────────────────────────────────────────────────────────┤
│                                                           │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐  │
│  │  MLflow     │    │  FastAPI    │    │  Grafana    │  │
│  │  (tracking) │    │  (serving)  │    │  (viz)      │  │
│  └──────┬──────┘    └──────┬──────┘    └──────┬──────┘  │
│         │                  │                   │         │
│  ┌──────┴──────────────────┴───────────────────┴──────┐ │
│  │              Shared Infrastructure                  │ │
│  │  PostgreSQL │ MinIO │ Prometheus │ Great Expectations│ │
│  └────────────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────────────┘
```

**Why this architecture:**
1. **Right complexity level** - Not too simple, not over-engineered
2. **Clear service boundaries** - Each component has one job
3. **K8s-ready** - Each service maps cleanly to K8s Deployment
4. **Industry standard** - This is how real MLOps systems look

---

## Project Structure

```
mlops-template/
├── docker-compose.yml          # Local orchestration
├── docker-compose.init.yml     # MinIO bucket init
├── k8s/                        # Kubernetes manifests (future)
│   ├── mlflow/
│   ├── serving/
│   └── monitoring/
│
├── services/
│   ├── training/               # Model training code
│   │   ├── train.py
│   │   ├── requirements.txt
│   │   └── Dockerfile
│   │
│   ├── serving/                # FastAPI model serving
│   │   ├── app/
│   │   │   ├── main.py
│   │   │   ├── schemas.py
│   │   │   ├── model_loader.py
│   │   │   └── config.py
│   │   ├── requirements.txt
│   │   └── Dockerfile
│   │
│   └── validation/             # Data validation (Great Expectations)
│       ├── expectations/
│       ├── validation.py
│       └── Dockerfile
│
├── monitoring/
│   ├── prometheus.yml          # Metrics scraping config
│   ├── alerts.yml              # Alert rules
│   └── grafana/                # Dashboard definitions
│       ├── provisioning/
│       └── dashboards/
│
├── mlflow/                     # MLflow configuration
│   └── Dockerfile
│
├── scripts/
│   ├── setup.sh                # Initialize services
│   ├── train.sh                # Trigger training
│   ├── deploy.sh               # Deploy model to serving
│   ├── stop.sh                 # Stop services
│   ├── clean.sh                # Clean all data
│   └── promote_model.py        # Model promotion helper
│
├── data/
│   ├── raw/                    # Telco churn CSV
│   └── processed/              # Cleaned data
│
├── tests/
│   ├── unit/
│   └── integration/
│
├── docs/
│   └── architecture.md         # This document
│
├── .github/
│   └── workflows/
│       ├── ci.yml              # CI pipeline
│       ├── cd.yml              # CD pipeline
│       ├── model-train.yml     # Manual training
│       └── model-promote.yml   # Manual promotion
│
├── Makefile
└── README.md
```

---

## Data Flow & Component Interaction

```
1. TRAINING PHASE
┌─────────┐    ┌──────────────┐    ┌─────────┐    ┌───────────┐
│  Raw    │───▶│  Data        │───▶│ Train   │───▶│  MLflow   │
│  Data   │    │  Validation  │    │ Model   │    │  Registry │
└─────────┘    └──────────────┘    └─────────┘    └───────────┘
     │                │                  │               │
     ▼                ▼                  ▼               ▼
  data/raw      Great Expectations   XGBoost      Log metrics,
               (schema, drift)       LightGBM     params, model


2. SERVING PHASE
┌───────────┐         ┌─────────────┐         ┌─────────────┐
│  FastAPI  │◀─────── │   MLflow    │◀─────── │   Promote   │
│  Serving  │  load   │   Registry  │  fetch  │   Model     │
└───────────┘  model  └─────────────┘         └─────────────┘
      │
      │  /predict endpoint
      ▼
┌─────────────┐
│  Prometheus │◀── metrics (latency, predictions)
└─────────────┘
      │
      ▼
┌─────────────┐
│   Grafana   │── dashboards
└─────────────┘


3. CI/CD PIPELINE (GitHub Actions)
┌────────────────────────────────────────────────────────────┐
│  Push to main ──▶ Lint ──▶ Test ──▶ Validate ──▶ Deploy    │
└────────────────────────────────────────────────────────────┘
```

### Key Workflows

| Workflow | Trigger | Steps |
|----------|---------|-------|
| **Manual Training** | `./scripts/train.sh` | Validate data → Train → Log to MLflow |
| **Model Promotion** | `./scripts/deploy.sh` | Mark model as "Production" in MLflow |
| **Serving Reload** | Model promotion | FastAPI reloads latest production model |
| **CI/CD** | Push to main | Lint → Unit tests → Integration test → Build images |

### Service Communication

| From | To | Protocol | Purpose |
|------|-----|----------|---------|
| Training | MLflow | HTTP | Log experiments, register model |
| Training | MinIO | S3 API | Store model artifacts |
| Serving | MLflow | HTTP | Fetch production model |
| Serving | Prometheus | HTTP | Expose `/metrics` endpoint |
| Prometheus | Grafana | Internal | Query metrics for dashboards |
| CI/CD | All | Docker | Build & deploy services |

---

## MLflow Configuration

### Experiment Structure

```
MLflow Experiments
│
├── /telco-churn-experiments     # Main experiment
│   ├── run_001 (baseline)
│   │   ├── params: {"n_estimators": 100, "max_depth": 6}
│   │   ├── metrics: {"accuracy": 0.78, "f1": 0.72, "auc": 0.82}
│   │   └── artifacts: model.pkl, feature_importance.png
│   │
│   ├── run_002 (tuned)
│   └── run_003 (with feature engineering)
│
└── /telco-churn-staging         # Staging experiment (optional)
```

### Model Registry Stages

| Stage | Purpose | Auto-transition? |
|-------|---------|------------------|
| **None** | Just registered | No |
| **Staging** | Ready for validation/testing | No |
| **Production** | Served to users | Manual promotion |
| **Archived** | Deprecated model | Manual archive |

---

## FastAPI Model Serving

### API Endpoints

| Method | Endpoint | Purpose |
|--------|----------|---------|
| GET | `/health` | Health check |
| POST | `/predict` | Make prediction |
| POST | `/reload` | Reload model from MLflow |
| GET | `/metrics` | Prometheus metrics |

### Request/Response Schema

```json
// POST /predict request
{
  "features": {
    "tenure": 12,
    "MonthlyCharges": 70.35,
    "Contract": "Month-to-month",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "TechSupport": "No",
    "TotalCharges": 846.30
  }
}

// Response
{
  "prediction": 1,
  "probability": 0.78,
  "model_version": 3
}
```

---

## Data Validation (Great Expectations)

### Validation Flow

```
Raw Data ──▶ Schema Validation ──▶ Data Quality ──▶ Drift Detection
                │                      │                  │
                ▼                      ▼                  ▼
         Column types            Missing values     Distribution shift
         Required columns         Outliers          Feature drift
         Value ranges             Duplicates
                                     
                └──────────┬──────────┬───────────────┘
                           ▼
                    Validation Report
                           │
                    ┌──────┴──────┐
                    │             │
                PASS ▼         FAIL ▼
            Continue        Stop Training
            Training        + Alert
```

### Validation Types

| Type | Purpose | Example |
|------|---------|---------|
| **Schema** | Correct columns & types | `expect_table_columns_to_match_set` |
| **Completeness** | No missing values | `expect_column_values_to_not_be_null` |
| **Uniqueness** | No duplicates | `expect_column_values_to_be_unique` |
| **Range** | Values within bounds | `expect_column_values_to_be_between` |
| **Set Membership** | Valid categories | `expect_column_values_to_be_in_set` |
| **Regex** | Format validation | `expect_column_values_to_match_regex` |

---

## Monitoring (Prometheus + Grafana)

### Metrics Exposed

| Metric | Type | Purpose |
|--------|------|---------|
| `model_predictions_total` | Counter | Total predictions by version/class |
| `model_prediction_latency_seconds` | Histogram | Prediction latency distribution |
| `model_prediction_score` | Histogram | Prediction probability distribution |
| `model_info` | Gauge | Current model version/stage |
| `http_requests_total` | Counter | HTTP requests by method/endpoint/status |
| `churn_predictions_total` | Counter | Churn predictions by risk level |

### Alert Rules

| Alert | Condition | Severity |
|-------|-----------|----------|
| HighPredictionLatency | P95 latency > 0.5s | Warning |
| NoPredictions | No predictions in 10m | Info |
| HighChurnRate | >30% high-risk predictions | Warning |
| ModelVersionChanged | Model version changed | Info |

### Dashboards

1. **Model Performance** - Latency, predictions, score distribution
2. **System Health** - Request rate, error rate, endpoint latency
3. **Business Metrics** - Churn predictions by risk level

---

## CI/CD Pipeline

### Workflows

| Workflow | Trigger | Purpose |
|----------|---------|---------|
| **ci.yml** | Push/PR | Lint, test, validate, build |
| **cd.yml** | Manual | Deploy to staging/production |
| **model-train.yml** | Manual | Train new model |
| **model-promote.yml** | Manual | Promote model to stage |

### CI Pipeline Stages

```
Push ──▶ Lint ──▶ Test ──▶ Validate ──▶ Build
           │         │          │           │
           ▼         ▼          ▼           ▼
        ruff     pytest    GX validation  Docker
        black    coverage                 buildx
        bandit                            push to GHCR
```

---

## Quick Reference

```
┌─────────────────────────────────────────────────────────────────┐
│                    MLOps Quick Reference                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  STARTUP                                                         │
│  ───────────────────────────────────────────────────────────    │
│  make setup     First-time setup                                 │
│  make up        Start all services                               │
│  make down      Stop all services                                │
│                                                                  │
│  TRAINING                                                        │
│  ───────────────────────────────────────────────────────────    │
│  make train     Run training pipeline                            │
│                                                                  │
│  DEPLOYMENT                                                      │
│  ───────────────────────────────────────────────────────────    │
│  make deploy VERSION=3 STAGE=Production                          │
│                                                                  │
│  URLS                                                            │
│  ───────────────────────────────────────────────────────────    │
│  MLflow:      http://localhost:5000                              │
│  API:         http://localhost:8000                              │
│  Prometheus:  http://localhost:9090                              │
│  Grafana:     http://localhost:3000 (admin/admin)                │
│  MinIO:       http://localhost:9001 (minioadmin/minioadmin)      │
│                                                                  │
│  API ENDPOINTS                                                   │
│  ───────────────────────────────────────────────────────────    │
│  GET  /health      Health check                                  │
│  POST /predict     Make prediction                               │
│  POST /reload      Reload model                                  │
│  GET  /metrics     Prometheus metrics                            │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## Future: Kubernetes Migration

The Docker Compose setup is designed for easy migration to Kubernetes:

| Docker Compose | Kubernetes |
|----------------|------------|
| Service | Deployment |
| Volume | PersistentVolumeClaim |
| Network | Service + Ingress |
| Environment | ConfigMap + Secret |
| docker-compose.yml | Helm Chart |

Migration path:
1. Create K8s manifests for each service
2. Set up Ingress for external access
3. Add HorizontalPodAutoscaler for scaling
4. Implement rolling updates

---

## Dataset

**Telco Customer Churn** from Kaggle
- URL: https://www.kaggle.com/blastchar/telco-customer-churn
- Size: ~7,000 rows
- Target: Churn (Yes/No)
- Features: 20 columns (demographics, account info, services)
