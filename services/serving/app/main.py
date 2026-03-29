# services/serving/app/main.py
from contextlib import asynccontextmanager

from fastapi import FastAPI, Response, HTTPException
from prometheus_client import Counter, Histogram, Gauge, generate_latest
import logging

from app.schemas import PredictRequest, PredictResponse, HealthResponse
from app.model_loader import ModelLoader

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize model loader
model_loader = ModelLoader()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifecycle - load model on startup"""
    logger.info("Starting up...")
    try:
        await model_loader.load_production_model()
        if model_loader.is_loaded:
            MODEL_INFO.labels(
                model_name="telco-churn-classifier",
                model_version=str(model_loader.version),
                stage="Production",
            ).set(1)
    except Exception as e:
        logger.warning(f"Could not load model on startup: {e}")
    yield


# Initialize FastAPI
app = FastAPI(
    title="Telco Churn Predictor",
    description="ML model serving API for customer churn prediction",
    version="1.0.0",
    lifespan=lifespan,
)

# ============================================
# Prometheus Metrics
# ============================================

PREDICTION_COUNT = Counter(
    "model_predictions_total",
    "Total number of predictions",
    ["model_version", "prediction_class"],
)

PREDICTION_LATENCY = Histogram(
    "model_prediction_latency_seconds",
    "Prediction latency in seconds",
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0],
)

PREDICTION_SCORE = Histogram(
    "model_prediction_score",
    "Distribution of prediction probabilities",
    buckets=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)

MODEL_INFO = Gauge(
    "model_info",
    "Current model information",
    ["model_name", "model_version", "stage"],
)

REQUEST_COUNT = Counter(
    "http_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "status"],
)

CHURN_PREDICTIONS = Counter(
    "churn_predictions_total",
    "Total churn predictions by risk level",
    ["risk_level"],
)


# ============================================
# Endpoints
# ============================================


@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint"""
    REQUEST_COUNT.labels(method="GET", endpoint="/health", status="success").inc()
    return HealthResponse(
        status="healthy",
        model_loaded=model_loader.is_loaded,
        model_version=model_loader.version,
    )


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    """Make churn prediction"""
    REQUEST_COUNT.labels(method="POST", endpoint="/predict", status="processing").inc()

    if not model_loader.is_loaded:
        REQUEST_COUNT.labels(method="POST", endpoint="/predict", status="error").inc()
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        # Predict with latency tracking
        with PREDICTION_LATENCY.time():
            prediction, probability = model_loader.predict(request.features)

        # Track prediction metrics
        PREDICTION_COUNT.labels(
            model_version=str(model_loader.version),
            prediction_class=str(prediction),
        ).inc()

        PREDICTION_SCORE.observe(probability)

        # Track business metric
        risk_level = (
            "low" if probability < 0.3 else "medium" if probability < 0.7 else "high"
        )
        CHURN_PREDICTIONS.labels(risk_level=risk_level).inc()

        REQUEST_COUNT.labels(method="POST", endpoint="/predict", status="success").inc()

        return PredictResponse(
            prediction=prediction,
            probability=probability,
            model_version=model_loader.version,
        )

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        REQUEST_COUNT.labels(method="POST", endpoint="/predict", status="error").inc()
        raise HTTPException(status_code=500, detail=f"Prediction error: {e}")


@app.post("/reload")
async def reload_model():
    """Reload model from MLflow registry"""
    try:
        await model_loader.load_production_model()

        if model_loader.is_loaded:
            MODEL_INFO.labels(
                model_name="telco-churn-classifier",
                model_version=str(model_loader.version),
                stage="Production",
            ).set(1)

        return {"status": "reloaded", "model_version": model_loader.version}
    except Exception as e:
        logger.error(f"Reload error: {e}")
        return {"status": "error", "message": str(e)}


@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint"""
    return Response(content=generate_latest(), media_type="text/plain")


@app.get("/")
async def root():
    """Root endpoint"""
    return {"service": "Telco Churn Predictor", "version": "1.0.0", "docs": "/docs"}
