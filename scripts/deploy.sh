#!/bin/bash
# scripts/deploy.sh - Deploy model to serving

set -e

MODEL_VERSION=${1:-"latest"}
STAGE=${2:-"Production"}

echo "🚀 Deploying model v${MODEL_VERSION} to ${STAGE}..."

# Check if Python is available
if ! command -v python3 &> /dev/null; then
    echo "❌ Python3 is required for model promotion"
    exit 1
fi

# Install mlflow if needed
pip install mlflow -q 2>/dev/null || true

# Promote model in MLflow
python3 scripts/promote_model.py \
    --model-name "telco-churn-classifier" \
    --version "${MODEL_VERSION}" \
    --stage "${STAGE}"

# Check if serving is running
if curl -s http://localhost:8000/health > /dev/null 2>&1; then
    echo "🔄 Reloading serving service..."
    curl -X POST http://localhost:8000/reload
    echo ""
else
    echo "⚠️ Serving service not running. Start it with: docker-compose up -d serving"
fi

echo ""
echo "✅ Model v${MODEL_VERSION} deployed to ${STAGE}!"
