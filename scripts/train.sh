#!/bin/bash
# scripts/train.sh - Trigger model training

set -e

echo "🎯 Starting model training pipeline..."

# Check if dataset exists
if [ ! -f "data/raw/telco_churn.csv" ]; then
    echo "❌ Dataset not found at data/raw/telco_churn.csv"
    echo "   Please download from: https://www.kaggle.com/datasets/blastchar/telco-customer-churn"
    exit 1
fi

# Check if MLflow is running
if ! curl -s http://localhost:5000/health > /dev/null 2>&1; then
    echo "❌ MLflow is not running. Run 'make up' first."
    exit 1
fi

# Run validation (optional)
echo "🔍 Running data validation..."
docker-compose --profile validation up validation || echo "⚠️ Validation skipped (not critical)"

# Run training
echo "🏋️ Training model..."
docker-compose --profile training up training

echo ""
echo "✅ Training complete!"
echo ""
echo "View results at: http://localhost:5000"
