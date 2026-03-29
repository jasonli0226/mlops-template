#!/bin/bash
# scripts/setup.sh - Initialize MLOps environment

set -e

echo "🚀 Setting up MLOps environment..."

# Create directories
mkdir -p data/raw data/processed
mkdir -p monitoring/grafana/dashboards

# Check if docker is running
if ! docker info > /dev/null 2>&1; then
    echo "❌ Docker is not running. Please start Docker first."
    exit 1
fi

# Create network if not exists
docker network create mlops-network 2>/dev/null || true

# Start core services
echo "📦 Starting infrastructure services..."
docker-compose up -d postgres minio

# Wait for services to be healthy
echo "⏳ Waiting for services to be healthy..."
sleep 10

# Initialize MinIO bucket
echo "📦 Creating MinIO bucket..."
docker-compose -f docker-compose.yml -f docker-compose.init.yml up minio-init

# Start MLflow
echo "📊 Starting MLflow..."
docker-compose up -d mlflow

# Wait for MLflow
sleep 5

# Start monitoring
echo "📈 Starting monitoring stack..."
docker-compose up -d prometheus grafana

# Start serving (will need a model first)
# docker-compose up -d serving

# Check if dataset exists
if [ ! -f "data/raw/telco_churn.csv" ]; then
    echo ""
    echo "⚠️  Dataset not found!"
    echo ""
    echo "📥 Please download the Telco Churn dataset from Kaggle:"
    echo "   https://www.kaggle.com/datasets/blastchar/telco-customer-churn"
    echo ""
    echo "   Place the CSV file at: data/raw/telco_churn.csv"
    echo ""
fi

echo ""
echo "✅ Setup complete!"
echo ""
echo "Services:"
echo "  - MLflow:      http://localhost:5000"
echo "  - Prometheus:  http://localhost:9090"
echo "  - Grafana:     http://localhost:3000 (admin/admin)"
echo "  - MinIO:       http://localhost:9001 (minioadmin/minioadmin)"
echo ""
echo "Next steps:"
echo "  1. Download dataset to data/raw/telco_churn.csv"
echo "  2. Run: make train"
echo "  3. Run: make deploy VERSION=1"
echo "  4. Run: docker-compose up -d serving"
