#!/bin/bash
# scripts/clean.sh - Clean up all data (WARNING: destructive)

echo "⚠️  WARNING: This will delete all data including:"
echo "   - PostgreSQL database (experiments, metrics)"
echo "   - MinIO storage (model artifacts)"
echo "   - Prometheus metrics"
echo "   - Grafana dashboards"
echo "   - Processed data"
echo ""
read -p "Are you sure? (y/N) " confirm

if [ "$confirm" = "y" ] || [ "$confirm" = "Y" ]; then
    echo ""
    echo "🧹 Cleaning up..."
    
    # Stop and remove volumes
    docker-compose down -v
    
    # Remove processed data
    rm -rf data/processed/*
    
    # Remove Docker volumes
    docker volume rm mlops-template_postgres_data 2>/dev/null || true
    docker volume rm mlops-template_minio_data 2>/dev/null || true
    docker volume rm mlops-template_prometheus_data 2>/dev/null || true
    docker volume rm mlops-template_grafana_data 2>/dev/null || true
    
    echo ""
    echo "✅ Clean complete"
    echo ""
    echo "Run 'make setup' to start fresh"
else
    echo "Cancelled"
fi
