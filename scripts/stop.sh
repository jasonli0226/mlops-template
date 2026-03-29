#!/bin/bash
# scripts/stop.sh - Stop all services

echo "🛑 Stopping MLOps services..."
docker-compose down

echo "✅ Services stopped"
