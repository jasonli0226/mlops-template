# Makefile for MLOps Template

.PHONY: help setup up down train deploy clean logs ps

help:
	@echo "MLOps Template Commands:"
	@echo ""
	@echo "  make setup       Initialize environment (first time)"
	@echo "  make up          Start all services"
	@echo "  make down        Stop all services"
	@echo "  make train       Run model training pipeline"
	@echo "  make deploy      Deploy model to serving (VERSION=X STAGE=Production)"
	@echo "  make clean       Remove all data (destructive)"
	@echo "  make logs        Show service logs"
	@echo "  make ps          Show running services"
	@echo ""
	@echo "Examples:"
	@echo "  make setup                    # First-time setup"
	@echo "  make train                    # Train a model"
	@echo "  make deploy VERSION=1         # Deploy model v1"
	@echo "  make deploy VERSION=2 STAGE=Staging"
	@echo ""

setup:
	@chmod +x scripts/*.sh
	@./scripts/setup.sh

up:
	docker-compose up -d

down:
	@./scripts/stop.sh

train:
	@chmod +x scripts/*.sh
	@./scripts/train.sh

deploy:
	@chmod +x scripts/*.sh
	@./scripts/deploy.sh $(VERSION) $(STAGE)

clean:
	@chmod +x scripts/*.sh
	@./scripts/clean.sh

logs:
	docker-compose logs -f

ps:
	docker-compose ps

# Development targets
build:
	docker-compose build

pull:
	docker-compose pull

restart:
	docker-compose restart

# Quick health check
health:
	@echo "Checking services..."
	@curl -s http://localhost:5000/health && echo " ✅ MLflow" || echo " ❌ MLflow"
	@curl -s http://localhost:8000/health && echo " ✅ Serving" || echo " ❌ Serving"
	@curl -s http://localhost:9090/-/healthy && echo " ✅ Prometheus" || echo " ❌ Prometheus"

# Test prediction
test-predict:
	@echo "Testing prediction endpoint..."
	@curl -X POST http://localhost:8000/predict \
		-H "Content-Type: application/json" \
		-d '{"features": {"tenure": 12, "MonthlyCharges": 70.0, "Contract": "Month-to-month"}}' \
		| python3 -m json.tool
