#!/usr/bin/env python3
"""
scripts/promote_model.py - Promote model in MLflow registry

Usage:
    python promote_model.py --model-name "telco-churn-classifier" --version 1 --stage Production
"""

import argparse
import sys

try:
    import mlflow
    from mlflow.tracking import MlflowClient
except ImportError:
    print("[ERROR] mlflow not installed. Run: pip install mlflow")
    sys.exit(1)


def promote_model(model_name: str, version: str, stage: str, tracking_uri: str = None):
    """Promote model to target stage"""
    
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    
    client = MlflowClient()
    
    try:
        # Get model version info
        model_version = client.get_model_version(model_name, version)
        print(f"[INFO] Found model: {model_name} v{version}")
        print(f"   Current stage: {model_version.current_stage}")
    except Exception as e:
        print(f"[ERROR] Model not found: {model_name} v{version}")
        print(f"   Error: {e}")
        sys.exit(1)
    
    # Transition model version
    client.transition_model_version_stage(
        name=model_name,
        version=version,
        stage=stage
    )
    
    print(f"[OK] Model {model_name} v{version} promoted to {stage}")
    
    # Archive previous production models (if promoting to production)
    if stage == "Production":
        print("[INFO] Archiving previous production models...")
        for v in client.search_model_versions(f"name='{model_name}'"):
            if v.current_stage == "Production" and v.version != version:
                client.transition_model_version_stage(
                    name=model_name,
                    version=v.version,
                    stage="Archived"
                )
                print(f"   Archived v{v.version}")
    
    return True


def main():
    parser = argparse.ArgumentParser(description='Promote MLflow model')
    parser.add_argument('--model-name', required=True, help='Model name in registry')
    parser.add_argument('--version', required=True, help='Model version')
    parser.add_argument('--stage', required=True, 
                       choices=['None', 'Staging', 'Production', 'Archived'],
                       help='Target stage')
    parser.add_argument('--tracking-uri', default='http://localhost:5000',
                       help='MLflow tracking URI')
    
    args = parser.parse_args()
    
    promote_model(args.model_name, args.version, args.stage, args.tracking_uri)


if __name__ == "__main__":
    main()
