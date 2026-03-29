# services/training/train.py
"""
Model training script for Telco Customer Churn prediction.
Trains XGBoost/LightGBM model and logs to MLflow.
"""

import os
import json
import argparse
import logging
from datetime import datetime

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    precision_score,
    recall_score,
    confusion_matrix,
)
import xgboost as xgb
import lightgbm as lgb
import mlflow
import mlflow.xgboost
import mlflow.lightgbm

# Import preprocessor from serving (shared code)
import sys

sys.path.insert(0, "/app/services/serving")
from app.preprocessor import ChurnPreprocessor

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Configuration
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
DATA_PATH = os.getenv("DATA_PATH", "/app/data/raw/telco_churn.csv")
MODEL_NAME = "telco-churn-classifier"


def load_data(path: str) -> pd.DataFrame:
    """Load and perform initial data cleaning"""
    logger.info(f"Loading data from {path}")

    df = pd.read_csv(path)
    logger.info(f"Loaded {len(df)} rows, {len(df.columns)} columns")

    # Clean TotalCharges (convert to numeric, handle spaces)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"])

    # Drop customerID
    df = df.drop("customerID", axis=1)

    return df


def preprocess_data(df: pd.DataFrame):
    """Preprocess data for training using ChurnPreprocessor"""
    logger.info("Preprocessing data...")

    # Encode target first (before preprocessor)
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    # Initialize and fit preprocessor
    preprocessor = ChurnPreprocessor()
    preprocessor.fit(df.drop("Churn", axis=1))

    # Transform features
    X = preprocessor.transform(df.drop("Churn", axis=1))
    y = df["Churn"].values

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    logger.info(f"Training set: {len(X_train)}, Test set: {len(X_test)}")
    logger.info(
        f"Churn rate - Train: {y_train.mean():.2%}, " f"Test: {y_test.mean():.2%}"
    )

    return X_train, X_test, y_train, y_test, preprocessor


def train_xgboost(X_train, y_train, X_test, y_test, params: dict = None):
    """Train XGBoost model"""
    default_params = {
        "n_estimators": 200,
        "max_depth": 6,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "use_label_encoder": False,
        "eval_metric": "logloss",
    }

    if params:
        default_params.update(params)

    logger.info(f"Training XGBoost with params: {default_params}")

    model = xgb.XGBClassifier(**default_params)
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    return model


def train_lightgbm(X_train, y_train, X_test, y_test, params: dict = None):
    """Train LightGBM model"""
    default_params = {
        "n_estimators": 200,
        "max_depth": 6,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "verbose": -1,
    }

    if params:
        default_params.update(params)

    logger.info(f"Training LightGBM with params: {default_params}")

    model = lgb.LGBMClassifier(**default_params)
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)])

    return model


def evaluate_model(model, X_test, y_test):
    """Evaluate model and return metrics"""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "auc": roc_auc_score(y_test, y_proba),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
    }

    logger.info(f"Metrics: {metrics}")

    return metrics, y_pred, y_proba


def plot_feature_importance(model, feature_names, output_path: str):
    """Plot feature importance"""
    plt.figure(figsize=(10, 8))

    if hasattr(model, "feature_importances_"):
        importance = model.feature_importances_
    else:
        importance = model.get_booster().get_score(importance_type="weight")
        # Convert to array
        importance = [importance.get(f"f{i}", 0) for i in range(len(feature_names))]

    # Sort by importance
    indices = np.argsort(importance)[::-1][:20]  # Top 20

    plt.barh(range(len(indices)), [importance[i] for i in indices])
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.xlabel("Feature Importance")
    plt.title("Top 20 Feature Importances")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

    logger.info(f"Feature importance plot saved to {output_path}")


def plot_confusion_matrix(y_test, y_pred, output_path: str):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

    logger.info(f"Confusion matrix saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Train churn prediction model")
    parser.add_argument(
        "--model-type", choices=["xgboost", "lightgbm"], default="xgboost"
    )
    parser.add_argument("--experiment", default="telco-churn-experiments")
    parser.add_argument("--data-path", default=DATA_PATH)
    parser.add_argument("--params", type=str, default="{}", help="JSON hyperparameters")
    args = parser.parse_args()

    # Parse hyperparameters
    params = json.loads(args.params)

    # Set MLflow tracking URI
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    # Set experiment
    mlflow.set_experiment(args.experiment)

    # Load and preprocess data
    df = load_data(args.data_path)
    X_train, X_test, y_train, y_test, preprocessor = preprocess_data(df)
    feature_names = preprocessor.feature_columns

    # Start MLflow run
    with mlflow.start_run(
        run_name=f"{args.model_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    ):
        # Log dataset info
        mlflow.log_param("data_path", args.data_path)
        mlflow.log_param("train_size", len(X_train))
        mlflow.log_param("test_size", len(X_test))
        mlflow.log_param("n_features", len(feature_names))

        # Train model
        if args.model_type == "xgboost":
            model = train_xgboost(X_train, y_train, X_test, y_test, params)
        else:
            model = train_lightgbm(X_train, y_train, X_test, y_test, params)

        # Log model parameters
        mlflow.log_params(model.get_params())

        # Evaluate
        metrics, y_pred, y_proba = evaluate_model(model, X_test, y_test)

        # Log metrics
        mlflow.log_metrics(metrics)

        # Save preprocessor to temp file and log as artifact
        preprocessor_path = "/tmp/preprocessor.json"
        preprocessor.save(preprocessor_path)
        mlflow.log_artifact(preprocessor_path, artifact_path="model")

        # Create plots
        plot_feature_importance(model, feature_names, "/tmp/feature_importance.png")
        plot_confusion_matrix(y_test, y_pred, "/tmp/confusion_matrix.png")

        # Log artifacts
        mlflow.log_artifact("/tmp/feature_importance.png")
        mlflow.log_artifact("/tmp/confusion_matrix.png")

        # Log model to registry
        if args.model_type == "xgboost":
            mlflow.xgboost.log_model(model, "model", registered_model_name=MODEL_NAME)
        else:
            mlflow.lightgbm.log_model(model, "model", registered_model_name=MODEL_NAME)

        logger.info(f"Model logged to MLflow: {MODEL_NAME}")
        logger.info(f"Run ID: {mlflow.active_run().info.run_id}")

        # Print summary
        print("\n" + "=" * 50)
        print("TRAINING COMPLETE")
        print("=" * 50)
        print(f"Model Type: {args.model_type}")
        print(f"Accuracy:  {metrics['accuracy']:.4f}")
        print(f"F1 Score:  {metrics['f1']:.4f}")
        print(f"AUC:       {metrics['auc']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"Features:  {len(feature_names)}")
        print("=" * 50)


if __name__ == "__main__":
    main()
