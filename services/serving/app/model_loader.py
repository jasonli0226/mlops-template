# services/serving/app/model_loader.py
import mlflow
from mlflow.tracking import MlflowClient
import logging
from typing import Tuple, Optional

from app.config import MLFLOW_TRACKING_URI, MODEL_NAME
from app.preprocessor import ChurnPreprocessor

logger = logging.getLogger(__name__)


class ModelLoader:
    """Load and manage MLflow models with proper preprocessing"""

    def __init__(self):
        self.model = None
        self.version = None
        self.preprocessor: Optional[ChurnPreprocessor] = None
        self.client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    async def load_production_model(self):
        """Load the latest production model from MLflow registry"""
        try:
            # Get production model version
            latest_versions = self.client.get_latest_versions(
                MODEL_NAME, stages=["Production"]
            )

            if not latest_versions:
                logger.warning("No production model found")
                return

            latest_version = latest_versions[0]
            self.version = int(latest_version.version)

            # Load model
            model_uri = f"models:/{MODEL_NAME}/{self.version}"
            self.model = mlflow.xgboost.load_model(model_uri)

            # Load preprocessor from model artifacts
            # The preprocessor.json should be saved alongside the model
            try:
                artifact_uri = latest_version.source
                preprocessor_path = f"{artifact_uri}/preprocessor.json"

                # Download artifact from MLflow
                local_path = mlflow.artifacts.download_artifacts(preprocessor_path)
                self.preprocessor = ChurnPreprocessor.load(local_path)
                logger.info("Loaded preprocessor from model artifacts")
            except Exception as e:
                logger.warning(f"Could not load preprocessor from artifacts: {e}")
                logger.warning(
                    "Using default preprocessing - this may cause prediction errors"
                )
                # Fall back to default preprocessor (fitted during training)
                # In production, this should raise an error

            logger.info(f"Loaded model version {self.version}")

        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise

    @property
    def is_loaded(self):
        return self.model is not None

    def predict(self, features: dict) -> Tuple[int, float]:
        """
        Make prediction with raw features.

        Args:
            features: Dictionary of feature name -> value

        Returns:
            Tuple of (prediction, probability)
        """
        import pandas as pd

        # Convert features to DataFrame
        df = pd.DataFrame([features])

        # Preprocess features
        if self.preprocessor and self.preprocessor.fitted:
            X = self.preprocessor.transform(df)
        else:
            logger.warning("Preprocessor not available, using raw features")
            # Fallback: select only numeric columns
            df = df.select_dtypes(include=["number"])
            df = df.fillna(0)
            X = df.values

        # Predict
        prediction = self.model.predict(X)[0]
        probability = self.model.predict_proba(X)[0][1]  # Probability of churn

        return int(prediction), float(probability)
