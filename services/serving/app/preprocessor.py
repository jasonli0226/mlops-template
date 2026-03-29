# services/serving/app/preprocessor.py
"""
Preprocessor for Telco Churn model.
Must match the preprocessing in training/train.py exactly.
"""

import pandas as pd
import numpy as np
import json
import logging
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)


class ChurnPreprocessor:
    """
    Preprocessor for Telco Churn prediction.

    Handles:
    - Binary column encoding (Yes/No -> 1/0)
    - Gender encoding
    - One-hot encoding for categorical columns
    - Numeric conversion for TotalCharges
    """

    BINARY_COLS = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]
    CATEGORICAL_COLS = [
        "Contract",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "PaymentMethod",
        "MultipleLines",
    ]

    def __init__(self):
        self.feature_columns: Optional[List[str]] = None
        self.fitted = False

    def fit(self, df: pd.DataFrame) -> "ChurnPreprocessor":
        """
        Fit preprocessor on training data to learn feature columns.
        Call this during training and save the result.
        """
        df_processed = self._transform(df, fit=True)
        self.feature_columns = df_processed.columns.tolist()
        self.fitted = True
        logger.info(f"Preprocessor fitted with {len(self.feature_columns)} features")
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """
        Transform data for model input.
        Call this during inference.
        """
        if not self.fitted:
            raise ValueError(
                "Preprocessor not fitted. Load from file or call fit() first."
            )

        df_processed = self._transform(df, fit=False)

        # Ensure same column order as training
        df_processed = df_processed.reindex(columns=self.feature_columns, fill_value=0)

        return df_processed.values

    def _transform(self, df: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """Internal transformation logic"""
        df = df.copy()

        # Drop customerID if present
        df = df.drop(columns=["customerID"], errors="ignore")

        # Drop Churn if present (target variable)
        df = df.drop(columns=["Churn"], errors="ignore")

        # Convert TotalCharges to numeric
        if "TotalCharges" in df.columns:
            df["TotalCharges"] = pd.to_numeric(
                df["TotalCharges"], errors="coerce"
            ).fillna(0)

        # Binary encoding
        for col in self.BINARY_COLS:
            if col in df.columns:
                df[col] = df[col].map({"Yes": 1, "No": 0})

        # Gender encoding
        if "gender" in df.columns:
            df["gender"] = df["gender"].map({"Male": 1, "Female": 0})

        # SeniorCitizen should be numeric
        if "SeniorCitizen" in df.columns:
            df["SeniorCitizen"] = pd.to_numeric(
                df["SeniorCitizen"], errors="coerce"
            ).fillna(0)

        # One-hot encoding for categorical columns (drop_first=True to match training)
        present_cat_cols = [c for c in self.CATEGORICAL_COLS if c in df.columns]
        if present_cat_cols:
            df = pd.get_dummies(df, columns=present_cat_cols, drop_first=True)

        # Fill any remaining NaN
        df = df.fillna(0)

        return df

    def save(self, path: str) -> None:
        """Save preprocessor configuration to JSON"""
        config = {
            "feature_columns": self.feature_columns,
            "binary_cols": self.BINARY_COLS,
            "categorical_cols": self.CATEGORICAL_COLS,
            "fitted": self.fitted,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(config, f, indent=2)
        logger.info(f"Preprocessor saved to {path}")

    @classmethod
    def load(cls, path: str) -> "ChurnPreprocessor":
        """Load preprocessor configuration from JSON"""
        with open(path, "r") as f:
            config = json.load(f)

        preprocessor = cls()
        preprocessor.feature_columns = config["feature_columns"]
        preprocessor.fitted = config["fitted"]
        logger.info(
            f"Preprocessor loaded from {path} with "
            f"{len(preprocessor.feature_columns)} features"
        )
        return preprocessor
