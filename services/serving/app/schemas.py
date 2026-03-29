# services/serving/app/schemas.py
from pydantic import BaseModel
from typing import Dict, Optional


class PredictRequest(BaseModel):
    """Request schema for prediction endpoint"""

    features: Dict[str, float | int | str]
    # Example:
    # {
    #     "tenure": 12,
    #     "MonthlyCharges": 70.35,
    #     "Contract": "Month-to-month",
    #     "InternetService": "Fiber optic",
    #     "OnlineSecurity": "No",
    #     "TechSupport": "No",
    #     "TotalCharges": 846.30
    # }


class PredictResponse(BaseModel):
    """Response schema for prediction endpoint"""

    prediction: int  # 0 = no churn, 1 = churn
    probability: float  # churn probability (0.0 - 1.0)
    model_version: int


class HealthResponse(BaseModel):
    """Response schema for health endpoint"""

    status: str
    model_loaded: bool
    model_version: Optional[int] = None
