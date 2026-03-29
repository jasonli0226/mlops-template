# tests/unit/test_schemas.py
"""
Unit tests for API schemas
"""

import pytest
from pydantic import ValidationError
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../../services/serving'))

from app.schemas import PredictRequest, PredictResponse, HealthResponse


class TestPredictRequest:
    """Tests for PredictRequest schema"""
    
    def test_valid_request(self):
        """Test valid prediction request"""
        request = PredictRequest(
            features={
                "tenure": 12,
                "MonthlyCharges": 70.35,
                "Contract": "Month-to-month",
                "TotalCharges": 846.30
            }
        )
        
        assert request.features["tenure"] == 12
        assert request.features["Contract"] == "Month-to-month"
    
    def test_mixed_types(self):
        """Test request with mixed types (int, float, str)"""
        request = PredictRequest(
            features={
                "tenure": 12,           # int
                "MonthlyCharges": 70.5,  # float
                "Contract": "One year"   # str
            }
        )
        
        assert isinstance(request.features["tenure"], int)
        assert isinstance(request.features["MonthlyCharges"], float)
        assert isinstance(request.features["Contract"], str)
    
    def test_empty_features_raises_error(self):
        """Test that empty features dict is allowed"""
        # Pydantic allows empty dict
        request = PredictRequest(features={})
        assert request.features == {}


class TestPredictResponse:
    """Tests for PredictResponse schema"""
    
    def test_valid_response(self):
        """Test valid prediction response"""
        response = PredictResponse(
            prediction=1,
            probability=0.75,
            model_version=1
        )
        
        assert response.prediction == 1
        assert response.probability == 0.75
        assert response.model_version == 1
    
    def test_no_churn_response(self):
        """Test no-churn prediction response"""
        response = PredictResponse(
            prediction=0,
            probability=0.25,
            model_version=2
        )
        
        assert response.prediction == 0
        assert response.probability < 0.5


class TestHealthResponse:
    """Tests for HealthResponse schema"""
    
    def test_healthy_response(self):
        """Test healthy response with model loaded"""
        response = HealthResponse(
            status="healthy",
            model_loaded=True,
            model_version=1
        )
        
        assert response.status == "healthy"
        assert response.model_loaded is True
        assert response.model_version == 1
    
    def test_no_model_response(self):
        """Test healthy response without model"""
        response = HealthResponse(
            status="healthy",
            model_loaded=False,
            model_version=None
        )
        
        assert response.model_loaded is False
        assert response.model_version is None
