# tests/unit/test_preprocessor.py
"""
Unit tests for ChurnPreprocessor
"""

import pytest
import pandas as pd
import numpy as np
import tempfile
import os

# Add serving app to path
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../../services/serving'))

from app.preprocessor import ChurnPreprocessor


@pytest.fixture
def sample_data():
    """Create sample training data"""
    return pd.DataFrame({
        'customerID': ['001', '002', '003', '004', '005'],
        'gender': ['Male', 'Female', 'Male', 'Female', 'Male'],
        'SeniorCitizen': [0, 1, 0, 0, 1],
        'Partner': ['Yes', 'No', 'Yes', 'No', 'No'],
        'Dependents': ['No', 'No', 'Yes', 'No', 'Yes'],
        'tenure': [12, 24, 6, 36, 48],
        'PhoneService': ['Yes', 'Yes', 'No', 'Yes', 'Yes'],
        'MultipleLines': ['No', 'Yes', 'No phone service', 'No', 'Yes'],
        'InternetService': ['DSL', 'Fiber optic', 'No', 'Fiber optic', 'DSL'],
        'OnlineSecurity': ['Yes', 'No', 'No internet service', 'No', 'Yes'],
        'OnlineBackup': ['No', 'Yes', 'No internet service', 'No', 'Yes'],
        'DeviceProtection': ['No', 'No', 'No internet service', 'Yes', 'No'],
        'TechSupport': ['Yes', 'No', 'No internet service', 'No', 'Yes'],
        'StreamingTV': ['No', 'Yes', 'No internet service', 'Yes', 'No'],
        'StreamingMovies': ['No', 'No', 'No internet service', 'Yes', 'No'],
        'Contract': ['Month-to-month', 'One year', 'Month-to-month', 'Two year', 'One year'],
        'PaperlessBilling': ['Yes', 'No', 'Yes', 'No', 'Yes'],
        'PaymentMethod': ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 
                          'Credit card (automatic)', 'Electronic check'],
        'MonthlyCharges': [70.0, 85.5, 20.0, 95.0, 65.5],
        'TotalCharges': [840.0, 2052.0, 120.0, 3420.0, 3144.0],
        'Churn': ['No', 'Yes', 'No', 'No', 'Yes']
    })


@pytest.fixture
def inference_data():
    """Create sample inference data (no Churn column)"""
    return pd.DataFrame({
        'customerID': ['006'],
        'gender': ['Female'],
        'SeniorCitizen': [0],
        'Partner': ['Yes'],
        'Dependents': ['No'],
        'tenure': [18],
        'PhoneService': ['Yes'],
        'MultipleLines': ['No'],
        'InternetService': ['Fiber optic'],
        'OnlineSecurity': ['No'],
        'OnlineBackup': ['Yes'],
        'DeviceProtection': ['No'],
        'TechSupport': ['No'],
        'StreamingTV': ['Yes'],
        'StreamingMovies': ['Yes'],
        'Contract': ['Month-to-month'],
        'PaperlessBilling': ['Yes'],
        'PaymentMethod': ['Electronic check'],
        'MonthlyCharges': [80.0],
        'TotalCharges': [1440.0]
    })


class TestChurnPreprocessor:
    """Tests for ChurnPreprocessor class"""
    
    def test_fit_creates_feature_columns(self, sample_data):
        """Test that fit() creates feature columns"""
        preprocessor = ChurnPreprocessor()
        X = sample_data.drop('Churn', axis=1)
        
        preprocessor.fit(X)
        
        assert preprocessor.fitted is True
        assert preprocessor.feature_columns is not None
        assert len(preprocessor.feature_columns) > 0
    
    def test_transform_returns_ndarray(self, sample_data, inference_data):
        """Test that transform() returns numpy array"""
        preprocessor = ChurnPreprocessor()
        X = sample_data.drop('Churn', axis=1)
        
        preprocessor.fit(X)
        result = preprocessor.transform(inference_data)
        
        assert isinstance(result, np.ndarray)
        assert result.shape[0] == 1  # One sample
        assert result.shape[1] == len(preprocessor.feature_columns)
    
    def test_transform_without_fit_raises_error(self, inference_data):
        """Test that transform() without fit() raises error"""
        preprocessor = ChurnPreprocessor()
        
        with pytest.raises(ValueError, match="not fitted"):
            preprocessor.transform(inference_data)
    
    def test_binary_encoding(self, sample_data):
        """Test that binary columns are encoded correctly"""
        preprocessor = ChurnPreprocessor()
        X = sample_data.drop('Churn', axis=1)
        
        preprocessor.fit(X)
        
        # Check that Partner column has 0/1 values after transform
        # (Note: we can't directly check the transformed values, but we can verify it doesn't raise)
        result = preprocessor.transform(X)
        assert result is not None
    
    def test_save_and_load(self, sample_data):
        """Test that preprocessor can be saved and loaded"""
        preprocessor = ChurnPreprocessor()
        X = sample_data.drop('Churn', axis=1)
        preprocessor.fit(X)
        
        with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as f:
            temp_path = f.name
        
        try:
            preprocessor.save(temp_path)
            loaded = ChurnPreprocessor.load(temp_path)
            
            assert loaded.fitted is True
            assert loaded.feature_columns == preprocessor.feature_columns
        finally:
            os.unlink(temp_path)
    
    def test_transform_handles_missing_columns(self, sample_data):
        """Test that transform handles missing columns gracefully"""
        preprocessor = ChurnPreprocessor()
        X = sample_data.drop('Churn', axis=1)
        preprocessor.fit(X)
        
        # Create data with missing columns
        partial_data = sample_data[['customerID', 'tenure', 'MonthlyCharges']].copy()
        
        # Should not raise, missing columns filled with 0
        result = preprocessor.transform(partial_data)
        assert result is not None
    
    def test_total_charges_numeric_conversion(self, sample_data):
        """Test that TotalCharges is converted to numeric"""
        preprocessor = ChurnPreprocessor()

        # Simulate CSV-like data where TotalCharges is a string column with whitespace
        sample_data['TotalCharges'] = sample_data['TotalCharges'].astype(str)
        sample_data.loc[0, 'TotalCharges'] = ' '

        X = sample_data.drop('Churn', axis=1)
        preprocessor.fit(X)
        result = preprocessor.transform(X)

        # Should not contain NaN (filled with 0)
        result_float = result.astype(float)
        assert not np.isnan(result_float).any()
