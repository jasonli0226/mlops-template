# tests/unit/test_model_loader.py
"""
Unit tests for ModelLoader
"""

import pytest
from unittest.mock import Mock, patch, AsyncMock
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../../services/serving'))

from app.model_loader import ModelLoader


class TestModelLoader:
    """Tests for ModelLoader class"""
    
    def test_init(self):
        """Test ModelLoader initialization"""
        loader = ModelLoader()
        
        assert loader.model is None
        assert loader.version is None
        assert loader.preprocessor is None
    
    def test_is_loaded_false_initially(self):
        """Test that is_loaded is False initially"""
        loader = ModelLoader()
        
        assert loader.is_loaded is False
    
    def test_is_loaded_true_after_model_set(self):
        """Test that is_loaded is True when model is set"""
        loader = ModelLoader()
        loader.model = Mock()  # Simulate loaded model
        
        assert loader.is_loaded is True
    
    @pytest.mark.asyncio
    async def test_load_production_model_no_model_found(self):
        """Test handling when no production model exists"""
        loader = ModelLoader()
        
        # Mock the MLflow client
        with patch.object(loader, 'client') as mock_client:
            mock_client.get_latest_versions.return_value = []
            
            # Should not raise, just return
            await loader.load_production_model()
            
            assert loader.model is None
            assert loader.version is None
    
    def test_predict_without_loaded_model_raises(self):
        """Test that predict raises when model not loaded"""
        loader = ModelLoader()
        
        with pytest.raises(Exception):
            loader.predict({"tenure": 12})
    
    def test_predict_with_model(self):
        """Test prediction with mocked model"""
        loader = ModelLoader()
        
        # Mock model
        mock_model = Mock()
        mock_model.predict.return_value = [1]
        mock_model.predict_proba.return_value = [[0.3, 0.7]]
        loader.model = mock_model
        
        # Mock preprocessor
        mock_preprocessor = Mock()
        mock_preprocessor.fitted = True
        mock_preprocessor.transform.return_value = [[1, 2, 3]]
        loader.preprocessor = mock_preprocessor
        
        prediction, probability = loader.predict({"tenure": 12})
        
        assert prediction == 1
        assert probability == 0.7
        mock_preprocessor.transform.assert_called_once()
