# tests/conftest.py
"""
Pytest configuration and fixtures
"""

import sys
import os

# Add services to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../services/serving'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../services/training'))


def pytest_configure(config):
    """Configure pytest"""
    config.addinivalue_line(
        "markers", "asyncio: mark test as async"
    )
