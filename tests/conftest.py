"""
Test Configuration and Fixtures

Mocks MLX so tests can run without Apple Silicon hardware.
"""

import pytest
import os
import sys
import shutil
from unittest.mock import MagicMock, PropertyMock

# Mock MLX before any imports that might use it
mock_mx = MagicMock()
mock_mx_core = MagicMock()
mock_mx_nn = MagicMock()
mock_mx_optim = MagicMock()

sys.modules["mlx"] = mock_mx
sys.modules["mlx.core"] = mock_mx_core
sys.modules["mlx.nn"] = mock_mx_nn
sys.modules["mlx.nn.losses"] = MagicMock()
sys.modules["mlx.optimizers"] = mock_mx_optim
sys.modules["mlx_lm"] = MagicMock()
sys.modules["mlx_lm.lora"] = MagicMock()
sys.modules["mlx_lm.models"] = MagicMock()
sys.modules["mlx_lm.models.cache"] = MagicMock()
sys.modules["psutil"] = MagicMock()
sys.modules["chromadb"] = MagicMock()
sys.modules["chromadb.config"] = MagicMock()
sys.modules["chromadb.utils"] = MagicMock()

from src.config import ConfigManager


@pytest.fixture
def mock_config():
    """Returns a ConfigManager with test values."""
    test_db_path = "./data/test_chromadb"
    
    config = ConfigManager(
        MODEL_PATH="./models/test",
        MAX_PRESSURE=100.0,
        SLEEP_THRESHOLD=80.0,
        TOKEN_BASE_RATE=1.0,
        DB_PATH=test_db_path,
        MEMORY_THRESHOLD_MB=100,
        ENV="testing",
        ENTROPY_THRESHOLD=2.0,
        ALPHA_SMOOTHING=0.5,
        KALMAN_CONFIDENCE_DECAY=0.95,
        TRAUMA_THRESHOLD=5.0,
        KL_PENALTY_WEIGHT=0.1,
        KL_MAX_DIVERGENCE=1.0,
        DISCOVERY_MAX_CYCLES=3,
        GROGGINESS_TOKENS=50,
    )
    yield config
    
    if os.path.exists(test_db_path):
        shutil.rmtree(test_db_path, ignore_errors=True)


@pytest.fixture
def temp_db_path():
    path = "./data/test_chromadb_temp"
    yield path
    if os.path.exists(path):
        shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def mock_mx_array():
    """Create a mock mx.array for testing."""
    import mlx.core as mx
    arr = MagicMock()
    arr.item.return_value = 0.5
    arr.ndim = 1
    arr.shape = (32000,)
    arr.tolist.return_value = [0.0] * 10
    return arr
