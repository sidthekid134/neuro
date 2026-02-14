import pytest
import os
from src.memory.hippocampus import Hippocampus

def test_hippocampus_initialization(mock_config):
    hippocampus = Hippocampus(mock_config)
    assert hippocampus.config == mock_config
    assert os.path.exists(mock_config.DB_PATH)

