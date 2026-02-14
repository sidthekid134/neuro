import pytest
import os
from src.config import ConfigManager

def test_config_initialization():
    config = ConfigManager(ENV="testing")
    assert config.ENV == "testing"
    assert config.MAX_PRESSURE > 0

def test_config_validation():
    with pytest.raises(ValueError):
        ConfigManager(MAX_PRESSURE=-10)

    with pytest.raises(ValueError):
        ConfigManager(MAX_PRESSURE=100, SLEEP_THRESHOLD=150)

def test_singleton():
    config1 = ConfigManager.get_config()
    config2 = ConfigManager.get_config()
    assert config1 is config2
