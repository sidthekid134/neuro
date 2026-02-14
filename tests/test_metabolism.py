import pytest
from unittest.mock import MagicMock, patch
from src.homeostasis.metabolism import MetabolicSystem

def test_metabolism_initialization():
    config = MagicMock()
    metabolism = MetabolicSystem(config)
    assert metabolism.glucose == 1.0
    assert metabolism.metabolic_load == 0.0

@patch('psutil.sensors_battery')
@patch('psutil.cpu_percent')
def test_update_glucose(mock_cpu, mock_battery):
    config = MagicMock()
    metabolism = MetabolicSystem(config)
    
    # Mock hardware: 50% battery, 50% cpu usage
    mock_battery.return_value = MagicMock(percent=50)
    mock_cpu.return_value = 50.0
    
    # Initial glucose is 1.0
    # Target glucose = 0.5 * 1.0 * 0.5 = 0.25
    # Update blends 5%: 1.0 + (0.25 - 1.0) * 0.05 = 1.0 - 0.0375 = 0.9625
    
    new_glucose = metabolism.update_glucose()
    assert new_glucose < 1.0
    assert new_glucose > 0.9

def test_consumption():
    config = MagicMock()
    metabolism = MetabolicSystem(config)
    
    initial_glucose = metabolism.glucose
    metabolism.consume("system2", 100)
    
    assert metabolism.glucose < initial_glucose
    assert metabolism.metabolic_load > 0

def test_thresholds():
    config = MagicMock()
    metabolism = MetabolicSystem(config)
    
    metabolism.glucose = 0.2
    assert metabolism.is_starving
    assert not metabolism.is_abundant
    
    metabolism.glucose = 0.9
    assert not metabolism.is_starving
    assert metabolism.is_abundant
