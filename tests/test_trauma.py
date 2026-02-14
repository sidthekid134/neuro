"""
Tests for Trauma: Orthogonal Subspace Learning (Section 4.3)

Tests:
- Manifold fracture detection
- Trauma event recording
- Orthogonal projection
- Therapy integration during sleep
"""

import pytest
from unittest.mock import MagicMock

import mlx.core as mx

from src.homeostasis.trauma import TraumaHandler, TraumaEvent


@pytest.fixture
def handler():
    """Create a TraumaHandler with mocked model."""
    model = MagicMock()
    return TraumaHandler(
        model=model,
        lora_rank=8,
        therapy_interpolation_rate=0.1,
    )


class TestFractureDetection:
    """Test manifold fracture detection."""
    
    def test_normal_gradient_no_fracture(self, handler):
        assert handler.detect_fracture(
            gradient_norm=1.0, running_avg=1.0, threshold_multiplier=5.0
        ) is False
    
    def test_spike_triggers_fracture(self, handler):
        assert handler.detect_fracture(
            gradient_norm=10.0, running_avg=1.0, threshold_multiplier=5.0
        ) is True
    
    def test_zero_average_no_fracture(self, handler):
        assert handler.detect_fracture(
            gradient_norm=10.0, running_avg=0.0, threshold_multiplier=5.0
        ) is False
    
    def test_exactly_at_threshold(self, handler):
        # Exactly at threshold should not trigger (> not >=)
        assert handler.detect_fracture(
            gradient_norm=5.0, running_avg=1.0, threshold_multiplier=5.0
        ) is False
    
    def test_above_threshold(self, handler):
        assert handler.detect_fracture(
            gradient_norm=5.1, running_avg=1.0, threshold_multiplier=5.0
        ) is True


class TestTraumaHandling:
    """Test trauma event creation and recording."""
    
    def test_handle_fracture_creates_event(self, handler):
        event = handler.handle_fracture(
            gradient_norm=10.0,
            spike_ratio=10.0,
            deficit_type="factual",
            grads={},
        )
        
        assert isinstance(event, TraumaEvent)
        assert event.gradient_norm == 10.0
        assert event.spike_ratio == 10.0
        assert event.deficit_type == "factual"
        assert event.integrated is False
    
    def test_fracture_count_increments(self, handler):
        assert handler._fracture_count == 0
        
        handler.handle_fracture(10.0, 10.0, "factual", {})
        assert handler._fracture_count == 1
        
        handler.handle_fracture(15.0, 15.0, "contextual", {})
        assert handler._fracture_count == 2
    
    def test_trauma_stored_in_history(self, handler):
        handler.handle_fracture(10.0, 10.0, "factual", {})
        handler.handle_fracture(15.0, 15.0, "contextual", {})
        
        assert handler.trauma_count == 2
        assert handler.has_unintegrated_traumas is True


class TestTherapy:
    """Test trauma therapy (integration during sleep Phase 3)."""
    
    def test_no_traumas_no_therapy(self, handler):
        result = handler.run_therapy()
        assert result["traumas_processed"] == 0
    
    def test_therapy_processes_traumas(self, handler):
        # Create a trauma with mock weights that have proper ndim/shape
        mock_weight = MagicMock()
        mock_weight.ndim = 2
        mock_weight.shape = (10, 10)
        mock_weight.__mul__ = MagicMock(return_value=mock_weight)
        mock_weight.__sub__ = MagicMock(return_value=mock_weight)
        mock_weight.reshape = MagicMock(return_value=mock_weight)
        
        mock_abs_result = MagicMock()
        mock_abs_result.item.return_value = 0.5
        mx.abs.return_value = mock_weight
        mx.sum.return_value = mock_abs_result
        
        handler.handle_fracture(10.0, 10.0, "factual", {"layer.weight": mock_weight})
        
        result = handler.run_therapy()
        assert result["traumas_processed"] == 1
    
    def test_therapy_increments_counter(self, handler):
        handler.run_therapy()
        handler.run_therapy()
        assert handler._therapy_count == 2


class TestStats:
    """Test statistics reporting."""
    
    def test_initial_stats(self, handler):
        stats = handler.get_stats()
        assert stats['total_fractures'] == 0
        assert stats['total_traumas'] == 0
        assert stats['unintegrated'] == 0
        assert stats['therapy_sessions'] == 0
    
    def test_stats_after_fracture(self, handler):
        handler.handle_fracture(10.0, 10.0, "factual", {})
        
        stats = handler.get_stats()
        assert stats['total_fractures'] == 1
        assert stats['total_traumas'] == 1
        assert stats['unintegrated'] == 1
