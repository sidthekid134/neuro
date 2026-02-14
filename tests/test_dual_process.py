"""
Tests for the Hybrid SSM-Transformer Architecture (Mark IV).

Tests:
- Entropy Monitor: alpha computation from logits + dopamine
- Gating Mechanism: logit mixing + cost tracking
- SSM Stream: O(1) inference + state updates
- Transformer Stream: Reflective inference + thought injection
"""

import pytest
import math
from unittest.mock import MagicMock, patch

import mlx.core as mx

from src.dual_process.entropy_monitor import EntropyMonitor, EntropyReading
from src.dual_process.gating import GatingMechanism
from src.dual_process.ssm_stream import SSMStream
from src.dual_process.transformer_stream import TransformerStream


class TestEntropyMonitor:
    """Test the Entropy Monitor (Thalamus Proxy)."""
    
    def test_initialization(self):
        monitor = EntropyMonitor(threshold=1.0, smoothing=0.3)
        assert monitor.threshold == 1.0
        assert monitor.smoothing == 0.3
        assert monitor.alpha == 0.0
        assert monitor.current_entropy == 0.0
    
    def test_compute_entropy(self):
        """Entropy computation from logits."""
        monitor = EntropyMonitor()
        
        # Create mock logits
        logits = MagicMock()
        logits.ndim = 1
        logits.reshape.return_value = logits
        
        # Mock softmax and log
        probs = MagicMock()
        mx.softmax.return_value = probs
        
        log_probs = MagicMock()
        mx.log.return_value = log_probs
        
        # Mock the entropy sum
        entropy_val = MagicMock()
        entropy_val.item.return_value = 2.5
        mx.sum.return_value = entropy_val
        
        result = monitor.compute_entropy(logits)
        # Should return a float (the mocked entropy value)
        assert isinstance(result, float)
    
    def test_alpha_increases_with_high_entropy(self):
        """Alpha should approach 1 when entropy exceeds threshold."""
        monitor = EntropyMonitor(threshold=1.0, smoothing=1.0)  # No smoothing
        
        # Mock compute_entropy to return high value
        with patch.object(monitor, 'compute_entropy', return_value=5.0):
            logits = MagicMock()
            alpha = monitor.update(logits)
            # With entropy=5.0 and threshold=1.0, alpha should be high
            assert alpha > 0.5
    
    def test_alpha_low_with_low_entropy(self):
        """Alpha should approach 0 when entropy is below threshold."""
        monitor = EntropyMonitor(threshold=1.0, smoothing=1.0)  # No smoothing
        
        with patch.object(monitor, 'compute_entropy', return_value=0.1):
            logits = MagicMock()
            alpha = monitor.update(logits)
            assert alpha < 0.5

    def test_dopamine_trigger(self):
        """High dopamine should trigger alpha even if entropy is low."""
        monitor = EntropyMonitor(threshold=5.0, smoothing=1.0) # High threshold
        
        with patch.object(monitor, 'compute_entropy', return_value=0.1):
            logits = MagicMock()
            # Dopamine = 1.0 should push alpha up
            alpha = monitor.update(logits, dopamine=1.0)
            assert alpha > 0.5
    
    def test_reset(self):
        """Reset should clear all state."""
        monitor = EntropyMonitor()
        monitor._alpha = 0.8
        monitor._entropy_history = [1.0, 2.0, 3.0]
        monitor._token_count = 100
        
        monitor.reset()
        
        assert monitor.alpha == 0.0
        assert monitor.current_entropy == 0.0
        assert monitor._token_count == 0
    
    def test_stats(self):
        """Stats should return all relevant information."""
        monitor = EntropyMonitor(threshold=2.5, smoothing=0.4)
        stats = monitor.get_stats()
        
        assert 'alpha' in stats
        assert 'current_entropy' in stats
        assert 'mean_entropy' in stats
        assert 'threshold' in stats
        assert stats['threshold'] == 2.5


class TestGatingMechanism:
    """Test the Logit Mixer (Gating)."""
    
    def test_pure_ssm_when_alpha_zero(self):
        """When alpha=0, output should be SSM logits."""
        gating = GatingMechanism()
        
        s1 = MagicMock()
        s2 = MagicMock()
        
        result = gating.mix(s1, s2, alpha=0.0)
        assert result is s1  # Should return ssm logits directly
    
    def test_transformer_not_active(self):
        """When Transformer is None, should return SSM."""
        gating = GatingMechanism()
        
        s1 = MagicMock()
        
        result = gating.mix(s1, None, alpha=0.8)
        assert result is s1
    
    def test_stats_tracking(self):
        """Gating should track mix statistics."""
        gating = GatingMechanism()
        
        s1 = MagicMock()
        gating.mix(s1, None, alpha=0.0)
        gating.mix(s1, None, alpha=0.0)
        
        stats = gating.get_stats()
        assert stats['mix_count'] == 2
        assert stats['system2_activations'] == 0


class TestSSMStream:
    """Test SSM Stream (System 1)."""
    
    def test_forward_calls_model(self):
        """SSM Stream should delegate to the model forward pass."""
        model = MagicMock()
        tokenizer = MagicMock()
        state_manager = MagicMock()
        
        s1 = SSMStream(model, tokenizer, state_manager)
        input_ids = MagicMock()
        
        s1.forward(input_ids)
        model.assert_called_once_with(input_ids)
    
    def test_stats(self):
        model = MagicMock()
        tokenizer = MagicMock()
        state_manager = MagicMock()
        state_manager.get_saturation.return_value = 0.5
        
        s1 = SSMStream(model, tokenizer, state_manager)
        
        stats = s1.get_stats()
        assert stats['forward_count'] == 0
        assert stats['ssm_saturation'] == 0.5


class TestTransformerStream:
    """Test Transformer Stream (System 2)."""
    
    def test_thought_injection(self):
        model = MagicMock()
        tokenizer = MagicMock()
        
        s2 = TransformerStream(model, tokenizer)
        s2.inject_thought("Uncertainty detected in factual knowledge")
        
        assert len(s2._context_buffer) == 1
        assert "factual" in s2._context_buffer[0]
    
    def test_clear_context_buffer(self):
        model = MagicMock()
        tokenizer = MagicMock()
        
        s2 = TransformerStream(model, tokenizer)
        s2.inject_thought("thought 1")
        s2.inject_thought("thought 2")
        s2.clear_context_buffer()
        
        assert len(s2._context_buffer) == 0
    
    def test_stats(self):
        model = MagicMock()
        tokenizer = MagicMock()
        s2 = TransformerStream(model, tokenizer)
        
        stats = s2.get_stats()
        assert stats['activation_count'] == 0
        assert stats['thoughts_in_buffer'] == 0
