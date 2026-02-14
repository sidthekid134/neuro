"""
Tests for the Sensation Module (Section 3)

Tests:
- Gradient Interpreter: topology to thought translation
- Kalman Gain Damper: Q signal and K coefficient
- Discovery Loop: mode selection
"""

import pytest
from unittest.mock import MagicMock, patch

from src.sensation.gradient_sensor import GradientTopology
from src.sensation.interpreter import GradientInterpreter
from src.sensation.kalman_damper import KalmanDamper, QueasinessSignal
from src.sensation.discovery import DiscoveryLoop, DiscoveryMode


class TestGradientInterpreter:
    """Test gradient topology to semantic thought translation."""
    
    def test_no_signal_returns_none(self):
        interpreter = GradientInterpreter()
        
        topology = GradientTopology(total_grad_norm=0.001)
        result = interpreter.interpret(topology)
        assert result is None
    
    def test_factual_deficit(self):
        interpreter = GradientInterpreter()
        
        topology = GradientTopology(
            mlp_grad_norm=3.0,
            attention_grad_norm=0.5,
            total_grad_norm=3.5,
            deficit_type="factual",
        )
        result = interpreter.interpret(topology)
        assert result is not None
        assert "factual" in result.lower() or "knowledge" in result.lower()
    
    def test_contextual_deficit(self):
        interpreter = GradientInterpreter()
        
        topology = GradientTopology(
            mlp_grad_norm=0.5,
            attention_grad_norm=3.0,
            total_grad_norm=3.5,
            deficit_type="contextual",
        )
        result = interpreter.interpret(topology)
        assert result is not None
        assert "contextual" in result.lower() or "coherence" in result.lower() or "attention" in result.lower()
    
    def test_trauma_generates_critical_thought(self):
        interpreter = GradientInterpreter()
        
        topology = GradientTopology(
            total_grad_norm=10.0,
            deficit_type="factual",
            is_trauma_spike=True,
        )
        result = interpreter.interpret(topology)
        assert result is not None
        assert "CRITICAL" in result
    
    def test_mixed_deficit(self):
        interpreter = GradientInterpreter()
        
        topology = GradientTopology(
            mlp_grad_norm=2.0,
            attention_grad_norm=2.0,
            total_grad_norm=4.0,
            deficit_type="both",
        )
        result = interpreter.interpret(topology)
        assert result is not None
        assert "both" in result.lower() or "mixed" in result.lower()


class TestKalmanDamper:
    """Test the Kalman Gain Damper."""
    
    def test_initialization(self):
        damper = KalmanDamper(base_lr=1e-6, confidence_decay=0.95)
        assert damper.base_lr == 1e-6
        assert damper.confidence_decay == 0.95
    
    def test_first_update_initializes(self):
        damper = KalmanDamper()
        signal = damper.update(entropies=[2.0], prediction_error=1.0)
        assert isinstance(signal, QueasinessSignal)
        assert signal.error == 1.0
    
    def test_high_error_low_confidence_learns(self):
        """High error + low confidence should give K near 1 (learn)."""
        damper = KalmanDamper(base_lr=1e-6, learning_threshold=0.1)
        
        # Feed in highly variable entropy to lower confidence
        variable_entropies = [1.0, 5.0, 0.5, 4.0, 1.5, 6.0, 0.3, 5.5, 1.2, 4.8]
        damper.update(entropies=variable_entropies, prediction_error=0.5)
        
        # Now a high error signal with variable entropy
        signal = damper.update(entropies=[5.0, 0.5, 4.5, 1.0, 5.5], prediction_error=3.0)
        
        # Should have relatively high K (model knows it's confused)
        assert signal.kalman_gain > 0
        assert signal.effective_lr > 0
    
    def test_low_error_doesnt_learn(self):
        """Low error should give K near 0 (nothing to learn)."""
        damper = KalmanDamper(base_lr=1e-6)
        
        # Stable, low entropy and low error
        for _ in range(10):
            signal = damper.update(entropies=[1.5, 1.4, 1.6, 1.5, 1.5], prediction_error=0.1)
        
        # K should be low - nothing surprising happening
        assert signal.kalman_gain < 0.5
    
    def test_effective_lr_modulation(self):
        """Effective LR should be base_lr * K."""
        damper = KalmanDamper(base_lr=1e-4)
        signal = damper.update(entropies=[2.0, 1.5, 2.5], prediction_error=1.0)
        
        assert signal.effective_lr == damper.base_lr * signal.kalman_gain
    
    def test_stats(self):
        damper = KalmanDamper()
        damper.update(entropies=[2.0, 1.5], prediction_error=1.0)
        
        stats = damper.get_stats()
        assert 'update_count' in stats
        assert stats['update_count'] == 1
        assert 'current_confidence' in stats
        assert 'error_baseline' in stats
        assert 'last_intra_variance' in stats
    
    def test_intra_generation_variance_drops_confidence(self):
        """High intra-generation entropy variance should lower confidence."""
        damper = KalmanDamper()
        
        # Uniform low entropy = high confidence
        signal_easy = damper.update(
            entropies=[0.3, 0.4, 0.3, 0.5, 0.3, 0.4, 0.3, 0.4],
            prediction_error=0.5
        )
        
        # Highly variable entropy = low confidence
        damper2 = KalmanDamper()
        signal_hard = damper2.update(
            entropies=[0.2, 3.5, 0.4, 2.8, 0.1, 4.0, 0.3, 3.2],
            prediction_error=0.5
        )
        
        assert signal_easy.confidence > signal_hard.confidence


class TestDiscoveryLoop:
    """Test the epistemic curiosity loop."""
    
    def test_initialization(self):
        model = MagicMock()
        tokenizer = MagicMock()
        
        loop = DiscoveryLoop(model, tokenizer, max_cycles=5)
        assert loop.max_cycles == 5
    
    def test_stats(self):
        model = MagicMock()
        tokenizer = MagicMock()
        
        loop = DiscoveryLoop(model, tokenizer)
        stats = loop.get_stats()
        
        assert stats['total_discoveries'] == 0
        assert stats['internal'] == 0
        assert stats['social'] == 0
        assert stats['external'] == 0
