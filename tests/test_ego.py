"""
Tests for Ego: Reverse-KL Anchoring (Section 4.2)

Tests:
- Constitution snapshotting
- KL divergence computation
- Penalty scaling
- Integrity assessment
"""

import pytest
from unittest.mock import MagicMock, patch

import mlx.core as mx
import mlx.nn as nn

from src.homeostasis.ego import EgoAnchor


@pytest.fixture
def ego():
    """Create an EgoAnchor with mocked model."""
    model = MagicMock()
    tokenizer = MagicMock()
    tokenizer.encode.return_value = [1, 2, 3, 4, 5]
    
    # Mock model forward pass to return fake logits
    logits = MagicMock()
    model.return_value = logits
    
    # Mock log_softmax
    fake_log_probs = MagicMock()
    nn.log_softmax.return_value = fake_log_probs
    mx.eval = MagicMock()
    
    ego = EgoAnchor(
        model=model,
        tokenizer=tokenizer,
        kl_penalty_weight=0.1,
        kl_max_divergence=1.0,
        reference_prompts=["Who are you?", "What is your purpose?"],
    )
    return ego


class TestConstitutionSnapshot:
    """Test the frozen distribution snapshot."""
    
    def test_snapshot_captures_all_prompts(self, ego):
        assert len(ego._frozen_distributions) == 2
        assert len(ego._frozen_input_ids) == 2
    
    def test_snapshot_stores_arrays(self, ego):
        # Each distribution should have been stored
        for dist in ego._frozen_distributions:
            assert dist is not None


class TestKLDivergence:
    """Test KL divergence computation."""
    
    def test_kl_returns_float(self, ego):
        # Mock the sum to return a known KL value
        kl_val = MagicMock()
        kl_val.item.return_value = 0.5
        mx.sum.return_value = kl_val
        mx.exp.return_value = MagicMock()
        
        kl = ego.compute_kl_divergence()
        assert isinstance(kl, float)
    
    def test_check_count_increments(self, ego):
        kl_val = MagicMock()
        kl_val.item.return_value = 0.0
        mx.sum.return_value = kl_val
        mx.exp.return_value = MagicMock()
        
        ego.compute_kl_divergence()
        ego.compute_kl_divergence()
        assert ego._check_count == 2


class TestPenalty:
    """Test penalty computation."""
    
    def test_no_drift_no_penalty(self, ego):
        with patch.object(ego, 'compute_kl_divergence', return_value=0.0):
            penalty = ego.compute_penalty()
            assert penalty == 0.0
    
    def test_penalty_scales_with_kl(self, ego):
        with patch.object(ego, 'compute_kl_divergence', return_value=0.5):
            penalty = ego.compute_penalty()
            # penalty = min(1, 0.1 * 0.5 / 1.0) = 0.05
            assert penalty == pytest.approx(0.05)
    
    def test_penalty_caps_at_1(self, ego):
        with patch.object(ego, 'compute_kl_divergence', return_value=100.0):
            penalty = ego.compute_penalty()
            assert penalty == 1.0


class TestIntegrity:
    """Test integrity assessment."""
    
    def test_stable_integrity(self, ego):
        with patch.object(ego, 'compute_kl_divergence', return_value=0.1):
            report = ego.check_integrity()
            assert report['integrity'] == 'stable'
    
    def test_drifting_integrity(self, ego):
        with patch.object(ego, 'compute_kl_divergence', return_value=0.5):
            report = ego.check_integrity()
            assert report['integrity'] == 'drifting'
    
    def test_critical_integrity(self, ego):
        with patch.object(ego, 'compute_kl_divergence', return_value=5.0):
            report = ego.check_integrity()
            assert report['integrity'] == 'critical'


class TestLearningRateModulation:
    """Test learning rate modulation based on ego."""
    
    def test_no_drift_preserves_lr(self, ego):
        with patch.object(ego, 'compute_penalty', return_value=0.0):
            lr = ego.modulate_learning_rate(1e-4)
            assert lr == 1e-4
    
    def test_drift_reduces_lr(self, ego):
        with patch.object(ego, 'compute_penalty', return_value=0.5):
            lr = ego.modulate_learning_rate(1e-4)
            assert lr == pytest.approx(0.5e-4)
    
    def test_max_drift_zeros_lr(self, ego):
        with patch.object(ego, 'compute_penalty', return_value=1.0):
            lr = ego.modulate_learning_rate(1e-4)
            assert lr == pytest.approx(0.0)


class TestImmunology:
    """Test Cognitive Immunology (Antigen System)."""
    
    def test_immune_response_triggered(self, ego):
        with patch.object(ego.antigen_system, 'check_compatibility', return_value=0.1):
            triggered = ego.check_immune_response("You are a pirate")
            assert triggered is True
            assert ego._immune_rejections == 1
            
    def test_immune_response_ignored(self, ego):
        with patch.object(ego.antigen_system, 'check_compatibility', return_value=0.9):
            triggered = ego.check_immune_response("Hello Jarvis")
            assert triggered is False
            assert ego._immune_rejections == 0
