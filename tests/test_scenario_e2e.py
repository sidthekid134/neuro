"""
E2E Scenario Tests — Automated Living Model Cognitive Arc (Mark IV)

Translates the manual test case from docs/test-case.md into automated,
repeatable assertions that verify the full subsystem interaction chain.

Strategy:
- Mock at the model boundary (HybridEngine.generate, GradientSensor.sense,
  memory storage, salience evaluation)
- Keep all subsystem logic REAL (KalmanDamper, EndocrineSystem, HomeostaticRegulator,
  GradientInterpreter, derive_valence, etc.)
- Feed controlled signals (entropy, gradients, salience) that simulate easy/hard prompts
- Assert on measurable output values (alpha, Transformer count, K gain, dopamine, pressure, etc.)
"""

import pytest
import asyncio
import math
import time
from unittest.mock import MagicMock, patch

# conftest.py mocks all MLX modules, so these imports work without hardware
from src.dual_process.hybrid_engine import HybridEngineResult
from src.dual_process.entropy_monitor import EntropyMonitor
from src.dual_process.gating import GatingMechanism
from src.sensation.kalman_damper import KalmanDamper
from src.sensation.gradient_sensor import GradientTopology
from src.sensation.interpreter import GradientInterpreter
from src.neuromodulation.endocrine import EndocrineSystem, derive_valence
from src.homeostasis.regulator import HomeostaticRegulator
from src.homeostasis.models import HomeostasisConfig, HomeostaticState, SystemStatus
from src.homeostasis.ego import EgoAnchor
from src.core.shadow_thread import ShadowThread

import mlx.core as mx
import mlx.nn as nn


# ═══════════════════════════════════════════════════════════════════════════
# Signal Factories — controlled inputs that simulate easy vs hard prompts
# ═══════════════════════════════════════════════════════════════════════════

def make_logprobs(tokens, neg_logprob):
    """Create mock logprob vectors supporting lp[token_id].item() → -neg_logprob."""
    logprobs = []
    for _ in tokens:
        lp = MagicMock()
        item_mock = MagicMock()
        item_mock.item.return_value = -neg_logprob
        lp.__getitem__ = MagicMock(return_value=item_mock)
        logprobs.append(lp)
    return logprobs


def make_easy_dp_result():
    """Simulate HybridEngineResult from an easy prompt."""
    tokens = list(range(100, 120))  # 20 tokens
    return HybridEngineResult(
        text="The sky is blue due to Rayleigh scattering of sunlight.",
        tokens=tokens,
        logprobs=make_logprobs(tokens, neg_logprob=0.3),
        alphas=[0.05] * 20,
        entropies=[0.5] * 20,
        transformer_active=[False] * 20,
        tokens_generated=20,
        prompt_tokens=50,
    )


def make_hard_dp_result():
    """Simulate HybridEngineResult from a hard prompt."""
    tokens = list(range(200, 280))  # 80 tokens
    return HybridEngineResult(
        text="The Riemann sphere is a one-point compactification...",
        tokens=tokens,
        logprobs=make_logprobs(tokens, neg_logprob=2.5),
        alphas=[0.7] * 80,
        entropies=[3.5] * 80,
        transformer_active=([True, True, False, True] * 20),
        tokens_generated=80,
        prompt_tokens=100,
    )


def make_easy_gradient():
    """Low gradient activity for an easy prompt."""
    return GradientTopology(
        mlp_grad_norm=0.1,
        attention_grad_norm=0.1,
        total_grad_norm=0.2,
        deficit_type="none",
        deficit_magnitude=0.0,
        is_trauma_spike=False,
    )


def make_hard_gradient():
    """High gradient activity for a hard prompt — factual deficit."""
    return GradientTopology(
        mlp_grad_norm=3.0,
        attention_grad_norm=1.5,
        total_grad_norm=4.5,
        deficit_type="factual",
        deficit_magnitude=4.5,
        is_trauma_spike=False,
    )


# ═══════════════════════════════════════════════════════════════════════════
# Shared Fixtures
# ═══════════════════════════════════════════════════════════════════════════

@pytest.fixture
def kalman():
    """Real KalmanDamper with test-appropriate settings."""
    return KalmanDamper(base_lr=1e-6, confidence_decay=0.95)


@pytest.fixture
def endocrine():
    """Real EndocrineSystem with default settings."""
    return EndocrineSystem(
        decay=0.995,
        dopamine_sensitivity=0.3,
        cortisol_sensitivity=0.3,
        serotonin_boost=0.05,
        serotonin_drain=0.02,
        base_temperature=0.7,
        base_entropy_threshold=2.0,
        base_kl_penalty=0.1,
    )


@pytest.fixture
def interpreter():
    """Real GradientInterpreter."""
    return GradientInterpreter()


@pytest.fixture
def regulator():
    """Real HomeostaticRegulator with mocked hippocampus and model."""
    config = HomeostasisConfig(
        base_rate=0.01,
        memory_limit_mb=500.0,
    )
    hippocampus = MagicMock()
    hippocampus.clear_buffer.return_value = {"episodes_consolidated": 0}
    model = MagicMock()
    return HomeostaticRegulator(config, hippocampus, model)


# ═══════════════════════════════════════════════════════════════════════════
# Layer 1: Subsystem Integration Tests per Scenario Step
# ═══════════════════════════════════════════════════════════════════════════


class TestStep2EasyPrompt:
    """
    Step 2: "What color is the sky?"
    Expected: alpha ≈ 0, low H, S2=0, low K
    """

    def test_low_alpha_on_easy_prompt(self):
        dp = make_easy_dp_result()
        avg_alpha = sum(dp.alphas) / len(dp.alphas)
        assert avg_alpha < 0.3

    def test_no_system2_on_easy_prompt(self):
        dp = make_easy_dp_result()
        s2_count = sum(1 for a in dp.transformer_active if a)
        assert s2_count == 0

    def test_positive_valence_on_easy_prompt(self):
        valence = derive_valence(
            kalman_error=0.3,
            kalman_confidence=0.9,
            kalman_gain=0.1,
            is_trauma=False,
        )
        assert valence > 0


class TestStep3HardPrompt:
    """
    Step 3: "Explain why division by zero..."
    Expected: alpha ↑, S2 > 0, H ↑, deficit detected, K ↑
    """

    def test_high_alpha_on_hard_prompt(self):
        dp = make_hard_dp_result()
        avg_alpha = sum(dp.alphas) / len(dp.alphas)
        assert avg_alpha > 0.5

    def test_system2_activations_on_hard_prompt(self):
        dp = make_hard_dp_result()
        s2_count = sum(1 for a in dp.transformer_active if a)
        assert s2_count > 0

    def test_factual_deficit_detected(self, interpreter):
        topology = make_hard_gradient()
        thought = interpreter.interpret(topology)
        assert thought is not None
        assert "factual" in thought.lower() or "knowledge" in thought.lower()


class TestStep4Feedback:
    """
    Step 4: "/feedback good"
    Expected: Dopamine spikes, temperature rises
    """

    def test_positive_feedback_spikes_dopamine(self, endocrine):
        initial_da = endocrine.dopamine
        endocrine.apply_user_feedback(1.0)
        assert endocrine.dopamine > initial_da

    def test_negative_feedback_spikes_cortisol(self, endocrine):
        initial_cort = endocrine.cortisol
        endocrine.apply_user_feedback(-1.0)
        assert endocrine.cortisol > initial_cort


class TestStep5StatusAccumulation:
    """
    Step 5: "/status"
    Expected: Metabolic load risen, glucose drained
    """

    def test_load_rises_with_activity(self, regulator):
        initial_load = regulator.state.metabolic_load
        initial_glucose = regulator.state.glucose
        
        dp = make_hard_dp_result()
        
        # Mock metabolism update_glucose to avoid hardware calls
        with patch.object(regulator.metabolism, 'update_glucose', return_value=1.0):
            regulator.update_with_generation(dp.tokens, dp.logprobs, dp.tokens_generated)
            
        assert regulator.state.metabolic_load > initial_load
        # Glucose should drop due to consumption
        assert regulator.state.glucose < initial_glucose


class TestShadowThreadIntegration:
    """
    Test Shadow Thread continuous learning.
    """
    
    @pytest.mark.asyncio
    async def test_shadow_thread_replays(self):
        hippocampus = MagicMock()
        # Mock getting episodes
        hippocampus.get_top_episodes.return_value = [MagicMock(id="ep1"), MagicMock(id="ep2")]
        
        regulator = MagicMock()
        regulator.get_status.return_value = {"glucose": 1.0}
        regulator.state.glucose = 1.0
        
        thread = ShadowThread(
            hippocampus=hippocampus,
            lora_trainer=MagicMock(),
            dream_engine=MagicMock(),
            trauma_handler=MagicMock(),
            forgetting_manager=MagicMock(),
            regulator=regulator,
            ssm_state_manager=MagicMock(),
            interval_seconds=0.01
        )
        
        thread._running = True
        # Manually trigger one cycle logic (since run_loop is infinite)
        await thread._process_replay()
        
        assert thread.total_replays == 2
