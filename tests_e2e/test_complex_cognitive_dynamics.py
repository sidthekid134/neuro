"""
Complex E2E Test - Cognitive Dynamics & Subsystem Interactions
Focus: Model Weights, Endocrine Response, Ego, Trauma, Reward/Valence.

This test goes deeper than the standard live arc by specifically targeting
and verifying the internal state dynamics of the Mark IV architecture.
"""

import os
import sys
import shutil
import logging
import time
import asyncio
import pytest
import mlx.core as mx

# ═══════════════════════════════════════════════════════════════════════════
# Environment Setup
# ═══════════════════════════════════════════════════════════════════════════

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST_DB_PATH = os.path.join(PROJECT_ROOT, "data", "test_e2e_complex")

# Override DB path so we don't corrupt real data
os.environ["NEURO_DB_PATH"] = TEST_DB_PATH
os.environ["NEURO_ENV"] = "testing"
os.environ["NEURO_LOG_LEVEL"] = "DEBUG"

# Ensure project root is on path
sys.path.insert(0, PROJECT_ROOT)

from src.config import ConfigManager
from src.core.organism import Organism

logger = logging.getLogger("e2e.complex")

# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════

def clear_test_db():
    if os.path.exists(TEST_DB_PATH):
        shutil.rmtree(TEST_DB_PATH, ignore_errors=True)
        logger.info(f"Cleared test database at {TEST_DB_PATH}")

def reset_config_singleton():
    if hasattr(ConfigManager, "_instance"):
        del ConfigManager._instance
        logger.info("Reset ConfigManager singleton")

def log_section(title: str):
    border = "=" * 70
    logger.info("")
    logger.info(border)
    logger.info(f"  {title}")
    logger.info(border)

# ═══════════════════════════════════════════════════════════════════════════
# The Test
# ═══════════════════════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_complex_cognitive_dynamics():
    """
    Deep dive test into Mark IV subsystems:
    1. Endocrine dynamics (Dopamine/Cortisol/Oxytocin loops)
    2. Trauma handling (Manifold fractures & therapy)
    3. Ego permeability (Oxytocin -> KL Penalty)
    4. Plasticity (TTT & Shadow Thread)
    """
    
    # SETUP
    log_section("SETUP")
    clear_test_db()
    reset_config_singleton()
    
    organism = Organism()
    await organism.start()
    
    # Stop the background shadow thread loop to prevent concurrent MLX access crashes
    # We will trigger shadow thread actions manually for testing
    if organism.shadow_thread:
        await organism.shadow_thread.stop()
        logger.info("Shadow Thread background loop stopped for controlled testing")
    
    try:
        assert organism.state.running, "Organism failed to start"
        
        # ═══════════════════════════════════════════════════════════════
        # 1. ENDOCRINE & VALENCE DYNAMICS
        # ═══════════════════════════════════════════════════════════════
        log_section("1. ENDOCRINE & VALENCE DYNAMICS")
        
        # Baseline
        base_da = organism.endocrine.dopamine
        base_cort = organism.endocrine.cortisol
        base_oxy = organism.endocrine.oxytocin
        logger.info(f"Baseline: DA={base_da:.3f}, CORT={base_cort:.3f}, OXY={base_oxy:.3f}")
        
        # A. Positive Reinforcement Loop
        logger.info("--- Stimulus: Positive Feedback ---")
        # We use apply_feedback directly to simulate strong signal
        # Note: reward_signal will warn "No pending episode" because we haven't generated yet.
        # This is expected; we are testing the Endocrine response here, not memory tagging.
        await organism.apply_feedback(1.0)
        
        new_da = organism.endocrine.dopamine
        new_oxy = organism.endocrine.oxytocin
        
        logger.info(f"Post-Positive: DA={new_da:.3f}, OXY={new_oxy:.3f}")
        assert new_da > base_da, "Dopamine should increase after positive feedback"
        assert new_oxy > base_oxy, "Oxytocin should increase after positive feedback"
        
        # B. Negative Reinforcement Loop (Stress)
        logger.info("--- Stimulus: Negative Feedback ---")
        await organism.apply_feedback(-1.0)
        
        new_cort = organism.endocrine.cortisol
        dropped_da = organism.endocrine.dopamine
        
        logger.info(f"Post-Negative: CORT={new_cort:.3f}, DA={dropped_da:.3f}")
        assert new_cort > base_cort, "Cortisol should increase after negative feedback"
        
        # Verify Oxytocin dropped (since apply_user_feedback explicitly reduces it)
        dropped_oxy = organism.endocrine.oxytocin
        assert dropped_oxy < new_oxy, "Oxytocin should decrease after negative feedback"

        # ═══════════════════════════════════════════════════════════════
        # 2. EGO & IDENTITY PERMEABILITY
        # ═══════════════════════════════════════════════════════════════
        log_section("2. EGO & IDENTITY PERMEABILITY")
        
        # Verify the theoretical link: High Oxytocin -> Low KL Penalty (High Permeability)
        
        # Snapshot current state
        current_kl_penalty = organism.endocrine.kl_penalty_weight
        current_oxy = organism.endocrine.oxytocin
        logger.info(f"Current: OXY={current_oxy:.3f} -> KL_PENALTY={current_kl_penalty:.5f}")
        
        # Force High Oxytocin (Trust Mode)
        logger.info("--- Forcing High Oxytocin (Trust Mode) ---")
        organism.endocrine._oxytocin = 0.95
        high_trust_kl = organism.endocrine.kl_penalty_weight
        logger.info(f"High Trust: OXY=0.95 -> KL_PENALTY={high_trust_kl:.5f}")
        
        assert high_trust_kl < current_kl_penalty, \
            "KL Penalty should decrease when Oxytocin (Trust) is high"
            
        # Force Low Oxytocin (Defensive Mode)
        logger.info("--- Forcing Low Oxytocin (Defensive Mode) ---")
        organism.endocrine._oxytocin = 0.05
        low_trust_kl = organism.endocrine.kl_penalty_weight
        logger.info(f"Low Trust: OXY=0.05 -> KL_PENALTY={low_trust_kl:.5f}")
        
        assert low_trust_kl > high_trust_kl, \
            "KL Penalty should be higher when Oxytocin (Trust) is low"

        # ═══════════════════════════════════════════════════════════════
        # 3. TRAUMA & MANIFOLD FRACTURES
        # ═══════════════════════════════════════════════════════════════
        log_section("3. TRAUMA & MANIFOLD FRACTURES")
        
        # Simulate a trauma event manually since we can't easily force a gradient spike via text
        logger.info("--- Simulating Manifold Fracture ---")
        
        # Create fake gradients
        fake_grads = {"layers.0.weights": mx.ones((10, 10))}
        
        trauma_event = await organism._run_with_model_lock(
            organism.trauma_handler.handle_fracture,
            gradient_norm=100.0,
            spike_ratio=10.0,
            deficit_type="simulated_test",
            grads=fake_grads
        )
        
        assert organism.trauma_handler.has_unintegrated_traumas, "Should have unintegrated trauma"
        assert organism.trauma_handler.trauma_count >= 1, "Trauma count should increment"
        logger.info(f"Trauma registered: {trauma_event}")
        
        # Verify Endocrine response to trauma
        # Trigger an update cycle with is_trauma=True
        organism.endocrine.update(salience=1.0, valence=-1.0, is_trauma=True)
        logger.info(f"Post-Trauma Endocrine: CORT={organism.endocrine.cortisol:.3f}")
        assert organism.endocrine.cortisol > 0.4, "Cortisol should spike significantly on trauma"

        # Run Therapy
        logger.info("--- Running Trauma Therapy ---")
        therapy_result = organism.trauma_handler.run_therapy()
        logger.info(f"Therapy Result: {therapy_result}")
        
        # Since we used a fake gradient, it might not integrate immediately depending on logic,
        # but we verify the method runs without error and returns stats.
        assert "traumas_processed" in therapy_result

        # ═══════════════════════════════════════════════════════════════
        # 4. PLASTICITY & WEIGHT UPDATES
        # ═══════════════════════════════════════════════════════════════
        log_section("4. PLASTICITY & WEIGHT UPDATES")
        
        # Send a message to trigger TTT
        logger.info("Sending input to trigger TTT...")
        await organism.process_input("Learn this specific phrase: The sky is neon green.")
        await organism.await_post_processing()
        
        ttt_stats = organism.fast_weight_updater.get_stats()
        logger.info(f"TTT Stats: {ttt_stats}")
        
        # If TTT is enabled in config, we should see updates
        if ttt_stats.get("enabled"):
            # Note: updates might be 0 if Kalman filter decides it's noise/low confidence
            # but we check the structure exists
            assert "updates_this_conversation" in ttt_stats
            
        # Shadow Thread Check
        logger.info("Waiting for Shadow Thread activity...")
        # Force a shadow thread cycle if possible, or just wait
        if organism.shadow_thread:
            # We can manually trigger a step to be sure
            await organism.shadow_thread._process_triad_training()
            
            shadow_stats = organism.shadow_thread.get_stats()
            logger.info(f"Shadow Stats: {shadow_stats}")
            assert "triad_updates" in shadow_stats

        # ═══════════════════════════════════════════════════════════════
        # 5. MEMORY VERIFICATION
        # ═══════════════════════════════════════════════════════════════
        log_section("5. MEMORY VERIFICATION")
        
        # Verify that the episode from Step 4 was actually saved to ChromaDB
        hippocampus = organism.memory_integration.hippocampus
        episode_count = hippocampus.get_episode_count()
        logger.info(f"Total Episodes in Hippocampus: {episode_count}")
        
        assert episode_count > 0, "Should have saved at least one episode"
        
        # Get the last episode and check metadata
        episodes = hippocampus.get_top_episodes(n=1, sort_by="timestamp")
        if episodes:
            last_ep = episodes[0]
            logger.info(f"Last Episode: ID={last_ep.id}, Importance={last_ep.importance:.2f}")
            logger.info(f"  Text: {last_ep.interaction_text[:50]}...")
            logger.info(f"  Metadata: {last_ep.metadata}")
            
            # Verify high importance due to gradient deficit (The sky is neon green)
            assert last_ep.importance > 10.0, "Episode should be highly important due to surprise/gradient"
            
    finally:
        log_section("TEARDOWN")
        await organism.stop()
        logger.info("Organism stopped")

if __name__ == "__main__":
    # Allow running directly
    asyncio.run(test_complex_cognitive_dynamics())
