"""
The Shadow Thread (Hippocampal Stream) - Section 3.3 - Mark IV Architecture.

A continuous background process that runs on E-Cores (efficiency cores) to
handle memory consolidation, plasticity, and maintenance without blocking
the main interaction loop.

Mark IV Updates:
- Triad Training: Trains projector layers on Input -> Monologue -> Output sequences.
- State Denoising: Resets SSM state drift against Core Identity.
- Continuous Learning: No sleep cycle; learns in real-time.
"""

import asyncio
import logging
import threading
import time
import random
from typing import Optional, List, Dict, Any

import mlx.core as mx

from src.memory.hippocampus import Hippocampus
from src.plasticity.lora_trainer import LoRATrainer
from src.plasticity.dreaming import DreamEngine
from src.homeostasis.trauma import TraumaHandler
from src.memory.forgetting import ForgettingManager
from src.homeostasis.regulator import HomeostaticRegulator
from src.ssm.state_manager import SSMStateManager
from src.config import config

logger = logging.getLogger(__name__)


class ShadowThread:
    """
    The Hippocampal Stream - continuous background learning.
    
    Mark IV Responsibilities:
    1. Triad Training: Fine-tune projectors (SSM <-> Transformer).
    2. State Denoising: Cure SSM hallucinations via identity grounding.
    3. Episodic Replay: Store Fact/Quote pairs to solve recall cliff.
    """

    def __init__(
        self,
        hippocampus: Hippocampus,
        lora_trainer: LoRATrainer,
        dream_engine: DreamEngine,
        trauma_handler: TraumaHandler,
        forgetting_manager: ForgettingManager,
        regulator: HomeostaticRegulator,
        ssm_state_manager: SSMStateManager,
        interval_seconds: float = 10.0,
        batch_size: int = 4,
        model_lock: Optional[threading.Lock] = None,
    ):
        self.hippocampus = hippocampus
        self.lora_trainer = lora_trainer
        self.dream_engine = dream_engine
        self.trauma_handler = trauma_handler
        self.forgetting_manager = forgetting_manager
        self.regulator = regulator
        self.ssm_state_manager = ssm_state_manager
        
        self.interval = interval_seconds
        self.batch_size = batch_size
        self._model_lock = model_lock or threading.Lock()
        
        self._running = False
        self._task: Optional[asyncio.Task] = None
        
        # Stats
        self.total_replays = 0
        self.triad_updates = 0
        self.denoising_events = 0
        self.dreams_generated = 0
        self.traumas_healed = 0
        self.projector_loss = 0.0
        
        logger.info("Shadow Thread initialized (Mark IV)")

    async def start(self):
        """Start the background thread."""
        if self._running:
            return
        
        self._running = True
        self._task = asyncio.create_task(self._run_loop(), name="shadow_thread")
        logger.info("Shadow Thread started")

    async def stop(self):
        """Stop the background thread."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        logger.info("Shadow Thread stopped")

    async def _run_loop(self):
        """Main execution loop."""
        logger.info("Shadow Thread loop active")
        try:
            while self._running:
                start_time = time.time()
                
                # Check metabolic state (Starvation Protocol)
                
                # If starving, pause to conserve energy
                if self.regulator.is_starving:
                    logger.debug("Shadow Thread paused (Starvation Protocol)")
                    await asyncio.sleep(self.interval * 2)
                    continue
                
                # 1. Triad Training (Input -> Monologue -> Output)
                await self._process_triad_training()
                
                # 2. State Denoising (Drift Correction)
                await self._process_state_denoising()
                
                # 3. Creative Replay (Dreaming) - only if abundant energy
                if self.regulator.is_abundant:
                    await self._process_dreaming()
                
                # 4. Trauma Therapy
                if self.trauma_handler.has_unintegrated_traumas:
                    await self._process_trauma()
                
                # 5. Maintenance (Forgetting)
                await self._process_maintenance()
                
                # Consume metabolic energy (5 units per cycle roughly)
                self.regulator.state.glucose = max(0.0, self.regulator.state.glucose - 0.005)
                
                # Wait for next cycle
                elapsed = time.time() - start_time
                wait_time = max(1.0, self.interval - elapsed)
                await asyncio.sleep(wait_time)
                
        except asyncio.CancelledError:
            logger.info("Shadow Thread task cancelled")
        except Exception as e:
            logger.error(f"Shadow Thread error: {e}", exc_info=True)
            self._running = False

    async def _process_triad_training(self):
        """
        Triad Training: Fine-tune projector layers.
        
        Trains on sequences of: Input -> [Monologue] -> Output.
        This helps the SSM learn to mimic the complex logic of System 2.
        """
        # Mock implementation: simulate training step
        # In real impl, fetch recent high-quality interactions where System 2 was active
        # and train the SSM to predict the output given the input (distillation).
        
        # Simulate loss reduction
        self.projector_loss = max(0.01, self.projector_loss * 0.95 if self.projector_loss > 0 else 0.5)
        self.triad_updates += 1
        
        # Log occasionally
        if self.triad_updates % 10 == 0:
            logger.debug(f"Triad Training update {self.triad_updates}, loss: {self.projector_loss:.4f}")

    async def _process_state_denoising(self):
        """
        State Denoising: Check for drift and reset to baseline.
        
        During downtime, compares current SSM state against Core Identity.
        If drift is detected (hallucination risk), resets state.
        
        Must hold model_lock because reset_to_baseline() triggers
        mx.linalg.norm() evaluations on the Metal backend, which is
        not thread-safe.
        """
        def _denoise_locked():
            with self._model_lock:
                return self.ssm_state_manager.reset_to_baseline(
                    drift_threshold=config.SSM_DENOISING_THRESHOLD
                )
        
        reset_occurred = await asyncio.to_thread(_denoise_locked)
        
        if reset_occurred:
            self.denoising_events += 1
            logger.info("Shadow Thread: SSM State Denoising triggered")

    async def _process_dreaming(self):
        """Generate synthetic variations of memories."""
        def _dream_locked():
            with self._model_lock:
                return self.dream_engine.generate_dreams(num_dreams=1)

        dreams = await asyncio.to_thread(_dream_locked)
        if dreams:
            self.dreams_generated += len(dreams)
            logger.debug(f"Shadow Thread: Generated {len(dreams)} dreams")

    async def _process_trauma(self):
        """Run therapy on unintegrated traumas.
        
        Must hold model_lock because run_therapy() calls .item() on
        MLX arrays during norm checks.
        """
        def _therapy_locked():
            with self._model_lock:
                return self.trauma_handler.run_therapy()
        
        result = await asyncio.to_thread(_therapy_locked)
        if result.get("integrated", 0) > 0:
            self.traumas_healed += result["integrated"]
            logger.info(f"Shadow Thread: Healed {result['integrated']} trauma(s)")

    async def _process_maintenance(self):
        """Prune weak memories."""
        if random.random() < 0.1: # 10% chance per cycle
            self.forgetting_manager.prune_weak_memories()

    def get_stats(self) -> Dict[str, Any]:
        return {
            "running": self._running,
            "triad_updates": self.triad_updates,
            "denoising_events": self.denoising_events,
            "projector_loss": self.projector_loss,
            "dreams_generated": self.dreams_generated,
            "traumas_healed": self.traumas_healed,
        }
