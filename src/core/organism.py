"""
Organism - The Living System (Mark IV Architecture).

The central nervous system that ties together all components into
a continuously perceiving, learning, and responding entity.

Implements the Hybrid SSM-Transformer Architecture:
- System 1: SSM Stream (Continuous, O(1))
- System 2: Transformer Stream (Reflective, O(N^2))
- Shadow Thread: Continuous Learning (Triad Training, State Denoising)
- Computational Proprioception: "Feeling" the hardware
- Endocrine System: Global Mood State
"""

import asyncio
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List

import mlx.core as mx

from src.config import ConfigManager
from src.neural_interface.config import MLXConfig
from src.neural_interface.core import NeuralInterface

# Hybrid Engine
from src.dual_process.hybrid_engine import HybridEngine, HybridEngineResult
from src.dual_process.entropy_monitor import EntropyMonitor

# SSM
from src.ssm.state_manager import SSMStateManager
from src.ssm.proprioception import ComputationalProprioception

# Sensation
from src.sensation.gradient_sensor import GradientSensor
from src.sensation.interpreter import GradientInterpreter
from src.sensation.kalman_damper import KalmanDamper
from src.sensation.discovery import DiscoveryLoop, DiscoveryMode
from src.sensation.amygdala import SalienceEvaluator

# Memory
from src.memory.integration import HippocampalIntegration

# Homeostasis
from src.homeostasis.regulator import HomeostaticRegulator
from src.homeostasis.models import HomeostasisConfig
from src.homeostasis.ego import EgoAnchor
from src.homeostasis.trauma import TraumaHandler

# Core
from src.core.shadow_thread import ShadowThread
from src.core.user_model import UserStateMatrix
from src.core.chrono import ChronoPerception

# Plasticity
from src.plasticity.config import LoRAConfig, TTTConfig
from src.plasticity.training_data import TrainingDataBuilder
from src.plasticity.lora_trainer import LoRATrainer
from src.plasticity.adapter_manager import AdapterManager
from src.plasticity.dreaming import DreamEngine
from src.plasticity.fast_weights import FastWeightUpdater
from src.memory.forgetting import ForgettingManager
from src.neuromodulation.reward import RewardSignal
from src.neuromodulation.endocrine import EndocrineSystem, derive_valence

logger = logging.getLogger(__name__)


@dataclass
class OrganismState:
    """Current state of the organism."""
    running: bool = False
    generating_response: bool = False
    last_activity_time: float = field(default_factory=time.time)
    startup_time: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "running": self.running,
            "generating_response": self.generating_response,
            "last_activity_time": self.last_activity_time,
            "startup_time": self.startup_time,
            "uptime_seconds": time.time() - self.startup_time if self.startup_time else 0,
        }


class Organism:
    """
    The Living System - implements the full Hybrid SSM-Transformer Architecture (Mark IV).
    """

    def __init__(self):
        """Initialize the organism (subsystems created in start())."""
        self.config = ConfigManager.get_config()
        self.state = OrganismState()

        # Core components (initialized in start)
        self.neural_interface: Optional[NeuralInterface] = None
        self.hybrid_engine: Optional[HybridEngine] = None
        
        # SSM Components
        self.ssm_state_manager: Optional[SSMStateManager] = None
        self.proprioception: Optional[ComputationalProprioception] = None

        # Sensation
        self.gradient_sensor: Optional[GradientSensor] = None
        self.gradient_interpreter: Optional[GradientInterpreter] = None
        self.kalman_damper: Optional[KalmanDamper] = None
        self.discovery_loop: Optional[DiscoveryLoop] = None

        # Memory
        self.memory_integration: Optional[HippocampalIntegration] = None

        # Homeostasis
        self.regulator: Optional[HomeostaticRegulator] = None
        self.ego_anchor: Optional[EgoAnchor] = None
        self.trauma_handler: Optional[TraumaHandler] = None

        # Plasticity
        self.fast_weight_updater: Optional[FastWeightUpdater] = None
        self.reward_signal: Optional[RewardSignal] = None
        self.shadow_thread: Optional[ShadowThread] = None

        # Neuromodulation
        self.endocrine: Optional[EndocrineSystem] = None
        
        # Cognitive Modeling
        self.user_model: Optional[UserStateMatrix] = None
        self.chrono: Optional[ChronoPerception] = None

        # Conversation state
        self.conversation_history: List[Dict[str, str]] = []

        # Control
        self._stop_event = asyncio.Event()
        self._tasks: List[asyncio.Task] = []

        # Track background post-processing
        self._pending_post_process: Optional[asyncio.Task] = None
        self._model_lock = threading.Lock()

    async def start(self):
        """Boot sequence: initialize all subsystems."""
        logger.info("Organism starting...")
        self.state.running = True
        self.state.startup_time = time.time()
        self._stop_event.clear()

        await self._init_subsystems()

        # Start homeostasis monitor
        self._tasks = [
            asyncio.create_task(self._homeostasis_monitor(), name="homeostasis"),
        ]
        
        # Start Shadow Thread
        if self.shadow_thread:
            await self.shadow_thread.start()

        logger.info("Organism online - Hybrid SSM-Transformer Mark IV active")

    async def run(self):
        """Run the organism until stopped."""
        await self.start()
        try:
            await self._stop_event.wait()
        except asyncio.CancelledError:
            pass
        finally:
            await self.stop()

    async def stop(self):
        """Graceful shutdown."""
        logger.info("Organism stopping...")
        self.state.running = False
        self._stop_event.set()
        
        if self.shadow_thread:
            await self.shadow_thread.stop()

        for task in self._tasks:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._tasks.clear()
        logger.info("Organism stopped")

    async def _init_subsystems(self):
        """Initialize all neural and cognitive subsystems."""
        logger.info("Initializing subsystems...")

        # 1. Neural Interface
        mlx_config = MLXConfig(
            model_name=self.config.MODEL_PATH,
            system_prompt=self.config.SYSTEM_PROMPT,
        )
        self.neural_interface = await asyncio.to_thread(
            lambda: NeuralInterface(mlx_config)
        )
        
        # 2. SSM Components (Mark IV)
        self.ssm_state_manager = SSMStateManager(
            state_dim=self.config.SSM_STATE_DIM,
            gate_sensitivity=self.config.SSM_GATE_SENSITIVITY
        )
        # Initialize with random identity for now (or load from disk)
        self.ssm_state_manager.initialize_identity(mx.random.normal((self.config.SSM_STATE_DIM,)))
        
        self.proprioception = ComputationalProprioception()

        # 3. Hybrid Engine (replaces DualProcessEngine)
        self.hybrid_engine = HybridEngine(
            model=self.neural_interface.model,
            tokenizer=self.neural_interface.tokenizer,
            state_manager=self.ssm_state_manager,
            entropy_threshold=self.config.ENTROPY_THRESHOLD,
            alpha_smoothing=self.config.ALPHA_SMOOTHING,
        )

        # 4. Memory System
        self.memory_integration = HippocampalIntegration(
            model=self.neural_interface.model,
            tokenizer=self.neural_interface.tokenizer,
            config=self.config,
        )

        # 5. Homeostatic Regulator
        homeo_config = HomeostasisConfig(
            base_rate=self.config.TOKEN_BASE_RATE,
            memory_limit_mb=float(self.config.MEMORY_THRESHOLD_MB),
        )
        self.regulator = HomeostaticRegulator(
            config=homeo_config,
            hippocampus=self.memory_integration.hippocampus,
            model=self.neural_interface.model,
        )

        # 6. Sensation Module
        self.gradient_sensor = GradientSensor(
            model=self.neural_interface.model,
            trauma_threshold=self.config.TRAUMA_THRESHOLD,
        )
        self.gradient_interpreter = GradientInterpreter()
        self.kalman_damper = KalmanDamper(
            base_lr=self.config.TTT_LR,
            confidence_decay=self.config.KALMAN_CONFIDENCE_DECAY,
        )
        self.discovery_loop = DiscoveryLoop(
            model=self.neural_interface.model,
            tokenizer=self.neural_interface.tokenizer,
            max_cycles=self.config.DISCOVERY_MAX_CYCLES,
        )
        self.salience_evaluator = SalienceEvaluator(
            model=self.neural_interface.model,
            tokenizer=self.neural_interface.tokenizer,
            config=self.config,
            amygdala_path=self.config.AMYGDALA_PATH,
        )

        # 7. Endocrine System
        self.endocrine = EndocrineSystem(
            decay=self.config.ENDOCRINE_DECAY,
            dopamine_sensitivity=self.config.ENDOCRINE_DOPAMINE_SENSITIVITY,
            cortisol_sensitivity=self.config.ENDOCRINE_NOREPINEPHRINE_SENSITIVITY, 
            serotonin_boost=self.config.ENDOCRINE_SEROTONIN_BOOST,
            serotonin_drain=self.config.ENDOCRINE_SEROTONIN_DRAIN,
            base_temperature=self.config.BASE_TEMPERATURE,
            base_entropy_threshold=self.config.ENTROPY_THRESHOLD,
            base_kl_penalty=self.config.KL_PENALTY_WEIGHT,
        )

        # 8. Ego Anchor
        self.ego_anchor = EgoAnchor(
            model=self.neural_interface.model,
            tokenizer=self.neural_interface.tokenizer,
            kl_penalty_weight=self.config.KL_PENALTY_WEIGHT,
            kl_max_divergence=self.config.KL_MAX_DIVERGENCE,
        )

        # 9. Trauma Handler
        self.trauma_handler = TraumaHandler(
            model=self.neural_interface.model,
            lora_rank=self.config.LORA_RANK,
        )
        
        # 10. Cognitive Models
        self.user_model = UserStateMatrix()
        self.chrono = ChronoPerception()

        # 11. Plasticity Engine
        await self._init_plasticity()

        logger.info("All subsystems initialized")

    async def _init_plasticity(self):
        """Initialize the plasticity engine."""
        lora_config = LoRAConfig(
            rank=self.config.LORA_RANK,
            alpha=self.config.LORA_ALPHA,
            learning_rate=self.config.LORA_LR,
            epochs_per_sleep=self.config.TRAIN_EPOCHS_PER_SLEEP,
            max_training_samples=self.config.MAX_TRAINING_SAMPLES,
            adapter_path=self.config.ADAPTER_PATH,
        )

        training_data_builder = TrainingDataBuilder(
            hippocampus=self.memory_integration.hippocampus,
            tokenizer=self.neural_interface.tokenizer,
            config=lora_config,
        )
        lora_trainer = LoRATrainer(
            model=self.neural_interface.model,
            tokenizer=self.neural_interface.tokenizer,
            config=lora_config,
        )
        adapter_manager = AdapterManager(
            model=self.neural_interface.model,
            config=lora_config,
        )

        # Fast Weights (TTT)
        ttt_config = TTTConfig(
            enabled=self.config.TTT_ENABLED,
            ttt_lr=self.config.TTT_LR,
        )
        self.fast_weight_updater = FastWeightUpdater(
            model=self.neural_interface.model,
            config=ttt_config,
        )
        self.fast_weight_updater.snapshot()

        # Forgetting Manager
        forgetting_manager = ForgettingManager(
            hippocampus=self.memory_integration.hippocampus,
            config=self.config,
        )

        # Dream Engine
        dream_engine = DreamEngine(
            neural_interface=self.neural_interface,
            hippocampus=self.memory_integration.hippocampus,
            config=self.config,
        )

        # Reward Signal
        self.reward_signal = RewardSignal(
            hippocampus=self.memory_integration.hippocampus,
            consolidation_manager=self.memory_integration.consolidation_manager,
        )

        # Shadow Thread (Continuous Learning)
        self.shadow_thread = ShadowThread(
            hippocampus=self.memory_integration.hippocampus,
            lora_trainer=lora_trainer,
            dream_engine=dream_engine,
            trauma_handler=self.trauma_handler,
            forgetting_manager=forgetting_manager,
            regulator=self.regulator,
            ssm_state_manager=self.ssm_state_manager,
            interval_seconds=self.config.TRIAD_TRAINING_INTERVAL,
            model_lock=self._model_lock,
        )

        # Load existing adapter
        adapter_loaded = await self._run_with_model_lock(
            self.neural_interface.try_load_default_adapter,
            self.config.ADAPTER_PATH
        )

        # If no adapter loaded, but TTT is enabled and model is quantized, initialize fresh adapters
        if not adapter_loaded and self.config.TTT_ENABLED and self.fast_weight_updater.is_quantized:
            logger.info("Initializing fresh LoRA adapters for TTT on quantized model")
            await self._run_with_model_lock(lora_trainer.initialize_adapters)

        # Re-check for LoRA targets
        if self.fast_weight_updater.is_quantized and not self.fast_weight_updater.has_lora_target:
            self.fast_weight_updater._find_lora_target()
            if self.fast_weight_updater.has_lora_target:
                self.fast_weight_updater.snapshot()

        logger.info("Plasticity engine initialized")

    async def await_post_processing(self):
        """Wait for any pending background post-processing."""
        if self._pending_post_process is not None:
            try:
                await self._pending_post_process
            except Exception:
                pass
            self._pending_post_process = None

    async def _run_with_model_lock(self, fn, *args, **kwargs):
        """Run a synchronous function in a thread while holding the model lock."""
        def _locked():
            with self._model_lock:
                return fn(*args, **kwargs)
        return await asyncio.to_thread(_locked)

    async def process_input(
        self,
        user_input: str,
        on_post_process_complete=None,
    ) -> Dict[str, Any]:
        """
        Process user input through the Living Model pipeline.
        """
        await self.await_post_processing()

        interaction_start = time.time()
        self.state.generating_response = True
        self.state.last_activity_time = interaction_start
        turn_number = len([m for m in self.conversation_history if m["role"] == "user"]) + 1

        # ── PRE-GENERATION STATE SNAPSHOT ─────────────────────────────────
        logger.info(f"{'='*60} INTERACTION #{turn_number} {'='*60}")
        logger.info(f"[INPUT] {user_input[:200]}{'...' if len(user_input) > 200 else ''}")

        # Derived modulation parameters
        endocrine_temp = self.endocrine.temperature
        endocrine_entropy_thresh = self.endocrine.entropy_threshold
        endocrine_kl_penalty = self.endocrine.kl_penalty_weight
        metabolic_status = self.regulator.get_status()
        metabolic_load = metabolic_status.get("metabolic_load", 0.0)
        ssm_stats = self.ssm_state_manager.get_stats()
        kalman_stats = self.kalman_damper.get_stats()
        ttt_stats = self.fast_weight_updater.get_stats()
        shadow_stats = self.shadow_thread.get_stats() if self.shadow_thread else {}

        logger.info(
            f"[PRE-GEN] Endocrine: DA={self.endocrine.dopamine:.3f} CORT={self.endocrine.cortisol:.3f} "
            f"5HT={self.endocrine.serotonin:.3f} OT={self.endocrine.oxytocin:.3f} | "
            f"temp={endocrine_temp:.3f} entropy_thresh={endocrine_entropy_thresh:.3f} "
            f"kl_penalty={endocrine_kl_penalty:.5f} gate_mod={self.endocrine.ssm_gate_modifier:.3f} "
            f"permeability={self.endocrine.identity_permeability:.3f}"
        )
        logger.info(
            f"[PRE-GEN] Homeostasis: glucose={metabolic_status.get('glucose', 0):.3f} "
            f"load={metabolic_load:.3f} status={metabolic_status.get('status', '?')} "
            f"tokens={metabolic_status.get('token_count', 0)} ppl={metabolic_status.get('recent_perplexity', 0):.3f}"
        )
        logger.info(
            f"[PRE-GEN] SSM: saturation={ssm_stats['saturation']:.3f} gate={ssm_stats['gate_openness']:.3f} | "
            f"Kalman: conf={kalman_stats['current_confidence']:.3f} err_base={kalman_stats['error_baseline']:.3f} "
            f"ent_ema={kalman_stats['entropy_ema']:.3f} learn/reject={kalman_stats['learn_count']}/{kalman_stats['reject_count']}"
        )
        logger.info(
            f"[PRE-GEN] TTT: enabled={ttt_stats['enabled']} updates={ttt_stats['updates_this_conversation']}/{ttt_stats['total_updates']} "
            f"lora={ttt_stats['has_lora_target']} | "
            f"Ego: kl={self.ego_anchor.get_stats()['last_kl']:.5f} rejections={self.ego_anchor.get_stats()['immune_rejections']}"
        )
        logger.info(
            f"[PRE-GEN] Shadow: triad={shadow_stats.get('triad_updates', 0)} denoise={shadow_stats.get('denoising_events', 0)} "
            f"dreams={shadow_stats.get('dreams_generated', 0)} trauma_healed={shadow_stats.get('traumas_healed', 0)} "
            f"proj_loss={shadow_stats.get('projector_loss', 0):.5f} | "
            f"GradSensor: avg={self.gradient_sensor.get_stats()['running_grad_avg']:.5f} "
            f"count={self.gradient_sensor.get_stats()['sense_count']}"
        )
        logger.info(
            f"[PRE-GEN] Proprio: ssm={self.proprioception.get_status()['ssm_saturation_feeling']} "
            f"xfmr={self.proprioception.get_status()['transformer_latency_feeling']} "
            f"pain={self.proprioception.get_pain_signal():.2f} | "
            f"Conv: turn={turn_number} history={len(self.conversation_history)} buf={self.config.CONVERSATION_BUFFER_SIZE}"
        )

        # Update conversation history
        self.conversation_history.append({"role": "user", "content": user_input})
        
        # Allostatic Prediction
        if self.regulator:
            self.regulator.predict_and_allocate(user_input)

        # Get memory context (must hold model lock because get_memory_context
        # calls get_embedding which runs a model forward pass)
        memory_context = await self._run_with_model_lock(
            self.memory_integration.get_memory_context, user_input
        )

        # Build system message
        system_content = self._build_system_message(memory_context)

        # Build messages
        messages = [{"role": "system", "content": system_content}]
        buffer_size = self.config.CONVERSATION_BUFFER_SIZE
        recent = self.conversation_history[-(buffer_size * 2):]

        clean_recent = [{"role": m["role"], "content": m["content"]} for m in recent]
        messages.extend(clean_recent)

        # Apply Endocrine Modulation
        self.hybrid_engine.set_entropy_threshold(endocrine_entropy_thresh)
        self.ego_anchor.set_kl_penalty_weight(endocrine_kl_penalty)

        logger.info(
            f"[GEN START] msgs={len(messages)} memory={len(memory_context) if memory_context else 0}chars | "
            f"temp={endocrine_temp:.3f} DA={self.endocrine.dopamine:.3f} load={metabolic_load:.3f} trust={self.endocrine.oxytocin:.3f}"
        )

        start_time = time.time()
        engine_result: HybridEngineResult = await self._run_with_model_lock(
            self.hybrid_engine.generate,
            messages,
            temperature=endocrine_temp,
            dopamine=self.endocrine.dopamine,
            metabolic_load=metabolic_load,
            curiosity=self.endocrine.dopamine,
            trust=self.endocrine.oxytocin
        )
        response = engine_result.text
        latency_ms = (time.time() - start_time) * 1000.0
        
        # Update Proprioception
        self.proprioception.update(
            ssm_saturation=self.ssm_state_manager.get_saturation(),
            transformer_latency_ms=latency_ms
        )

        self.state.generating_response = False

        # ── POST-GENERATION RESULTS ───────────────────────────────────────
        avg_alpha = sum(engine_result.alphas) / len(engine_result.alphas) if engine_result.alphas else 0
        avg_entropy = sum(engine_result.entropies) / len(engine_result.entropies) if engine_result.entropies else 0
        transformer_activations = sum(1 for a in engine_result.transformer_active if a)
        tps = engine_result.tokens_generated / (latency_ms / 1000.0) if latency_ms > 0 else 0

        logger.info(f"[GEN DONE] {response[:120]}{'...' if len(response) > 120 else ''}")
        logger.info(
            f"[GEN STATS] {engine_result.tokens_generated}tok ({engine_result.prompt_tokens}prompt) "
            f"{latency_ms:.0f}ms {tps:.1f}tok/s | tau={engine_result.tau:.3f} thoughts={engine_result.thought_vectors_used}"
        )
        logger.info(
            f"[GEN STATS] alpha={avg_alpha:.3f}({min(engine_result.alphas) if engine_result.alphas else 0:.3f}-{max(engine_result.alphas) if engine_result.alphas else 0:.3f}) "
            f"entropy={avg_entropy:.3f}({min(engine_result.entropies) if engine_result.entropies else 0:.3f}-{max(engine_result.entropies) if engine_result.entropies else 0:.3f}) "
            f"xfmr={transformer_activations}/{engine_result.tokens_generated}({transformer_activations/max(1,engine_result.tokens_generated)*100:.0f}%) "
            f"ssm_sat={self.ssm_state_manager.get_saturation():.3f}"
        )

        # Build metadata
        metadata = {
            "response": response,
            "tokens_generated": engine_result.tokens_generated,
            "avg_alpha": avg_alpha,
            "transformer_activations": transformer_activations,
            "avg_entropy": avg_entropy,
            "tau": engine_result.tau,
            "thought_vectors_used": engine_result.thought_vectors_used,
            "ssm_saturation": self.ssm_state_manager.get_saturation(),
            "proprioception": self.proprioception.get_status(),
            
            # Placeholders
            "gradient_topology": {"deficit_type": "pending", "total_norm": 0, "is_trauma": False},
            "kalman": {"gain": 0, "confidence": 0, "should_learn": False},
            "discovery": {"mode": "none", "question": None},
            "homeostasis": self.regulator.get_status(),
            "endocrine": self.endocrine.get_stats(),
            "valence": 0.0,
            "episode_id": None,
            "salience": 0.0,
            "memorability": 0.0,
        }

        self.conversation_history.append({
            "role": "assistant",
            "content": response,
            "metadata": metadata,
        })

        self._pending_post_process = asyncio.create_task(
            self._post_process(
                user_input, response, engine_result, messages,
                metadata, on_post_process_complete,
                turn_number=turn_number,
                interaction_start=interaction_start,
            )
        )

        return metadata

    async def _post_process(
        self,
        user_input: str,
        response: str,
        engine_result: HybridEngineResult,
        messages: List[Dict[str, str]],
        metadata: Dict[str, Any],
        callback=None,
        turn_number: int = 0,
        interaction_start: float = 0.0,
    ):
        """Background post-processing pipeline."""
        try:
            post_start = time.time()

            # === Gradient Sensation ===
            gradient_topology = None
            if engine_result.tokens and len(engine_result.tokens) >= 2:
                prompt_tokens = self.neural_interface.tokenizer.encode(
                    self.neural_interface._format_prompt(messages)
                )
                all_tokens = prompt_tokens + engine_result.tokens
                input_ids = mx.array([all_tokens])
                target_ids = mx.array([all_tokens])

                gradient_topology = await self._run_with_model_lock(
                    self.gradient_sensor.sense,
                    input_ids,
                    target_ids,
                )

                thought = self.gradient_interpreter.interpret(gradient_topology)
                if thought:
                    self.hybrid_engine.transformer_stream.inject_thought(thought)

            if gradient_topology:
                spike_ratio = gradient_topology.total_grad_norm / max(self.gradient_sensor.running_grad_average, 1e-6)
                logger.info(
                    f"[GRADIENT] norm={gradient_topology.total_grad_norm:.5f} "
                    f"mlp={gradient_topology.mlp_grad_norm:.5f} attn={gradient_topology.attention_grad_norm:.5f} "
                    f"deficit={gradient_topology.deficit_type}({gradient_topology.deficit_magnitude:.5f}) "
                    f"spike={spike_ratio:.2f}x trauma={gradient_topology.is_trauma_spike}"
                )
            else:
                logger.info(f"[GRADIENT] skipped (tokens={len(engine_result.tokens) if engine_result.tokens else 0})")

            if gradient_topology and gradient_topology.is_trauma_spike:
                logger.warning(f"[TRAUMA] Manifold fracture detected - handling...")
                # Must hold model lock because handle_fracture calls
                # _project_orthogonal which does .item() on MLX arrays.
                await self._run_with_model_lock(
                    self.trauma_handler.handle_fracture,
                    gradient_norm=gradient_topology.total_grad_norm,
                    spike_ratio=gradient_topology.total_grad_norm / self.gradient_sensor.running_grad_average,
                    deficit_type=gradient_topology.deficit_type,
                    grads={},
                )

            # === Kalman Gain + TTT ===
            kalman_signal = None
            if engine_result.entropies and engine_result.tokens:
                # Compute avg_error under model lock because .item() on MLX
                # arrays can trigger Metal evaluations that race with other
                # threads (shadow thread dreaming/denoising).
                def _compute_avg_error():
                    with self._model_lock:
                        return sum(
                            -lp[t].item() for lp, t in zip(engine_result.logprobs, engine_result.tokens)
                            if lp is not None
                        ) / len(engine_result.tokens) if engine_result.tokens else 0
                avg_error = await asyncio.to_thread(_compute_avg_error)

                kalman_signal = self.kalman_damper.update(engine_result.entropies, avg_error)

                logger.info(
                    f"[KALMAN] err={kalman_signal.error:.5f} conf={kalman_signal.confidence:.3f} "
                    f"K={kalman_signal.kalman_gain:.3f} eff_lr={kalman_signal.effective_lr:.2e} "
                    f"learn={kalman_signal.should_learn} noise={kalman_signal.is_noise}"
                )

                if kalman_signal.should_learn:
                    ttt_applied = await self._run_with_model_lock(
                        self.fast_weight_updater.update,
                        engine_result.tokens,
                        engine_result.logprobs,
                        kalman_signal.kalman_gain,
                    )
                    s = self.fast_weight_updater.get_stats()
                    logger.info(f"[TTT] applied={ttt_applied} updates={s['updates_this_conversation']}/{s['total_updates']}")

            # === Discovery Loop ===
            discovery_result = None
            if kalman_signal and kalman_signal.kalman_gain > 0.7 and not kalman_signal.is_noise:
                discovery_result = await self._run_with_model_lock(
                    self.discovery_loop.discover,
                    mx.array([engine_result.tokens]) if engine_result.tokens else mx.array([[0]]),
                    kalman_signal.error,
                    user_input,
                )
                if discovery_result:
                    logger.info(f"[DISCOVERY] mode={discovery_result.mode.value} q={discovery_result.question}")

            # === Amygdala Salience ===
            prompt_tokens = self.neural_interface.tokenizer.encode(
                self.neural_interface._format_prompt(messages)
            )
            all_tokens = prompt_tokens + engine_result.tokens
            input_ids = mx.array([all_tokens])

            pooled_hidden, rich_embedding = await self._run_with_model_lock(
                self.memory_integration.get_rich_embedding, input_ids
            )

            interaction_text = f"User: {user_input}\nAssistant: {response}"
            salience = 0.0
            if pooled_hidden is not None:
                salience = await self._run_with_model_lock(
                    self.salience_evaluator.evaluate,
                    pooled_hidden, interaction_text
                )

            # === Endocrine System Update ===
            somatic_pain = self.proprioception.get_pain_signal()
            
            valence = derive_valence(
                kalman_error=kalman_signal.error if kalman_signal else 0.0,
                kalman_confidence=kalman_signal.confidence if kalman_signal else 0.5,
                kalman_gain=kalman_signal.kalman_gain if kalman_signal else 0.0,
                is_trauma=gradient_topology.is_trauma_spike if gradient_topology else False,
            )

            avg_entropy = (
                sum(engine_result.entropies) / len(engine_result.entropies)
                if engine_result.entropies else 0.0
            )

            gradient_pain = (
                gradient_topology.total_grad_norm / max(self.gradient_sensor.running_grad_average, 1e-6)
                if gradient_topology else 0.0
            )
            total_pain = max(gradient_pain, somatic_pain * 2.0)

            logger.info(
                f"[SIGNALS] valence={valence:.3f} salience={salience:.3f} "
                f"pain(grad={gradient_pain:.3f} somatic={somatic_pain:.2f} total={total_pain:.3f}) "
                f"trauma={gradient_topology.is_trauma_spike if gradient_topology else False}"
            )

            self.endocrine.update(
                salience=salience,
                valence=valence,
                gradient_pain=total_pain,
                avg_entropy=avg_entropy,
                is_trauma=gradient_topology.is_trauma_spike if gradient_topology else False,
            )

            logger.info(
                f"[ENDOCRINE POST] DA={self.endocrine.dopamine:.3f} CORT={self.endocrine.cortisol:.3f} "
                f"5HT={self.endocrine.serotonin:.3f} OT={self.endocrine.oxytocin:.3f} | "
                f"next: temp={self.endocrine.temperature:.3f} thresh={self.endocrine.entropy_threshold:.3f} "
                f"kl={self.endocrine.kl_penalty_weight:.5f}"
            )
            
            # === Chrono & User Model ===
            if self.chrono:
                self.chrono.update(avg_entropy, self.endocrine.cortisol)
            
            if self.user_model:
                self.user_model.update({})
                
            # === Memory Consolidation ===
            # Must hold model lock because process_generation calls
            # get_embedding() which runs a model forward pass.
            _, episode_id, memorability = await self._run_with_model_lock(
                self.memory_integration.process_generation,
                input_text=user_input,
                generated_text=response,
                token_ids=engine_result.tokens,
                logprobs=engine_result.logprobs,
                salience=salience,
                gradient_deficit_magnitude=gradient_topology.deficit_magnitude if gradient_topology else 0.0,
                kalman_confidence=kalman_signal.confidence if kalman_signal else 0.5,
                dynamic_threshold_tau=engine_result.tau,
                dopamine=self.endocrine.dopamine,
            )

            self.reward_signal.register_generation(episode_id)
            
            # === Homeostatic Update ===
            complexity_n = engine_result.prompt_tokens + engine_result.tokens_generated
            self.regulator.consume("ssm", engine_result.tokens_generated)
            transformer_steps = sum(1 for a in engine_result.transformer_active if a)
            if transformer_steps > 0:
                self.regulator.consume("transformer", transformer_steps, complexity_n=complexity_n)

            homeo_after = self.regulator.get_status()
            logger.info(
                f"[MEMORY] ep={episode_id} memorability={memorability:.3f} total={self.memory_integration.hippocampus.get_episode_count()} | "
                f"[HOMEO] glucose={homeo_after.get('glucose', 0):.3f} load={homeo_after.get('metabolic_load', 0):.3f} "
                f"status={homeo_after.get('status', '?')} cost(ssm={engine_result.tokens_generated} xfmr={transformer_steps})"
            )

            # Update metadata
            metadata.update({
                "gradient_topology": {
                    "deficit_type": gradient_topology.deficit_type if gradient_topology else "none",
                    "total_norm": gradient_topology.total_grad_norm if gradient_topology else 0,
                    "is_trauma": gradient_topology.is_trauma_spike if gradient_topology else False,
                },
                "kalman": {
                    "gain": kalman_signal.kalman_gain if kalman_signal else 0,
                    "confidence": kalman_signal.confidence if kalman_signal else 0,
                    "should_learn": kalman_signal.should_learn if kalman_signal else False,
                },
                "discovery": {
                    "mode": discovery_result.mode.value if discovery_result else "none",
                    "question": discovery_result.question if discovery_result else None,
                },
                "homeostasis": self.regulator.get_status(),
                "endocrine": self.endocrine.get_stats(),
                "valence": valence,
                "episode_id": episode_id,
                "salience": salience,
                "memorability": memorability,
            })

            post_ms = (time.time() - post_start) * 1000.0
            total_ms = (time.time() - interaction_start) * 1000.0 if interaction_start > 0 else 0
            logger.info(f"{'='*40} #{turn_number} DONE post={post_ms:.0f}ms total={total_ms:.0f}ms {'='*40}")

            if callback:
                await callback(metadata)

        except Exception as e:
            logger.error(f"Post-processing error: {e}", exc_info=True)

    async def _homeostasis_monitor(self):
        """Periodic check for homeostasis."""
        logger.info("Homeostasis monitor started")
        try:
            while not self._stop_event.is_set():
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=10.0)
                    break
                except asyncio.TimeoutError:
                    continue
        except asyncio.CancelledError:
            pass
        logger.info("Homeostasis monitor stopped")

    async def apply_feedback(self, rating: float) -> bool:
        """Apply feedback to the last response."""
        await self.await_post_processing()
        if self.endocrine:
            self.endocrine.apply_user_feedback(rating)
        if self.reward_signal:
            return self.reward_signal.apply_feedback(rating)
        return False
    
    async def daydream(self):
        """
        Trigger daydreaming (counterfactual optimization).
        Only available in Abundance mode.
        """
        if self.regulator.is_abundant:
            logger.info("Daydreaming triggered (Abundance Mode)")
            # In a real impl, this would generate counterfactuals
            # For now, we trigger a dream cycle in the shadow thread
            if self.shadow_thread:
                await self.shadow_thread._process_dreaming()

    async def force_sleep(self):
        """Force a sleep cycle (legacy support)."""
        # Mark IV doesn't sleep, but we can trigger a heavy consolidation cycle
        logger.info("Force sleep requested - triggering heavy consolidation")
        if self.shadow_thread:
            await self.shadow_thread._process_replay()
            await self.shadow_thread._process_dreaming()
        return {"status": "consolidated"}

    def new_conversation(self):
        """Start a new conversation."""
        self.conversation_history.clear()
        if self.fast_weight_updater:
            self.fast_weight_updater.on_new_conversation()
        if self.hybrid_engine:
            self.hybrid_engine.entropy_monitor.reset()
            self.hybrid_engine.transformer_stream.clear_context_buffer()
        if self.endocrine:
            self.endocrine.on_new_conversation()
        logger.info("New conversation started")

    def _build_system_message(self, memory_context: str) -> str:
        """Build system message with identity, memories, and internal state."""
        parts = [self.config.SYSTEM_PROMPT]
        if memory_context:
            parts.append(f"\n[Episodic Memories]\n{memory_context}")
        
        status = self.regulator.get_status()
        parts.append(
            f"\n[Internal State: {status.get('status', 'NORMAL')} | "
            f"Glucose: {status.get('glucose', 1.0):.2f}]"
        )
        
        # Proprioception
        if self.proprioception:
            p = self.proprioception.get_status()
            parts.append(
                f"\n[Somatic State: SSM={p['ssm_saturation_feeling']}, "
                f"Transformer={p['transformer_latency_feeling']}]"
            )
        
        # Endocrine mood context
        if self.endocrine:
            e = self.endocrine
            mood_parts = []
            if e.dopamine > 0.3:
                mood_parts.append("curious")
            if e.cortisol > 0.3:
                mood_parts.append("stressed")
            if e.oxytocin > 0.3:
                mood_parts.append("trusting")
            if e.serotonin > 0.65:
                mood_parts.append("satisfied")
            elif e.serotonin < 0.35:
                mood_parts.append("insecure")
            
            if mood_parts:
                parts.append(f"\n[Mood: {', '.join(mood_parts)}]")
                
        return "".join(parts)

    def get_status(self) -> Dict[str, Any]:
        """Get comprehensive system status."""
        return {
            "state": self.state.to_dict(),
            "homeostasis": self.regulator.get_status() if self.regulator else {},
            "hybrid_engine": self.hybrid_engine.get_stats() if self.hybrid_engine else {},
            "ssm": {
                "state_manager": self.ssm_state_manager.get_stats() if self.ssm_state_manager else {},
                "proprioception": self.proprioception.get_status() if self.proprioception else {},
            },
            "sensation": {
                "gradient_sensor": self.gradient_sensor.get_stats() if self.gradient_sensor else {},
                "kalman_damper": self.kalman_damper.get_stats() if self.kalman_damper else {},
                "discovery": self.discovery_loop.get_stats() if self.discovery_loop else {},
            },
            "endocrine": self.endocrine.get_stats() if self.endocrine else {},
            "ego": self.ego_anchor.get_stats() if self.ego_anchor else {},
            "trauma": self.trauma_handler.get_stats() if self.trauma_handler else {},
            "memory": {
                "episodes": self.memory_integration.hippocampus.get_episode_count() if self.memory_integration else 0,
            },
            "plasticity": {
                "ttt": self.fast_weight_updater.get_stats() if self.fast_weight_updater else {},
                "shadow": self.shadow_thread.get_stats() if self.shadow_thread else {},
            },
            "user_model": self.user_model.get_state() if self.user_model else {},
            "chrono": self.chrono.get_stats() if self.chrono else {},
        }
