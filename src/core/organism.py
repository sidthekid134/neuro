"""
Organism - The Living System

The central nervous system that ties together all components into
a continuously perceiving, learning, and responding entity.

Implements the full Living Model Mark III architecture:
- Dual-Process cognitive stack (System 1 Habitual / System 2 Reflective)
- Gradient sensation (backprop as proprioception)
- Kalman Gain Damper (learning rate modulation)
- Epistemic curiosity (discovery loop)
- Shadow Thread (continuous background learning & replay)
- KL ego anchoring & Cognitive Immunology
- Orthogonal trauma handling (O-LoRA)
- Metabolic Budgeting (Virtual Glucose)
- Chrono-Architecture (Subjective Time)
- User State Modeling (Theory of Mind)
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

# Dual-Process
from src.dual_process.engine import DualProcessEngine, DualProcessResult
from src.dual_process.entropy_monitor import EntropyMonitor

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

# Core (Mark III additions)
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

from src.memory.config import MEMORABILITY_THRESHOLD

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
    The Living System - implements the full Dual-Process Homeostatic Architecture (Mark III).
    """

    def __init__(self):
        """Initialize the organism (subsystems created in start())."""
        self.config = ConfigManager.get_config()
        self.state = OrganismState()

        # Core components (initialized in start)
        self.neural_interface: Optional[NeuralInterface] = None
        self.dual_process_engine: Optional[DualProcessEngine] = None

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
        
        # Cognitive Modeling (Mark III)
        self.user_model: Optional[UserStateMatrix] = None
        self.chrono: Optional[ChronoPerception] = None

        # Conversation state
        self.conversation_history: List[Dict[str, str]] = []

        # Control
        self._stop_event = asyncio.Event()
        self._tasks: List[asyncio.Task] = []

        # Track background post-processing to prevent concurrent model access
        self._pending_post_process: Optional[asyncio.Task] = None

        # Serialize all model access across threads (MLX is not thread-safe)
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

        logger.info("Organism online - Living Model Mark III architecture active")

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

        # 1. Neural Interface (synchronous load in thread)
        mlx_config = MLXConfig(
            model_name=self.config.MODEL_PATH,
            system_prompt=self.config.SYSTEM_PROMPT,
        )
        self.neural_interface = await asyncio.to_thread(
            lambda: NeuralInterface(mlx_config)
        )

        # 2. Dual-Process Engine
        self.dual_process_engine = DualProcessEngine(
            model=self.neural_interface.model,
            tokenizer=self.neural_interface.tokenizer,
            entropy_threshold=self.config.ENTROPY_THRESHOLD,
            alpha_smoothing=self.config.ALPHA_SMOOTHING,
        )

        # 3. Memory System
        self.memory_integration = HippocampalIntegration(
            model=self.neural_interface.model,
            tokenizer=self.neural_interface.tokenizer,
            config=self.config,
        )

        # 4. Homeostatic Regulator
        homeo_config = HomeostasisConfig(
            base_rate=self.config.TOKEN_BASE_RATE,
            memory_limit_mb=float(self.config.MEMORY_THRESHOLD_MB),
        )
        self.regulator = HomeostaticRegulator(
            config=homeo_config,
            hippocampus=self.memory_integration.hippocampus,
            model=self.neural_interface.model,
        )

        # 5. Sensation Module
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

        # 6. Endocrine System (Global State Persistence - Section 3.6)
        self.endocrine = EndocrineSystem(
            decay=self.config.ENDOCRINE_DECAY,
            dopamine_sensitivity=self.config.ENDOCRINE_DOPAMINE_SENSITIVITY,
            # norepinephrine_sensitivity mapped to cortisol internally
            norepinephrine_sensitivity=self.config.ENDOCRINE_NOREPINEPHRINE_SENSITIVITY, 
            serotonin_boost=self.config.ENDOCRINE_SEROTONIN_BOOST,
            serotonin_drain=self.config.ENDOCRINE_SEROTONIN_DRAIN,
            base_temperature=self.config.BASE_TEMPERATURE,
            base_entropy_threshold=self.config.ENTROPY_THRESHOLD,
            base_kl_penalty=self.config.KL_PENALTY_WEIGHT,
        )

        # 7. Ego Anchor (Identity Preservation)
        self.ego_anchor = EgoAnchor(
            model=self.neural_interface.model,
            tokenizer=self.neural_interface.tokenizer,
            kl_penalty_weight=self.config.KL_PENALTY_WEIGHT,
            kl_max_divergence=self.config.KL_MAX_DIVERGENCE,
        )

        # 7. Trauma Handler
        self.trauma_handler = TraumaHandler(
            model=self.neural_interface.model,
            lora_rank=self.config.LORA_RANK,
        )
        
        # 8. Cognitive Models
        self.user_model = UserStateMatrix()
        self.chrono = ChronoPerception()

        # 9. Plasticity Engine
        await self._init_plasticity()

        logger.info("All subsystems initialized")

    async def _init_plasticity(self):
        """Initialize the plasticity engine (TTT + LoRA + Shadow Thread)."""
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
            interval_seconds=10.0,  # Configurable?
            model_lock=self._model_lock,
        )

        # Load existing adapter
        await self._run_with_model_lock(
            self.neural_interface.try_load_default_adapter,
            self.config.ADAPTER_PATH
        )

        # Re-check for LoRA targets
        if self.fast_weight_updater.is_quantized and not self.fast_weight_updater.has_lora_target:
            self.fast_weight_updater._find_lora_target()
            if self.fast_weight_updater.has_lora_target:
                self.fast_weight_updater.snapshot()

        logger.info("Plasticity engine initialized")

    async def await_post_processing(self):
        """
        Wait for any pending background post-processing to complete.
        """
        if self._pending_post_process is not None:
            try:
                await self._pending_post_process
            except Exception:
                pass  # Errors already logged inside _post_process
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
        # Wait for any pending post-processing from the previous call
        await self.await_post_processing()

        self.state.generating_response = True
        self.state.last_activity_time = time.time()

        # Update conversation history
        self.conversation_history.append({"role": "user", "content": user_input})
        
        # Allostatic Prediction (Proactive Resource Allocation)
        if self.regulator:
            self.regulator.predict_and_allocate(user_input)

        # Get memory context
        memory_context = self.memory_integration.get_memory_context(user_input)

        # Build system message
        system_content = self._build_system_message(memory_context)

        # Build messages
        messages = [{"role": "system", "content": system_content}]
        buffer_size = self.config.CONVERSATION_BUFFER_SIZE
        recent = self.conversation_history[-(buffer_size * 2):]

        # Filter to ensure only role/content are passed to LLM (strip UI metadata)
        clean_recent = [{"role": m["role"], "content": m["content"]} for m in recent]
        messages.extend(clean_recent)

        # === STEP 0: Apply Endocrine Modulation ===
        endocrine_temp = self.endocrine.temperature
        endocrine_entropy_thresh = self.endocrine.entropy_threshold
        endocrine_kl_penalty = self.endocrine.kl_penalty_weight

        self.dual_process_engine.set_entropy_threshold(endocrine_entropy_thresh)
        self.ego_anchor.set_kl_penalty_weight(endocrine_kl_penalty)

        # === STEP 1: Dual-Process Generation (only blocking step) ===
        dp_result: DualProcessResult = await self._run_with_model_lock(
            self.dual_process_engine.generate,
            messages,
            temperature=endocrine_temp,
        )
        response = dp_result.text

        self.state.generating_response = False

        # Build metadata — generation fields are filled now; post-processing
        # fields will be updated in-place by the background task.
        metadata = {
            "response": response,
            "tokens_generated": dp_result.tokens_generated,
            "avg_alpha": sum(dp_result.alphas) / len(dp_result.alphas) if dp_result.alphas else 0,
            "system2_activations": sum(1 for a in dp_result.system2_active if a),
            "avg_entropy": sum(dp_result.entropies) / len(dp_result.entropies) if dp_result.entropies else 0,
            # Placeholders — populated by _post_process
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

        # Append to conversation history immediately so the UI has the response
        self.conversation_history.append({
            "role": "assistant",
            "content": response,
            "metadata": metadata,
        })

        # Launch background post-processing (gradient, discovery, memory, etc.)
        self._pending_post_process = asyncio.create_task(
            self._post_process(
                user_input, response, dp_result, messages,
                metadata, on_post_process_complete,
            )
        )

        return metadata

    async def _post_process(
        self,
        user_input: str,
        response: str,
        dp_result: DualProcessResult,
        messages: List[Dict[str, str]],
        metadata: Dict[str, Any],
        callback=None,
    ):
        """
        Background post-processing pipeline.
        """
        try:
            # === STEP 2: Gradient Sensation ===
            gradient_topology = None
            if dp_result.tokens and len(dp_result.tokens) >= 2:
                prompt_tokens = self.neural_interface.tokenizer.encode(
                    self.neural_interface._format_prompt(messages)
                )
                all_tokens = prompt_tokens + dp_result.tokens
                input_ids = mx.array([all_tokens])
                target_ids = mx.array([all_tokens])

                gradient_topology = await self._run_with_model_lock(
                    self.gradient_sensor.sense,
                    input_ids,
                    target_ids,
                )

                thought = self.gradient_interpreter.interpret(gradient_topology)
                if thought:
                    self.dual_process_engine.system2.inject_thought(thought)

            if gradient_topology and gradient_topology.is_trauma_spike:
                self.trauma_handler.handle_fracture(
                    gradient_norm=gradient_topology.total_grad_norm,
                    spike_ratio=gradient_topology.total_grad_norm / self.gradient_sensor.running_grad_average,
                    deficit_type=gradient_topology.deficit_type,
                    grads={},
                )
                # Trauma replay will be handled by Shadow Thread sampling

            # === STEP 3: Kalman Gain + TTT ===
            kalman_signal = None
            if dp_result.entropies and dp_result.tokens:
                avg_error = sum(
                    -lp[t].item() for lp, t in zip(dp_result.logprobs, dp_result.tokens)
                    if lp is not None
                ) / len(dp_result.tokens) if dp_result.tokens else 0

                kalman_signal = self.kalman_damper.update(dp_result.entropies, avg_error)

                if kalman_signal.should_learn:
                    await self._run_with_model_lock(
                        self.fast_weight_updater.update,
                        dp_result.tokens,
                        dp_result.logprobs,
                        kalman_signal.kalman_gain,
                    )

            # === STEP 4: Discovery Loop (if high uncertainty) ===
            discovery_result = None
            if kalman_signal and kalman_signal.kalman_gain > 0.7 and not kalman_signal.is_noise:
                discovery_result = await self._run_with_model_lock(
                    self.discovery_loop.discover,
                    mx.array([dp_result.tokens]) if dp_result.tokens else mx.array([[0]]),
                    kalman_signal.error,
                    user_input,
                )

            # === STEP 4.5: Amygdala Salience Evaluation ===
            prompt_tokens = self.neural_interface.tokenizer.encode(
                self.neural_interface._format_prompt(messages)
            )
            all_tokens = prompt_tokens + dp_result.tokens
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

            # === STEP 4.7: Endocrine System Update (SNV) ===
            valence = derive_valence(
                kalman_error=kalman_signal.error if kalman_signal else 0.0,
                kalman_confidence=kalman_signal.confidence if kalman_signal else 0.5,
                kalman_gain=kalman_signal.kalman_gain if kalman_signal else 0.0,
                is_trauma=gradient_topology.is_trauma_spike if gradient_topology else False,
            )

            avg_entropy = (
                sum(dp_result.entropies) / len(dp_result.entropies)
                if dp_result.entropies else 0.0
            )

            gradient_pain = (
                gradient_topology.total_grad_norm / max(self.gradient_sensor.running_grad_average, 1e-6)
                if gradient_topology else 0.0
            )

            self.endocrine.update(
                salience=salience,
                valence=valence,
                gradient_pain=gradient_pain,
                avg_entropy=avg_entropy,
                is_trauma=gradient_topology.is_trauma_spike if gradient_topology else False,
            )
            
            # === STEP 4.8: Chrono & User Model Update ===
            if self.chrono:
                self.chrono.update(avg_entropy, self.endocrine.cortisol)
            
            if self.user_model:
                # Simplified signal extraction
                self.user_model.update({})
                
            # Calculate Dynamic Gating Threshold (Tau)
            tau = 1.0
            if self.user_model:
                fatigue = 1.0 - self.regulator.state.glucose # Low glucose = high fatigue
                tau = self.user_model.get_narrative_relevance_tau(
                    fatigue=fatigue,
                    curiosity=self.endocrine.dopamine,
                    trust=self.endocrine.oxytocin
                )

            # === STEP 5: Memory Consolidation ===
            _, episode_id, memorability = self.memory_integration.process_generation(
                input_text=user_input,
                generated_text=response,
                token_ids=dp_result.tokens,
                logprobs=dp_result.logprobs,
                salience=salience,
                gradient_deficit_magnitude=gradient_topology.deficit_magnitude if gradient_topology else 0.0,
                kalman_confidence=kalman_signal.confidence if kalman_signal else 0.5,
                dynamic_threshold_tau=tau,
                dopamine=self.endocrine.dopamine,
            )

            self.reward_signal.register_generation(episode_id)
            
            # === STEP 6: Homeostatic Update ===
            self.regulator.update_with_generation(
                token_ids=dp_result.tokens,
                logprobs=dp_result.logprobs,
                tokens_generated=dp_result.tokens_generated,
            )

            # Update metadata in-place (conversation history entry is updated too)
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

            if callback:
                await callback(metadata)

        except Exception as e:
            logger.error(f"Post-processing error: {e}", exc_info=True)

    async def _homeostasis_monitor(self):
        """Periodic check for homeostasis."""
        logger.info("Homeostasis monitor started")
        try:
            while not self._stop_event.is_set():
                # Metabolic checks handled by regulator/shadow thread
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
        # Route feedback through the endocrine system
        if self.endocrine:
            self.endocrine.apply_user_feedback(rating)
        if self.reward_signal:
            return self.reward_signal.apply_feedback(rating)
        return False

    def new_conversation(self):
        """Start a new conversation."""
        self.conversation_history.clear()
        if self.fast_weight_updater:
            self.fast_weight_updater.on_new_conversation()
        if self.dual_process_engine:
            self.dual_process_engine.entropy_monitor.reset()
            self.dual_process_engine.system2.clear_context_buffer()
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
            f"\n[Internal State: {status['status']} | "
            f"Glucose: {status['glucose']:.2f}]"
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
            "dual_process": self.dual_process_engine.get_stats() if self.dual_process_engine else {},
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
