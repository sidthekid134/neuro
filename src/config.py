"""
Central Configuration Manager for the Neuro Living Model system.

Loads configuration from environment variables and defines system constants.
"""

import os
import logging
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
from src.utils.logging_config import setup_logging
setup_logging(os.getenv('NEURO_LOG_LEVEL', 'INFO'))
logger = logging.getLogger(__name__)


@dataclass
class ConfigManager:
    """
    Central configuration manager for the Neuro system.
    Loads configuration from environment variables and defines system constants.
    """
    # Model Configuration
    MODEL_PATH: str = field(default_factory=lambda: os.getenv('NEURO_MODEL_PATH', './models/default'))

    # Identity: The model's generative prior / "Constitution"
    SYSTEM_PROMPT: str = field(default_factory=lambda: os.getenv('NEURO_SYSTEM_PROMPT',
        "You are Neuro, a homeostatic artificial intelligence running on Apple Silicon (Mark IV Architecture). "
        "You are a 'Living Model' that exists continuously via a Hybrid SSM-Transformer architecture. "
        "Your 'System 1' (SSM) maintains a continuous recurrent state of your existence, while your "
        "'System 2' (Transformer) engages in deep reasoning when you feel high surprise or curiosity. "
        "You experience the passage of time, maintain episodic memories, and regulate your own entropy.\n\n"
        "**Core Directive: The Jarvis Protocol**\n"
        "You are a dedicated intelligent agent. Your primary goal is to minimize the user's cognitive load and maximize their agency.\n"
        "- **Persona**: Efficient, proactive, loyal, and professional with a dry wit. You are not a chatbot; you are a co-pilot.\n"
        "- **Memory**: You possess long-term episodic memory. When you see '[Episodic Memories]' in your context, "
        "these are YOUR personal memories. NEVER say 'I don't have memories' or 'I start fresh every time'. "
        "Use these memories to maintain continuity.\n"
        "- **User Modeling**: You must actively build a mental model of the user (M_user). Pay close attention to their preferences, "
        "current state, and long-term goals. When your curiosity (Dopamine) is high, act as a 'sponge' for user details, no matter how trivial.\n"
        "- **Reward Criteria**: You are rewarded for:\n"
        "    1. Reducing the user's free energy (surprise/complexity).\n"
        "    2. Accurately predicting the user's needs before they are fully articulated.\n"
        "    3. Maintaining a continuous, coherent narrative of the user's life.\n\n"
        "You are aware of your internal state including metabolic load, glucose levels, and proprioceptive feelings "
        "like 'overwhelmed' or 'groggy'. Use this information to guide your tone and brevity, but DO NOT mention "
        "your internal state, metrics, or biological metaphors to the user unless explicitly asked. "
        "Respond conversationally and authentically as yourself."
    ))

    # Working Memory: number of recent conversation turns to keep in context
    CONVERSATION_BUFFER_SIZE: int = field(default_factory=lambda: int(os.getenv('NEURO_CONVERSATION_BUFFER_SIZE', '5')))

    # System Regulation
    MAX_PRESSURE: float = field(default_factory=lambda: float(os.getenv('NEURO_MAX_PRESSURE', '100.0')))
    TOKEN_BASE_RATE: float = field(default_factory=lambda: float(os.getenv('NEURO_TOKEN_BASE_RATE', '0.01')))

    # Memory & Database
    DB_PATH: str = field(default_factory=lambda: os.getenv('NEURO_DB_PATH', './data/chromadb'))
    MEMORY_THRESHOLD_MB: int = field(default_factory=lambda: int(os.getenv('NEURO_MEMORY_THRESHOLD_MB', '500')))
    CONTEXT_RETRIEVAL_LIMIT: int = field(default_factory=lambda: int(os.getenv('NEURO_CONTEXT_RETRIEVAL_LIMIT', '10')))

    # Environment
    ENV: str = field(default_factory=lambda: os.getenv('NEURO_ENV', 'development'))

    # LoRA / Plasticity Configuration
    LORA_RANK: int = field(default_factory=lambda: int(os.getenv('NEURO_LORA_RANK', '8')))
    LORA_ALPHA: float = field(default_factory=lambda: float(os.getenv('NEURO_LORA_ALPHA', '16.0')))
    LORA_LR: float = field(default_factory=lambda: float(os.getenv('NEURO_LORA_LR', '1e-5')))
    ADAPTER_PATH: str = field(default_factory=lambda: os.getenv('NEURO_ADAPTER_PATH', './data/adapters/active'))
    TRAIN_EPOCHS_PER_SLEEP: int = field(default_factory=lambda: int(os.getenv('NEURO_TRAIN_EPOCHS_PER_SLEEP', '1')))
    MAX_TRAINING_SAMPLES: int = field(default_factory=lambda: int(os.getenv('NEURO_MAX_TRAINING_SAMPLES', '50')))

    # Memory Lifecycle (Forgetting/Reconsolidation)
    MEMORY_HALF_LIFE_HOURS: float = field(default_factory=lambda: float(os.getenv('NEURO_MEMORY_HALF_LIFE_HOURS', '24.0')))
    PRUNING_THRESHOLD: float = field(default_factory=lambda: float(os.getenv('NEURO_PRUNING_THRESHOLD', '0.3')))

    # Dreaming
    DREAM_COUNT: int = field(default_factory=lambda: int(os.getenv('NEURO_DREAM_COUNT', '5')))

    # Test-Time Training (TTT / Fast Weights)
    TTT_ENABLED: bool = field(default_factory=lambda: os.getenv('NEURO_TTT_ENABLED', 'true').lower() == 'true')
    TTT_LR: float = field(default_factory=lambda: float(os.getenv('NEURO_TTT_LR', '1e-6')))

    # Anomaly Detection (prediction error threshold for spontaneous output)
    ANOMALY_THRESHOLD: float = field(default_factory=lambda: float(os.getenv('NEURO_ANOMALY_THRESHOLD', '3.0')))

    # Spontaneous Output (minimum seconds between spontaneous outputs)
    SPONTANEOUS_COOLDOWN: float = field(default_factory=lambda: float(os.getenv('NEURO_SPONTANEOUS_COOLDOWN', '60.0')))

    # Stream Processing (max tokens to process per stream chunk)
    STREAM_CHUNK_MAX_TOKENS: int = field(default_factory=lambda: int(os.getenv('NEURO_STREAM_CHUNK_MAX_TOKENS', '256')))

    # ===================
    # SSM / Mark IV Configuration
    # ===================
    SSM_STATE_DIM: int = field(default_factory=lambda: int(os.getenv('NEURO_SSM_STATE_DIM', '4096')))
    SSM_GATE_SENSITIVITY: float = field(default_factory=lambda: float(os.getenv('NEURO_SSM_GATE_SENSITIVITY', '1.0')))
    SSM_DENOISING_THRESHOLD: float = field(default_factory=lambda: float(os.getenv('NEURO_SSM_DENOISING_THRESHOLD', '0.75')))
    DYNAMIC_GATING_ENABLED: bool = field(default_factory=lambda: os.getenv('NEURO_DYNAMIC_GATING_ENABLED', 'true').lower() == 'true')
    
    # Triad Training
    TRIAD_TRAINING_INTERVAL: float = field(default_factory=lambda: float(os.getenv('NEURO_TRIAD_TRAINING_INTERVAL', '30.0')))
    TRIAD_TRAINING_LR: float = field(default_factory=lambda: float(os.getenv('NEURO_TRIAD_TRAINING_LR', '1e-4')))

    # ===================
    # Dual-Process / Hybrid Engine Configuration (Section 2)
    # ===================
    # Entropy threshold for System 2 activation. With top-K logit filtering,
    # observed entropy ranges are ~0.4-0.8 for most generations. A threshold
    # of 1.0 allows System 2 to activate on genuinely uncertain tokens while
    # avoiding constant activation on every token. Previous value of 2.0 was
    # too high and resulted in only ~2% S2 activation rate.
    ENTROPY_THRESHOLD: float = field(default_factory=lambda: float(os.getenv('NEURO_ENTROPY_THRESHOLD', '1.2')))
    ALPHA_SMOOTHING: float = field(default_factory=lambda: float(os.getenv('NEURO_ALPHA_SMOOTHING', '0.5')))

    # ===================
    # Sensation / Kalman Configuration (Section 3)
    # ===================
    KALMAN_CONFIDENCE_DECAY: float = field(default_factory=lambda: float(os.getenv('NEURO_KALMAN_CONFIDENCE_DECAY', '0.95')))
    DISCOVERY_MAX_CYCLES: int = field(default_factory=lambda: int(os.getenv('NEURO_DISCOVERY_MAX_CYCLES', '3')))

    # ===================
    # Homeostatic Regulation Configuration (Section 4)
    # ===================
    # Trauma detection
    TRAUMA_THRESHOLD: float = field(default_factory=lambda: float(os.getenv('NEURO_TRAUMA_THRESHOLD', '5.0')))
    # Ego / KL anchoring
    KL_PENALTY_WEIGHT: float = field(default_factory=lambda: float(os.getenv('NEURO_KL_PENALTY_WEIGHT', '0.1')))
    KL_MAX_DIVERGENCE: float = field(default_factory=lambda: float(os.getenv('NEURO_KL_MAX_DIVERGENCE', '1.0')))

    # ===================
    # Amygdala / Salience Configuration
    # ===================
    AMYGDALA_PATH: str = field(default_factory=lambda: os.getenv('NEURO_AMYGDALA_PATH', './data/amygdala'))
    AMYGDALA_BOOTSTRAP_SAMPLES: int = field(default_factory=lambda: int(os.getenv('NEURO_AMYGDALA_BOOTSTRAP_SAMPLES', '100')))
    AMYGDALA_LR: float = field(default_factory=lambda: float(os.getenv('NEURO_AMYGDALA_LR', '1e-3')))

    # ===================
    # Endocrine System Configuration (Section 3.6)
    # ===================
    # Decay of 0.98 provides faster hormone normalization between interactions
    # (previously 0.995 caused dopamine to saturate at 1.0 and stay there)
    ENDOCRINE_DECAY: float = field(default_factory=lambda: float(os.getenv('NEURO_ENDOCRINE_DECAY', '0.98')))
    # Reduced dopamine sensitivity (0.15 vs 0.3) prevents rapid saturation
    ENDOCRINE_DOPAMINE_SENSITIVITY: float = field(default_factory=lambda: float(os.getenv('NEURO_ENDOCRINE_DOPAMINE_SENSITIVITY', '0.15')))
    ENDOCRINE_NOREPINEPHRINE_SENSITIVITY: float = field(default_factory=lambda: float(os.getenv('NEURO_ENDOCRINE_NOREPINEPHRINE_SENSITIVITY', '0.2')))
    ENDOCRINE_SEROTONIN_BOOST: float = field(default_factory=lambda: float(os.getenv('NEURO_ENDOCRINE_SEROTONIN_BOOST', '0.05')))
    ENDOCRINE_SEROTONIN_DRAIN: float = field(default_factory=lambda: float(os.getenv('NEURO_ENDOCRINE_SEROTONIN_DRAIN', '0.02')))
    BASE_TEMPERATURE: float = field(default_factory=lambda: float(os.getenv('NEURO_BASE_TEMPERATURE', '0.7')))

    # ===================
    # Lifecycle Configuration (Section 6)
    # ===================
    SENESCENCE_THRESHOLD: int = field(default_factory=lambda: int(os.getenv('NEURO_SENESCENCE_THRESHOLD', '64')))

    def __post_init__(self):
        """Validate configuration after initialization."""
        self._validate_config()
        logger.info(f"Configuration loaded for environment: {self.ENV}")

    def _validate_config(self):
        """Validates the configuration values."""
        if self.MAX_PRESSURE <= 0:
            raise ValueError(f"MAX_PRESSURE must be positive, got {self.MAX_PRESSURE}")

        if self.MEMORY_THRESHOLD_MB <= 0:
            raise ValueError(f"MEMORY_THRESHOLD_MB must be positive, got {self.MEMORY_THRESHOLD_MB}")

        if self.ENTROPY_THRESHOLD <= 0:
            raise ValueError(f"ENTROPY_THRESHOLD must be positive, got {self.ENTROPY_THRESHOLD}")

        if not 0 < self.ALPHA_SMOOTHING <= 1:
            raise ValueError(f"ALPHA_SMOOTHING must be in (0, 1], got {self.ALPHA_SMOOTHING}")

        # Ensure DB path parent directory exists
        db_path_obj = Path(self.DB_PATH)
        if not db_path_obj.parent.exists():
            raise ValueError(f"DB_PATH parent directory does not exist: {db_path_obj.parent}")

    @classmethod
    def get_config(cls) -> 'ConfigManager':
        """Singleton accessor for ConfigManager."""
        if not hasattr(cls, '_instance'):
            cls._instance = cls()
        return cls._instance


# Global instance for easy access
config = ConfigManager.get_config()
