"""
Plasticity Configuration

LoRA and TTT hyperparameters for the plasticity engine.
Scoped for 16GB M-series hardware constraints.
"""

import os
import math
from dataclasses import dataclass, field
from typing import List


@dataclass
class LoRAConfig:
    """
    Configuration for LoRA (Low-Rank Adaptation) training.
    
    Uses rsLoRA scaling: gamma = alpha / sqrt(r) for rank-stabilization.
    Scoped to 16GB M-series: rank limited to 8-16, sequential training/inference.
    """
    # LoRA hyperparameters
    rank: int = field(default_factory=lambda: int(os.getenv('NEURO_LORA_RANK', '8')))
    alpha: float = field(default_factory=lambda: float(os.getenv('NEURO_LORA_ALPHA', '16.0')))
    
    # Target modules for LoRA adaptation
    target_modules: List[str] = field(default_factory=lambda: ["q_proj", "v_proj"])
    
    # Training hyperparameters
    learning_rate: float = field(default_factory=lambda: float(os.getenv('NEURO_LORA_LR', '1e-5')))
    epochs_per_sleep: int = field(default_factory=lambda: int(os.getenv('NEURO_TRAIN_EPOCHS_PER_SLEEP', '1')))
    max_training_samples: int = field(default_factory=lambda: int(os.getenv('NEURO_MAX_TRAINING_SAMPLES', '50')))
    batch_size: int = 1  # Keep small for 16GB
    
    # Adapter storage
    adapter_path: str = field(default_factory=lambda: os.getenv('NEURO_ADAPTER_PATH', './data/adapters/active'))
    
    # rsLoRA: rank-stabilized scaling
    rs_lora: bool = True
    
    @property
    def scaling_factor(self) -> float:
        """
        Compute rsLoRA scaling factor: gamma = alpha / sqrt(r)
        From Section 4.3 of the spec.
        """
        if self.rs_lora:
            return self.alpha / math.sqrt(self.rank)
        return self.alpha / self.rank
    
    def __post_init__(self):
        """Validate configuration."""
        if self.rank < 1:
            raise ValueError(f"LoRA rank must be >= 1, got {self.rank}")
        if self.rank > 64:
            # Warn about memory constraints on 16GB
            import logging
            logging.getLogger(__name__).warning(
                f"LoRA rank {self.rank} may exceed 16GB memory. Recommended: r <= 16"
            )


@dataclass 
class TTTConfig:
    """
    Configuration for Test-Time Training (Fast Weights).
    
    Updates MLP down-projection during inference for immediate adaptation.
    Scoped to single layer to fit 16GB memory.
    """
    enabled: bool = field(default_factory=lambda: os.getenv('NEURO_TTT_ENABLED', 'true').lower() == 'true')
    
    # Target the last transformer layer's MLP
    target_layer_index: int = -1
    
    # Very small learning rate for stability
    ttt_lr: float = field(default_factory=lambda: float(os.getenv('NEURO_TTT_LR', '1e-6')))
    
    # Process in chunks (from spec Section 3.2)
    chunk_size: int = 1024
    
    # Limit updates per conversation to prevent drift
    max_updates_per_conversation: int = 10
    
    # Rollback TTT changes on new conversation
    rollback_on_new_conversation: bool = True
