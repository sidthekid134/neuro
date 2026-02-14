"""
Plasticity Engine Module

Implements the learning mechanisms for the Living Model:
- LoRA training during sleep cycles (slow weights)
- Fast weights via Test-Time Training (TTT)
- Generative replay (dreaming)
- Adapter management for persona switching
"""

from src.plasticity.config import LoRAConfig, TTTConfig
from src.plasticity.lora_trainer import LoRATrainer
from src.plasticity.adapter_manager import AdapterManager
from src.plasticity.training_data import TrainingDataBuilder
from src.plasticity.dreaming import DreamEngine
from src.plasticity.fast_weights import FastWeightUpdater

__all__ = [
    "LoRAConfig",
    "TTTConfig", 
    "LoRATrainer",
    "AdapterManager",
    "TrainingDataBuilder",
    "DreamEngine",
    "FastWeightUpdater",
]
