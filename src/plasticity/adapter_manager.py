"""
Adapter Manager

Manages LoRA adapter lifecycle: save, load, swap, list.
Enables persona switching and continuous learning persistence.
"""

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, List, Optional

import mlx.core as mx

from src.plasticity.config import LoRAConfig

logger = logging.getLogger(__name__)


@dataclass
class AdapterInfo:
    """Information about a stored adapter."""
    name: str
    path: str
    created_at: float
    training_samples: int
    final_loss: float
    rank: int
    alpha: float


class AdapterManager:
    """
    Manages LoRA adapters for the plasticity engine.
    
    Handles:
    - Loading adapters on startup
    - Saving adapters after training
    - Swapping between different adapters (personas)
    - Listing available adapters
    """
    
    def __init__(self, model, config: LoRAConfig):
        """
        Args:
            model: The MLX language model
            config: LoRAConfig with adapter settings
        """
        self.model = model
        self.config = config
        self.current_adapter: Optional[str] = None
        
        # Ensure base adapter directory exists
        Path(self.config.adapter_path).parent.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"AdapterManager initialized, base path: {self.config.adapter_path}")
    
    def load_adapter(self, adapter_path: Optional[str] = None) -> bool:
        """
        Load a LoRA adapter into the model using mlx_lm.lora.load_adapters.

        Expects the adapter directory to contain:
        - ``adapters.safetensors`` — LoRA weight tensors
        - ``adapter_config.json``  — with ``num_layers``, ``lora_parameters``,
          and optionally ``fine_tune_type``
        
        Args:
            adapter_path: Path to adapter directory. If None, uses config default.
        
        Returns:
            True if adapter loaded successfully
        """
        path = adapter_path or self.config.adapter_path
        
        adapters_file = os.path.join(path, "adapters.safetensors")
        config_file = os.path.join(path, "adapter_config.json")
        
        if not os.path.exists(adapters_file):
            logger.info(f"No adapters.safetensors found at {path}")
            return False
        
        if not os.path.exists(config_file):
            logger.error(f"Missing adapter_config.json at {path}")
            return False
        
        try:
            from mlx_lm import lora as mlx_lora
            if hasattr(mlx_lora, "load_adapters"):
                mlx_lora.load_adapters(self.model, path)
            elif hasattr(mlx_lora, "load_lora"):
                mlx_lora.load_lora(self.model, path)
            else:
                logger.error("mlx_lm.lora has neither load_adapters nor load_lora")
                return False
            
            self.current_adapter = path
            logger.info(f"Loaded LoRA adapter from {path}")
            return True
                
        except Exception as e:
            logger.error(f"Error loading adapter from {path}: {e}")
            return False
    
    def save_adapter(self, 
                     adapter_path: Optional[str] = None,
                     metadata: Optional[Dict[str, Any]] = None) -> bool:
        """
        Save current LoRA adapter to disk in mlx_lm-compatible format.

        mlx_lm.lora.load_adapters() expects:
        - ``adapters.safetensors`` — the LoRA weight tensors
        - ``adapter_config.json`` — with ``num_layers``, ``lora_parameters``,
          and optionally ``fine_tune_type``
        
        Args:
            adapter_path: Destination path. If None, uses config default.
            metadata: Optional training metadata to store
        
        Returns:
            True if saved successfully
        """
        path = adapter_path or self.config.adapter_path
        Path(path).mkdir(parents=True, exist_ok=True)
        
        try:
            # Collect LoRA weights from the model
            lora_weights = {}
            
            # mlx_lm LoRA layers use lowercase lora_a / lora_b
            for name, module in self.model.named_modules():
                if hasattr(module, 'lora_a') and hasattr(module, 'lora_b'):
                    lora_weights[f"{name}.lora_a"] = module.lora_a
                    lora_weights[f"{name}.lora_b"] = module.lora_b
                elif hasattr(module, 'lora_A') and hasattr(module, 'lora_B'):
                    lora_weights[f"{name}.lora_A"] = module.lora_A
                    lora_weights[f"{name}.lora_B"] = module.lora_B
            
            if not lora_weights:
                # Fallback: trainable parameters (after freeze + LoRA these are
                # exactly the LoRA tensors)
                from mlx.utils import tree_flatten
                trainable = dict(tree_flatten(self.model.trainable_parameters()))
                if trainable:
                    lora_weights = trainable

            if not lora_weights:
                logger.warning("No LoRA weights found to save")
                return False

            # Save weights as adapters.safetensors (mlx_lm convention)
            weights_file = os.path.join(path, "adapters.safetensors")
            mx.save_safetensors(weights_file, lora_weights)
            
            # Save adapter_config.json in the format load_adapters expects
            config_data = {
                "num_layers": -1,  # all layers
                "lora_parameters": {
                    "rank": self.config.rank,
                    "scale": self.config.scaling_factor,
                    "dropout": 0.0,
                },
                "fine_tune_type": "lora",
            }
            config_path = os.path.join(path, "adapter_config.json")
            with open(config_path, 'w') as f:
                json.dump(config_data, f, indent=2)
            
            # Save metadata if provided
            self._save_metadata(path, metadata)
            
            self.current_adapter = path
            logger.info(f"Saved LoRA adapter to {path} ({len(lora_weights)} weights)")
            return True
            
        except Exception as e:
            logger.error(f"Error saving adapter to {path}: {e}")
            return False
    
    def _save_metadata(self, path: str, metadata: Optional[Dict[str, Any]]):
        """Save training metadata."""
        if metadata:
            import time
            metadata["saved_at"] = time.time()
            metadata_path = os.path.join(path, "training_metadata.json")
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
    
    def list_adapters(self, base_path: Optional[str] = None) -> List[AdapterInfo]:
        """
        List all available adapters.
        
        Args:
            base_path: Base directory to search. Defaults to parent of config path.
        
        Returns:
            List of AdapterInfo objects
        """
        if base_path is None:
            base_path = str(Path(self.config.adapter_path).parent)
        
        adapters = []
        
        try:
            for entry in os.listdir(base_path):
                adapter_dir = os.path.join(base_path, entry)
                if not os.path.isdir(adapter_dir):
                    continue
                
                # Check for adapter files
                has_adapter = (
                    os.path.exists(os.path.join(adapter_dir, "adapter.safetensors")) or
                    os.path.exists(os.path.join(adapter_dir, "adapters.safetensors"))
                )
                
                if not has_adapter:
                    continue
                
                # Load metadata
                config_path = os.path.join(adapter_dir, "adapter_config.json")
                metadata_path = os.path.join(adapter_dir, "training_metadata.json")
                
                config_data = {}
                metadata = {}
                
                if os.path.exists(config_path):
                    with open(config_path, 'r') as f:
                        config_data = json.load(f)
                
                if os.path.exists(metadata_path):
                    with open(metadata_path, 'r') as f:
                        metadata = json.load(f)
                
                adapters.append(AdapterInfo(
                    name=entry,
                    path=adapter_dir,
                    created_at=metadata.get("saved_at", 0.0),
                    training_samples=metadata.get("samples_trained", 0),
                    final_loss=metadata.get("final_loss", 0.0),
                    rank=config_data.get("rank", 0),
                    alpha=config_data.get("alpha", 0.0)
                ))
                
        except Exception as e:
            logger.error(f"Error listing adapters: {e}")
        
        return adapters
    
    def swap_adapter(self, adapter_name: str) -> bool:
        """
        Swap to a different adapter by name.
        
        Args:
            adapter_name: Name of the adapter (directory name under adapters/)
        
        Returns:
            True if swap successful
        """
        base_path = str(Path(self.config.adapter_path).parent)
        adapter_path = os.path.join(base_path, adapter_name)
        
        if not os.path.exists(adapter_path):
            logger.error(f"Adapter not found: {adapter_name}")
            return False
        
        return self.load_adapter(adapter_path)
    
    def get_current_adapter(self) -> Optional[str]:
        """Get the path of the currently loaded adapter."""
        return self.current_adapter
    
    def has_adapter(self) -> bool:
        """Check if an adapter is currently loaded."""
        return self.current_adapter is not None
