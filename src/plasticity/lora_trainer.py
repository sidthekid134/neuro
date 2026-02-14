"""
LoRA Trainer

Implements LoRA fine-tuning for the plasticity engine.
Uses mlx_lm's LoRA capabilities for efficient on-device training.
"""

import json
import logging
import os
import time
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, Optional, List

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

from src.plasticity.config import LoRAConfig

logger = logging.getLogger(__name__)


@dataclass
class TrainingResult:
    """Results from a LoRA training run."""
    success: bool
    epochs_completed: int
    samples_trained: int
    final_loss: float
    duration_seconds: float
    adapter_path: Optional[str] = None
    error: Optional[str] = None


class LoRATrainer:
    """
    LoRA fine-tuning trainer for episodic memory consolidation.
    
    Implements the "slow weights" learning mechanism from the spec.
    Training happens during sleep cycles on high-surprise episodes.
    """
    
    def __init__(self, model, tokenizer, config: LoRAConfig):
        """
        Args:
            model: The MLX language model
            tokenizer: Model tokenizer
            config: LoRAConfig with training parameters
        """
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self._stop_flag = threading.Event()
        
        # Ensure adapter directory exists
        Path(self.config.adapter_path).mkdir(parents=True, exist_ok=True)
        
        logger.info(f"LoRATrainer initialized with rank={config.rank}, "
                   f"alpha={config.alpha}, scaling={config.scaling_factor:.4f}")
    
    def _load_training_data(self, data_path: str) -> List[Dict[str, Any]]:
        """Load training examples from JSONL file."""
        examples = []
        try:
            with open(data_path, 'r') as f:
                for line in f:
                    if line.strip():
                        examples.append(json.loads(line))
            return examples
        except Exception as e:
            logger.error(f"Error loading training data: {e}")
            return []
    
    def _tokenize_example(self, example: Dict[str, Any]) -> Optional[Dict[str, mx.array]]:
        """Tokenize a training example."""
        text = example.get("text", "")
        if not text:
            return None
        
        try:
            tokens = self.tokenizer.encode(text)
            if len(tokens) < 2:
                return None
            
            # Create input/target pairs (shifted by 1)
            input_ids = mx.array(tokens[:-1])
            labels = mx.array(tokens[1:])
            
            return {"input_ids": input_ids, "labels": labels}
        except Exception as e:
            logger.debug(f"Error tokenizing example: {e}")
            return None
    
    def _compute_loss(self, 
                      model, 
                      input_ids: mx.array, 
                      labels: mx.array) -> mx.array:
        """
        Compute cross-entropy loss for training.
        """
        # Forward pass
        logits = model(input_ids[None, :])  # Add batch dimension
        
        # Reshape for loss computation
        logits = logits.reshape(-1, logits.shape[-1])
        labels = labels.reshape(-1)
        
        # Cross-entropy loss
        loss = nn.losses.cross_entropy(logits, labels, reduction='mean')
        
        return loss
    
    def initialize_adapters(self) -> bool:
        """
        Public method to initialize LoRA adapters on the model.
        Useful for initializing TTT on a fresh model.
        """
        return self._apply_lora_to_model()

    def _apply_lora_to_model(self):
        """
        Apply LoRA adapters to target modules.
        
        This wraps the target linear layers with LoRA decomposition:
        W' = W + (alpha/sqrt(r)) * B @ A
        
        The correct mlx_lm workflow:
        1. Freeze the entire model (backbone weights become non-trainable)
        2. Apply LoRA via linear_to_lora_layers (LoRA params are born unfrozen)
        3. nn.value_and_grad only differentiates unfrozen (LoRA) params
        """
        try:
            from mlx_lm.tuner.utils import linear_to_lora_layers
            
            # Step 1: Freeze ALL model params so only LoRA params will be trainable
            self.model.freeze()
            
            # Step 2: Apply LoRA.
            # Pass keys=None to let mlx_lm auto-detect which linear layers to
            # wrap. The previous approach passed short names like {'q_proj', 'v_proj'}
            # but mlx_lm expects full dotted paths like 'self_attn.q_proj'. With
            # short names, `k in keys` never matched and LoRA was silently never
            # applied. Auto-detection correctly handles all model structures.
            linear_to_lora_layers(
                self.model,
                num_layers=-1,  # all layers
                config={
                    "rank": self.config.rank,
                    "dropout": 0.0,
                    "scale": self.config.scaling_factor,
                },
                use_dora=False
            )
            
            # Log trainable vs total params
            from mlx.utils import tree_flatten
            total_params = sum(v.size for _, v in tree_flatten(self.model.parameters()))
            trainable_params = sum(
                v.size for _, v in tree_flatten(self.model.trainable_parameters())
            )
            logger.info(
                f"Applied LoRA: {trainable_params:,} trainable params "
                f"out of {total_params:,} total ({100 * trainable_params / total_params:.2f}%)"
            )
            return True
            
        except (ImportError, AttributeError) as e:
            logger.warning(f"mlx_lm.tuner.utils not available ({e}), using manual LoRA application")
            return self._apply_lora_manual()
        except Exception as e:
            logger.error(f"Error applying LoRA: {e}", exc_info=True)
            return False
    
    def _apply_lora_manual(self) -> bool:
        """
        Manual LoRA application as fallback.
        Wraps target linear layers with low-rank decomposition.
        """
        try:
            # Get the underlying model (handle different model structures)
            base_model = getattr(self.model, 'model', self.model)
            layers = getattr(base_model, 'layers', [])
            
            lora_applied = 0
            for layer_idx, layer in enumerate(layers):
                # Find attention module
                attn = getattr(layer, 'self_attn', getattr(layer, 'attention', None))
                if attn is None:
                    continue
                
                for target in self.config.target_modules:
                    if hasattr(attn, target):
                        original = getattr(attn, target)
                        if isinstance(original, nn.Linear):
                            # Create LoRA wrapper
                            lora_layer = LoRALinear(
                                original,
                                rank=self.config.rank,
                                alpha=self.config.alpha,
                                scaling=self.config.scaling_factor
                            )
                            setattr(attn, target, lora_layer)
                            lora_applied += 1
            
            if lora_applied > 0:
                logger.info(f"Manually applied LoRA to {lora_applied} layers")
                return True
            else:
                logger.warning("No layers found for LoRA application")
                return False
                
        except Exception as e:
            logger.error(f"Manual LoRA application failed: {e}")
            return False
    
    def _get_trainable_params(self) -> List[mx.array]:
        """Get only the LoRA parameters for training."""
        trainable = []
        
        def collect_lora_params(module, prefix=""):
            for name, child in module.named_modules():
                # Check for custom LoRALinear
                if isinstance(child, LoRALinear):
                    trainable.extend([child.lora_A, child.lora_B])
                # Check for mlx_lm LoRALinear (lowercase attributes)
                elif hasattr(child, 'lora_a') and hasattr(child, 'lora_b'):
                    trainable.append(child.lora_a)
                    trainable.append(child.lora_b)
                # Check for generic LoRA attributes (uppercase)
                elif hasattr(child, 'lora_A') and hasattr(child, 'lora_B'):
                    trainable.append(child.lora_A)
                    trainable.append(child.lora_B)
        
        collect_lora_params(self.model)
        return trainable
    
    def train(self, 
              data_path: str,
              stop_flag: Optional[threading.Event] = None) -> TrainingResult:
        """
        Run LoRA fine-tuning on the provided training data.
        
        Args:
            data_path: Path to JSONL training file
            stop_flag: Optional event to interrupt training (for micro-naps)
        
        Returns:
            TrainingResult with training metrics
        """
        start_time = time.time()
        
        # Load training data
        examples = self._load_training_data(data_path)
        if not examples:
            return TrainingResult(
                success=False,
                epochs_completed=0,
                samples_trained=0,
                final_loss=0.0,
                duration_seconds=0.0,
                error="No training data available"
            )
        
        logger.info(f"Starting LoRA training with {len(examples)} examples, "
                   f"{self.config.epochs_per_sleep} epochs")
        
        # Apply LoRA if not already applied
        if not self._apply_lora_to_model():
            return TrainingResult(
                success=False,
                epochs_completed=0,
                samples_trained=0,
                final_loss=0.0,
                duration_seconds=time.time() - start_time,
                error="Failed to apply LoRA to model"
            )
        
        # Set up optimizer — nn.value_and_grad will only differentiate
        # unfrozen (LoRA) parameters since we froze the model before applying LoRA.
        optimizer = optim.Adam(learning_rate=self.config.learning_rate)
        
        # Training loop
        total_loss = 0.0
        samples_trained = 0
        epochs_completed = 0
        nan_count = 0
        
        try:
            for epoch in range(self.config.epochs_per_sleep):
                if stop_flag and stop_flag.is_set():
                    logger.info("Training interrupted by stop flag")
                    break
                
                epoch_loss = 0.0
                epoch_samples = 0
                
                for example in examples:
                    if stop_flag and stop_flag.is_set():
                        break
                    
                    tokenized = self._tokenize_example(example)
                    if tokenized is None:
                        continue
                    
                    # Forward and backward pass
                    # nn.value_and_grad only differentiates unfrozen (LoRA) params,
                    # avoiding both non-array attributes and frozen backbone weights.
                    def loss_fn(model, x_ids, t_ids):
                        return self._compute_loss(model, x_ids, t_ids)
                    
                    loss_and_grad_fn = nn.value_and_grad(self.model, loss_fn)
                    loss, grads = loss_and_grad_fn(
                        self.model,
                        tokenized["input_ids"],
                        tokenized["labels"],
                    )
                    
                    # Guard against NaN loss — skip this sample rather than
                    # corrupting model weights with NaN gradients
                    loss_val = loss.item()
                    if loss_val != loss_val:  # NaN check (NaN != NaN)
                        nan_count += 1
                        logger.warning(f"NaN loss detected on sample {samples_trained + 1}, "
                                      f"skipping gradient update (NaN count: {nan_count})")
                        continue
                    
                    # Update parameters (only unfrozen LoRA weights are modified)
                    optimizer.update(self.model, grads)
                    mx.eval(self.model.parameters())
                    
                    epoch_loss += loss_val
                    epoch_samples += 1
                    samples_trained += 1
                
                if epoch_samples > 0:
                    avg_loss = epoch_loss / epoch_samples
                    total_loss = avg_loss
                    logger.info(f"Epoch {epoch + 1}/{self.config.epochs_per_sleep}: "
                               f"loss={avg_loss:.4f}, samples={epoch_samples}")
                
                epochs_completed += 1
            
            # Save adapter after training
            adapter_path = self._save_adapter()
            
            return TrainingResult(
                success=True,
                epochs_completed=epochs_completed,
                samples_trained=samples_trained,
                final_loss=total_loss,
                duration_seconds=time.time() - start_time,
                adapter_path=adapter_path
            )
            
        except Exception as e:
            logger.error(f"Training error: {e}", exc_info=True)
            return TrainingResult(
                success=False,
                epochs_completed=epochs_completed,
                samples_trained=samples_trained,
                final_loss=total_loss,
                duration_seconds=time.time() - start_time,
                error=str(e)
            )
    
    def remove_lora(self):
        """
        Remove LoRA layers and restore the model to its pre-training state.

        Critical detail: ``mlx_lm.load()`` returns a model where
        ``QuantizedLinear`` / ``QuantizedEmbedding`` modules self-freeze
        their uint weight parameters so they never appear in
        ``trainable_parameters()``.  A blanket ``model.unfreeze()`` after
        training destroys that invariant — 197 quantized uint32 weights
        become "trainable", and subsequent ``nn.value_and_grad`` calls
        crash with ``QuantizedMatmul::vjp``.

        The fix: after unfreezing, walk the module tree and re-freeze
        every ``QuantizedLinear`` and ``QuantizedEmbedding`` so only the
        original float parameters (layer-norms, etc.) remain trainable.
        """
        try:
            from mlx_lm.tuner.utils import remove_lora_layers
            remove_lora_layers(self.model)
            self.model.unfreeze()
            self._refreeze_quantized_layers()
            logger.info("LoRA layers removed and model restored")
        except Exception as e:
            self.model.unfreeze()
            self._refreeze_quantized_layers()
            logger.warning(f"Could not cleanly remove LoRA layers ({e}), model restored")

    def _refreeze_quantized_layers(self):
        """Re-freeze ``QuantizedLinear`` and ``QuantizedEmbedding`` modules.

        After a blanket ``model.unfreeze()``, quantized modules have their
        uint weight arrays marked as trainable.  Re-freezing them restores
        the invariant that ``mlx_lm.load()`` established at model load time,
        preventing ``QuantizedMatmul::vjp`` errors during gradient sensing.
        """
        frozen_count = 0
        for _name, module in self.model.named_modules():
            if isinstance(module, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
                module.freeze()
                frozen_count += 1
        if frozen_count > 0:
            logger.debug(f"Re-froze {frozen_count} quantized modules after LoRA removal")
    
    def train_interruptible(self,
                            data_path: str,
                            stop_flag: threading.Event) -> TrainingResult:
        """
        Interruptible training for micro-naps.
        Checks stop_flag between batches for instant wake-up.
        """
        return self.train(data_path, stop_flag=stop_flag)
    
    def _save_adapter(self) -> Optional[str]:
        """Save LoRA adapter weights and config in mlx_lm-compatible format.

        mlx_lm.lora.load_adapters() expects:
        - ``adapters.safetensors`` — the LoRA weight tensors
        - ``adapter_config.json`` — with ``num_layers``, ``lora_parameters``,
          and optionally ``fine_tune_type``
        """
        try:
            adapter_dir = self.config.adapter_path
            Path(adapter_dir).mkdir(parents=True, exist_ok=True)

            # Save weights as adapters.safetensors (mlx_lm convention)
            weights_file = os.path.join(adapter_dir, "adapters.safetensors")

            from mlx.utils import tree_flatten
            trainable = dict(tree_flatten(self.model.trainable_parameters()))

            if not trainable:
                logger.warning("No trainable weights to save")
                return None

            mx.save_safetensors(weights_file, trainable)

            # Save adapter_config.json in the format load_adapters expects
            config_data = {
                "num_layers": -1,  # all layers, matches _apply_lora_to_model
                "lora_parameters": {
                    "rank": self.config.rank,
                    "scale": self.config.scaling_factor,
                    "dropout": 0.0,
                },
                "fine_tune_type": "lora",
            }
            config_file = os.path.join(adapter_dir, "adapter_config.json")
            with open(config_file, "w") as f:
                json.dump(config_data, f, indent=2)

            logger.info(f"Saved LoRA adapter ({len(trainable)} tensors) to {adapter_dir}")
            return adapter_dir

        except Exception as e:
            logger.error(f"Error saving adapter: {e}")
            return None


class LoRALinear(nn.Module):
    """
    LoRA-wrapped Linear layer.
    
    Implements: output = W @ x + (alpha/sqrt(r)) * B @ A @ x
    Where A and B are low-rank matrices.
    """
    
    def __init__(self, 
                 original: nn.Linear,
                 rank: int,
                 alpha: float,
                 scaling: float):
        super().__init__()
        self.original = original
        self.rank = rank
        self.alpha = alpha
        self.scaling = scaling
        
        # Get dimensions
        out_features = original.weight.shape[0]
        in_features = original.weight.shape[1]
        
        # Initialize LoRA matrices
        # A: (rank, in_features) - initialized from normal distribution
        # B: (out_features, rank) - initialized to zeros
        self.lora_A = mx.random.normal((rank, in_features)) * 0.01
        self.lora_B = mx.zeros((out_features, rank))
    
    def __call__(self, x: mx.array) -> mx.array:
        # Original linear transformation
        original_output = self.original(x)
        
        # LoRA addition: scaling * (x @ A.T @ B.T)
        lora_output = x @ self.lora_A.T @ self.lora_B.T * self.scaling
        
        return original_output + lora_output
