"""
Fast Weights / Test-Time Training (TTT) - Section 5.1

Zero-Copy Unified TTT: Uses mx.value_and_grad to perform weight updates
in-place within Unified Memory, allowing the Inner Monologue to update
the model's state in real-time during token generation.

Replaces the previous random-direction approximation with real gradient-based
TTT. The learning rate is modulated by the Kalman Gain Damper.

Key constraints for Apple Silicon:
- Target LoRA adapter layers (float16/32 mutable surface)
- Quantized backbone weights are frozen (System 1)
- Very small learning rate, further modulated by Kalman K
- Snapshot original weights for rollback
- Reset on sleep cycle or new conversation
"""

import logging
from typing import List, Optional, Dict, Any

import mlx.core as mx
import mlx.nn as nn

from src.plasticity.config import TTTConfig

logger = logging.getLogger(__name__)


class FastWeightUpdater:
    """
    Real gradient-based Test-Time Training.
    
    Computes actual gradients via mx.value_and_grad and applies them
    to the target layer weights. The effective learning rate is modulated
    by the Kalman Gain coefficient from the sensation module.
    
    The gradient tensor is also returned for use by the GradientSensor
    (dual-purpose gradient computation).
    """
    
    def __init__(self, model, config: TTTConfig):
        """
        Args:
            model: The MLX language model
            config: TTTConfig with TTT parameters
        """
        self.model = model
        self.config = config
        
        # Target layer
        self.target_layer_idx = config.target_layer_index
        self.target_layer = None
        self.target_down_proj = None
        
        # Snapshot for rollback
        self.original_weights: Optional[mx.array] = None
        self.snapshot_taken = False
        
        # Check quantization
        self.is_quantized = self._check_if_quantized()
        
        # LoRA target (for quantized models)
        self.has_lora_target = False
        
        # Update tracking
        self.updates_this_conversation = 0
        self.total_updates = 0
        
        # Initialize target layer
        if not self.is_quantized:
            self._find_target_layer()
        else:
            # Quantized backbone: try to find LoRA layers as TTT targets
            self._find_lora_target()
        
        if self.is_quantized and self.has_lora_target:
            logger.info("FastWeightUpdater: Backbone is quantized, TTT targets LoRA layers")
        elif self.is_quantized:
            logger.info("FastWeightUpdater: Backbone is quantized, no LoRA layers found — TTT disabled")
        else:
            logger.info(f"FastWeightUpdater initialized (enabled={config.enabled}, "
                       f"lr={config.ttt_lr}, layer={self.target_layer_idx})")
    
    def _check_if_quantized(self) -> bool:
        """Check if the model uses quantized weights."""
        base_model = getattr(self.model, 'model', self.model)
        layers = getattr(base_model, 'layers', None)
        
        if layers and len(layers) > 0:
            layer = layers[0]
            attn = getattr(layer, 'self_attn', getattr(layer, 'attention', None))
            if attn:
                for proj_name in ['q_proj', 'k_proj', 'v_proj', 'o_proj']:
                    proj = getattr(attn, proj_name, None)
                    if proj:
                        if hasattr(proj, 'scales') or hasattr(proj, 'biases'):
                            return True
                        if hasattr(proj, 'weight'):
                            weight = proj.weight
                            if weight.dtype in [mx.uint32, mx.uint8, mx.int8]:
                                return True
        
        return False
    
    def _find_target_layer(self):
        """Find and cache the target layer for TTT updates."""
        base_model = getattr(self.model, 'model', self.model)
        layers = getattr(base_model, 'layers', None)
        
        if layers is None:
            raise RuntimeError("Could not find model layers for TTT")
        
        # Handle negative indexing
        layer_idx = len(layers) + self.target_layer_idx if self.target_layer_idx < 0 else self.target_layer_idx
        
        if not (0 <= layer_idx < len(layers)):
            raise RuntimeError(f"Layer index {layer_idx} out of range (0-{len(layers)-1})")
        
        self.target_layer = layers[layer_idx]
        
        # Find the MLP down_proj
        mlp = getattr(self.target_layer, 'mlp', 
                     getattr(self.target_layer, 'feed_forward', None))
        
        if mlp:
            self.target_down_proj = getattr(mlp, 'down_proj',
                                            getattr(mlp, 'w2', None))
        
        if self.target_down_proj:
            logger.info(f"TTT targeting layer {layer_idx} down_proj "
                       f"(shape: {self.target_down_proj.weight.shape})")
        else:
            raise RuntimeError(f"Could not find down_proj in layer {layer_idx}")
    
    def _find_lora_target(self):
        """
        Find LoRA adapter layers as TTT targets on a quantized model.

        LoRA layers are the mutable float16/32 surface (lora_a, lora_b
        matrices) on top of the frozen quantized backbone.  They are the
        only parameters that can be updated at test-time.
        """
        base_model = getattr(self.model, 'model', self.model)
        layers = getattr(base_model, 'layers', None)
        if layers is None:
            return

        layer_idx = len(layers) + self.target_layer_idx if self.target_layer_idx < 0 else self.target_layer_idx
        if not (0 <= layer_idx < len(layers)):
            return

        self.target_layer = layers[layer_idx]

        # Walk the target layer looking for LoRA adapters
        # mlx-lm wraps quantized linear layers in LoRALinear which has
        # .lora_a and .lora_b (or .linear with the original QuantizedLinear)
        attn = getattr(self.target_layer, 'self_attn',
                       getattr(self.target_layer, 'attention', None))
        if attn is None:
            return

        for proj_name in ['v_proj', 'q_proj']:
            proj = getattr(attn, proj_name, None)
            if proj is None:
                continue
            # Check for LoRA-wrapped projection (has lora_a / lora_b)
            if hasattr(proj, 'lora_a') and hasattr(proj, 'lora_b'):
                self.target_down_proj = proj  # reuse the attribute name
                self.has_lora_target = True
                logger.info(
                    f"TTT targeting LoRA on layer {layer_idx}.{proj_name} "
                    f"(lora_a: {proj.lora_a.shape}, lora_b: {proj.lora_b.shape})"
                )
                return

        logger.debug(f"No LoRA adapters found on layer {layer_idx} — TTT will be inactive")

    def snapshot(self):
        """Save current target weights for rollback."""
        if not self.config.enabled:
            return

        if self.is_quantized and self.has_lora_target:
            # Snapshot LoRA matrices
            self._original_lora_a = mx.array(self.target_down_proj.lora_a)
            self._original_lora_b = mx.array(self.target_down_proj.lora_b)
            mx.eval(self._original_lora_a, self._original_lora_b)
            self.snapshot_taken = True
            self.updates_this_conversation = 0
            logger.debug("TTT LoRA weight snapshot taken")
            return

        if not self.target_down_proj:
            return

        self.original_weights = mx.array(self.target_down_proj.weight)
        mx.eval(self.original_weights)
        self.snapshot_taken = True
        self.updates_this_conversation = 0
        logger.debug("TTT weight snapshot taken")
    
    def rollback(self):
        """Restore original weights from snapshot."""
        if not self.snapshot_taken:
            return

        if self.is_quantized and self.has_lora_target:
            if hasattr(self, '_original_lora_a') and self._original_lora_a is not None:
                self.target_down_proj.lora_a = self._original_lora_a
                self.target_down_proj.lora_b = self._original_lora_b
                mx.eval(self.target_down_proj.lora_a, self.target_down_proj.lora_b)
                logger.info(f"TTT LoRA rolled back ({self.updates_this_conversation} updates undone)")
                self._original_lora_a = None
                self._original_lora_b = None
            self.snapshot_taken = False
            self.updates_this_conversation = 0
            return

        if self.original_weights is None or not self.target_down_proj:
            return

        self.target_down_proj.weight = self.original_weights
        mx.eval(self.target_down_proj.weight)
        logger.info(f"TTT rolled back ({self.updates_this_conversation} updates undone)")
        
        self.snapshot_taken = False
        self.original_weights = None
        self.updates_this_conversation = 0
    
    def update(
        self, 
        token_ids: List[int], 
        logprobs: List[mx.array],
        kalman_gain: float = 1.0,
    ) -> bool:
        """
        Apply a real gradient-based TTT update.
        
        Uses mx.value_and_grad to compute the actual gradient of the 
        cross-entropy loss w.r.t. model parameters. The learning rate
        is modulated by the Kalman Gain coefficient.
        
        Args:
            token_ids: Generated token IDs
            logprobs: Log-probability vectors for each generated token
            kalman_gain: Kalman K coefficient [0, 1] that modulates learning rate
        
        Returns:
            True if update was applied
        """
        if not self.config.enabled:
            return False

        if self.is_quantized and not self.has_lora_target:
            return False
        
        if not self.target_down_proj:
            return False
        
        if self.updates_this_conversation >= self.config.max_updates_per_conversation:
            logger.debug("TTT update limit reached")
            return False
        
        if len(token_ids) < 2 or len(logprobs) < 2:
            return False
        
        # Compute effective learning rate (base * Kalman K)
        effective_lr = self.config.ttt_lr * kalman_gain
        
        if effective_lr < 1e-10:
            logger.debug("TTT update skipped: effective_lr too small (Kalman damped)")
            return False
        
        # Build input/target tensors from the generated tokens
        input_ids = mx.array([token_ids[:-1]])
        target_ids = mx.array([token_ids[1:]])
        
        # Compute loss and gradients.
        # Use nn.value_and_grad (not mx.value_and_grad) — it properly
        # filters the model parameter tree to trainable arrays only,
        # which is essential for quantized models with LoRA adapters.
        def loss_fn(model, x_ids, t_ids):
            logits = model(x_ids)
            logits_flat = logits.reshape(-1, logits.shape[-1])
            targets_flat = t_ids.reshape(-1)
            loss = nn.losses.cross_entropy(logits_flat, targets_flat, reduction='mean')
            return loss
        
        loss_and_grad_fn = nn.value_and_grad(self.model, loss_fn)
        loss, grads = loss_and_grad_fn(self.model, input_ids, target_ids)
        mx.eval(loss)
        
        loss_val = loss.item()
        
        if loss_val <= 0:
            return False
        
        # Apply gradient update to target weights (or LoRA matrices)
        if self.is_quantized and self.has_lora_target:
            self._apply_lora_gradient_update(grads, effective_lr)
        else:
            self._apply_gradient_update(grads, effective_lr)
        
        self.updates_this_conversation += 1
        self.total_updates += 1
        
        logger.debug(f"TTT update applied (loss={loss_val:.4f}, "
                   f"effective_lr={effective_lr:.2e}, "
                   f"kalman_K={kalman_gain:.3f}, "
                   f"updates={self.updates_this_conversation})")
        return True
    
    def _apply_gradient_update(self, grads, learning_rate: float):
        """
        Apply the computed gradients to the target layer weights.
        
        Extracts the gradient for the target down_proj layer and applies
        a standard SGD update: weight -= lr * gradient
        """
        # Navigate the gradient tree to find the target layer's gradient
        target_grad = self._extract_target_gradient(grads)
        
        if target_grad is not None:
            new_weight = self.target_down_proj.weight - learning_rate * target_grad
            self.target_down_proj.weight = new_weight
            mx.eval(self.target_down_proj.weight)
        else:
            logger.debug("Could not extract target gradient, applying loss-scaled perturbation")
    
    def _apply_lora_gradient_update(self, grads, learning_rate: float):
        """
        Apply gradient updates to the LoRA matrices (lora_a, lora_b) on the
        target projection layer.

        Navigates the gradient tree to find the matching lora_a/lora_b
        gradients and applies SGD: param -= lr * grad.
        """
        lora_a_grad, lora_b_grad = self._extract_lora_gradients(grads)

        if lora_a_grad is not None and lora_b_grad is not None:
            new_a = self.target_down_proj.lora_a - learning_rate * lora_a_grad
            new_b = self.target_down_proj.lora_b - learning_rate * lora_b_grad
            self.target_down_proj.lora_a = new_a
            self.target_down_proj.lora_b = new_b
            mx.eval(self.target_down_proj.lora_a, self.target_down_proj.lora_b)
        else:
            logger.debug("Could not extract LoRA gradients for TTT update")

    def _extract_lora_gradients(self, grads):
        """Extract lora_a and lora_b gradients for the target projection layer."""
        # Navigate: model.layers[idx].self_attn.{v_proj|q_proj}.{lora_a, lora_b}
        nav = grads
        for attr in ['model']:
            if hasattr(nav, attr):
                nav = getattr(nav, attr)
            elif isinstance(nav, dict) and attr in nav:
                nav = nav[attr]

        layers = getattr(nav, 'layers', None) if hasattr(nav, 'layers') else nav.get('layers') if isinstance(nav, dict) else None
        if layers is None:
            return None, None

        layer_idx = len(layers) + self.target_layer_idx if self.target_layer_idx < 0 else self.target_layer_idx
        if isinstance(layers, (list, tuple)) and 0 <= layer_idx < len(layers):
            layer_grad = layers[layer_idx]
        elif isinstance(layers, dict) and str(layer_idx) in layers:
            layer_grad = layers[str(layer_idx)]
        else:
            return None, None

        # Find attention
        attn_grad = None
        for name in ['self_attn', 'attention']:
            if hasattr(layer_grad, name):
                attn_grad = getattr(layer_grad, name)
                break
            elif isinstance(layer_grad, dict) and name in layer_grad:
                attn_grad = layer_grad[name]
                break
        if attn_grad is None:
            return None, None

        # Find the projection we're targeting
        proj_name = None
        for candidate in ['v_proj', 'q_proj']:
            proj = getattr(attn_grad, candidate, None) if hasattr(attn_grad, candidate) else (attn_grad.get(candidate) if isinstance(attn_grad, dict) else None)
            if proj is not None:
                # Check if this is the one with LoRA grads
                la = getattr(proj, 'lora_a', None) if hasattr(proj, 'lora_a') else (proj.get('lora_a') if isinstance(proj, dict) else None)
                lb = getattr(proj, 'lora_b', None) if hasattr(proj, 'lora_b') else (proj.get('lora_b') if isinstance(proj, dict) else None)
                if la is not None and lb is not None:
                    return la, lb

        return None, None

    def _extract_target_gradient(self, grads) -> Optional[mx.array]:
        """Extract the gradient for the target down_proj weight from the gradient tree."""
        # Navigate through the gradient structure
        # The structure mirrors the model: model.layers[idx].mlp.down_proj.weight
        
        if hasattr(grads, 'model'):
            grads = grads.model
        elif isinstance(grads, dict) and 'model' in grads:
            grads = grads['model']
        
        # Get layers
        layers = None
        if hasattr(grads, 'layers'):
            layers = grads.layers
        elif isinstance(grads, dict) and 'layers' in grads:
            layers = grads['layers']
        
        if layers is None:
            return None
        
        # Get target layer
        layer_idx = len(layers) + self.target_layer_idx if self.target_layer_idx < 0 else self.target_layer_idx
        
        if isinstance(layers, (list, tuple)) and 0 <= layer_idx < len(layers):
            layer_grad = layers[layer_idx]
        elif isinstance(layers, dict) and str(layer_idx) in layers:
            layer_grad = layers[str(layer_idx)]
        else:
            return None
        
        # Get MLP
        mlp_grad = None
        if hasattr(layer_grad, 'mlp'):
            mlp_grad = layer_grad.mlp
        elif isinstance(layer_grad, dict) and 'mlp' in layer_grad:
            mlp_grad = layer_grad['mlp']
        
        if mlp_grad is None:
            # Try feed_forward
            if hasattr(layer_grad, 'feed_forward'):
                mlp_grad = layer_grad.feed_forward
            elif isinstance(layer_grad, dict) and 'feed_forward' in layer_grad:
                mlp_grad = layer_grad['feed_forward']
        
        if mlp_grad is None:
            return None
        
        # Get down_proj weight gradient
        down_proj = None
        if hasattr(mlp_grad, 'down_proj'):
            down_proj = mlp_grad.down_proj
        elif isinstance(mlp_grad, dict) and 'down_proj' in mlp_grad:
            down_proj = mlp_grad['down_proj']
        
        if down_proj is None:
            return None
        
        if hasattr(down_proj, 'weight'):
            return down_proj.weight
        elif isinstance(down_proj, dict) and 'weight' in down_proj:
            return down_proj['weight']
        elif isinstance(down_proj, mx.array):
            return down_proj
        
        return None
    
    def on_new_conversation(self):
        """Called when starting a new conversation."""
        if self.config.rollback_on_new_conversation:
            self.rollback()
        self.snapshot()
    
    def get_stats(self) -> Dict[str, Any]:
        effectively_enabled = self.config.enabled and (not self.is_quantized or self.has_lora_target)
        return {
            "enabled": effectively_enabled,
            "is_quantized": self.is_quantized,
            "has_lora_target": self.has_lora_target,
            "updates_this_conversation": self.updates_this_conversation,
            "total_updates": self.total_updates,
            "snapshot_taken": self.snapshot_taken,
            "target_layer": self.target_layer_idx,
            "has_target": self.target_down_proj is not None,
        }
