"""
Gradient Sensor - Backpropagation as Sensation (Section 3.1)

In standard ML, gradients are calculated, applied, and discarded.
In the Living Model, the gradient tensor is PRESERVED as a sensory input.
It represents the "pain" of error.

The Gradient Topology reveals the source of confusion:
- Spike in MLP Layers: Factual deficit ("I don't know this entity")
- Spike in Attention Heads: Contextual deficit ("I lost the thread of logic")

Uses mx.value_and_grad to compute real gradients w.r.t. LoRA parameters,
which are the mutable float16/32 surface on top of the quantized backbone.
"""

import logging
from dataclasses import dataclass, field
from typing import List, Dict, Optional

import mlx.core as mx
import mlx.nn as nn

logger = logging.getLogger(__name__)


@dataclass
class GradientTopology:
    """
    The spatial distribution of gradient activation across layer types.
    
    This is the "proprioceptive" signal - the model sensing its own
    internal state of confusion.
    """
    # Aggregate gradient norms by layer type
    mlp_grad_norm: float = 0.0       # Factual deficit signal
    attention_grad_norm: float = 0.0  # Contextual deficit signal
    total_grad_norm: float = 0.0      # Overall error magnitude
    
    # Per-layer breakdown
    layer_mlp_norms: List[float] = field(default_factory=list)
    layer_attn_norms: List[float] = field(default_factory=list)
    
    # Derived signals
    deficit_type: str = "none"  # "factual", "contextual", "both", "none"
    deficit_magnitude: float = 0.0  # How severe the deficit is
    
    # Is this a trauma-level spike?
    is_trauma_spike: bool = False


class GradientSensor:
    """
    Computes and analyzes gradients as proprioceptive sensation.
    
    The gradient tensor serves dual purpose:
    1. Learning signal for TTT (fast weight updates)
    2. Sensation signal for the Interpreter Adapter (meta-cognition)
    
    This is THE key innovation: one gradient computation serves both purposes.
    """
    
    def __init__(self, model, trauma_threshold: float = 5.0):
        """
        Args:
            model: The MLX language model
            trauma_threshold: Gradient norm multiplier that triggers trauma detection.
                            A spike > running_avg * trauma_threshold = manifold fracture.
        """
        self.model = model
        self.trauma_threshold = trauma_threshold
        
        # Running average of gradient norms for trauma detection
        self._running_grad_avg: float = 0.0  # Seeded from first observation
        self._grad_ema_decay: float = 0.95
        self._sense_count: int = 0
        self._warmup_observations: int = 3  # Don't check trauma during warmup
        
        logger.info(f"GradientSensor initialized (trauma_threshold={trauma_threshold}x)")
    
    def sense(self, input_ids: mx.array, target_ids: mx.array) -> GradientTopology:
        """
        Compute gradients and analyze their topology.
        
        Performs a forward+backward pass to compute the gradient of the
        cross-entropy loss w.r.t. model parameters. The gradient tensor
        is then analyzed for topological patterns.
        
        Args:
            input_ids: Input token IDs [1, seq_len]
            target_ids: Target token IDs [1, seq_len] (shifted by 1)
            
        Returns:
            GradientTopology with analyzed gradient patterns
        """
        topology = GradientTopology()
        
        # Define the loss function for gradient computation
        # First arg must be the model so nn.value_and_grad can differentiate w.r.t. trainable params
        def loss_fn(model, x_ids, t_ids):
            logits = model(x_ids)
            # Reshape for cross-entropy
            logits_flat = logits[:, :-1, :].reshape(-1, logits.shape[-1])
            targets_flat = t_ids[:, 1:].reshape(-1)
            loss = nn.losses.cross_entropy(logits_flat, targets_flat, reduction='mean')
            return loss
        
        # Use nn.value_and_grad (not mx.value_and_grad) so it properly
        # filters the model tree to only trainable array parameters,
        # avoiding non-array attributes (configs, strings, etc.)
        loss_and_grad_fn = nn.value_and_grad(self.model, loss_fn)
        loss, grads = loss_and_grad_fn(self.model, input_ids, target_ids)
        mx.eval(loss)
        
        # Analyze gradient topology
        topology = self._analyze_topology(grads)
        
        # Seed running average from first observation to avoid cold-start bias
        if self._sense_count == 0:
            self._running_grad_avg = topology.total_grad_norm
        
        # Update running average for trauma detection
        self._update_running_average(topology.total_grad_norm)
        
        # Check for trauma-level spike (skip during warmup — the EMA needs
        # a few observations to calibrate before spikes are meaningful)
        if self._sense_count >= self._warmup_observations and self._running_grad_avg > 0:
            spike_ratio = topology.total_grad_norm / self._running_grad_avg
            if spike_ratio > self.trauma_threshold:
                topology.is_trauma_spike = True
                logger.warning(
                    f"Manifold fracture detected! Gradient spike: "
                    f"{spike_ratio:.1f}x running average"
                )
        
        self._sense_count += 1
        return topology
    
    def _analyze_topology(self, grads) -> GradientTopology:
        """
        Analyze the gradient tensor to determine the source of confusion.
        
        Walks through the model's parameter tree and categorizes gradients
        by whether they belong to MLP layers (factual) or attention layers
        (contextual).
        """
        topology = GradientTopology()
        mlp_norms = []
        attn_norms = []
        total_norm_sq = 0.0
        
        # Walk the gradient tree
        grad_dict = grads if isinstance(grads, dict) else {}
        
        # If grads is a model-like object, iterate its parameters
        if hasattr(grads, 'parameters'):
            grad_dict = dict(grads.parameters())
        
        # Flatten nested gradient structure
        flat_grads = self._flatten_grads(grads)
        
        for name, grad_array in flat_grads.items():
            if grad_array is None:
                continue
            
            norm = mx.sum(grad_array * grad_array).item()
            norm = norm ** 0.5  # L2 norm
            total_norm_sq += norm ** 2
            
            # Categorize by layer type
            name_lower = name.lower()
            if any(k in name_lower for k in ['mlp', 'feed_forward', 'down_proj', 'up_proj', 'gate_proj']):
                mlp_norms.append(norm)
            elif any(k in name_lower for k in ['attn', 'attention', 'q_proj', 'k_proj', 'v_proj', 'o_proj']):
                attn_norms.append(norm)
        
        # Aggregate norms using RMS (root mean square) per category.
        # Raw sums are biased toward whichever category has more parameter
        # groups (attention has q/k/v/o_proj = 4 per block vs MLP's 3),
        # causing attention to always win the ratio comparison.
        # RMS normalizes by count so the comparison reflects per-layer
        # gradient intensity, not parameter group count.
        if mlp_norms:
            mlp_rms = (sum(n ** 2 for n in mlp_norms) / len(mlp_norms)) ** 0.5
        else:
            mlp_rms = 0.0
        
        if attn_norms:
            attn_rms = (sum(n ** 2 for n in attn_norms) / len(attn_norms)) ** 0.5
        else:
            attn_rms = 0.0
        
        topology.mlp_grad_norm = mlp_rms
        topology.attention_grad_norm = attn_rms
        topology.total_grad_norm = total_norm_sq ** 0.5
        topology.layer_mlp_norms = mlp_norms
        topology.layer_attn_norms = attn_norms
        
        # Determine deficit type using normalized fractions that sum to 1.
        # This way "factual" means MLP gradients are disproportionately
        # active, "contextual" means attention gradients dominate, and
        # "both" means they're roughly equal.
        rms_total = mlp_rms + attn_rms + 1e-10
        mlp_ratio = mlp_rms / rms_total
        attn_ratio = attn_rms / rms_total
        
        if mlp_rms > 0 or attn_rms > 0:
            if mlp_ratio > 0.6:
                topology.deficit_type = "factual"
            elif attn_ratio > 0.6:
                topology.deficit_type = "contextual"
            elif mlp_ratio > 0.3 and attn_ratio > 0.3:
                topology.deficit_type = "both"
            
            topology.deficit_magnitude = topology.total_grad_norm
        
        return topology
    
    def _flatten_grads(self, grads, prefix: str = "") -> Dict[str, mx.array]:
        """Recursively flatten a nested gradient structure into a flat dict."""
        flat = {}
        
        if isinstance(grads, dict):
            for key, value in grads.items():
                full_key = f"{prefix}.{key}" if prefix else key
                flat.update(self._flatten_grads(value, full_key))
        elif isinstance(grads, (list, tuple)):
            for i, value in enumerate(grads):
                full_key = f"{prefix}.{i}" if prefix else str(i)
                flat.update(self._flatten_grads(value, full_key))
        elif isinstance(grads, mx.array):
            flat[prefix] = grads
        elif hasattr(grads, '__dict__'):
            # Handle module-like objects
            for key, value in vars(grads).items():
                if not key.startswith('_'):
                    full_key = f"{prefix}.{key}" if prefix else key
                    flat.update(self._flatten_grads(value, full_key))
        
        return flat
    
    def _update_running_average(self, grad_norm: float):
        """Update the exponential moving average of gradient norms."""
        self._running_grad_avg = (
            self._grad_ema_decay * self._running_grad_avg +
            (1 - self._grad_ema_decay) * grad_norm
        )
    
    @property
    def running_grad_average(self) -> float:
        return self._running_grad_avg
    
    def get_stats(self) -> dict:
        return {
            "sense_count": self._sense_count,
            "running_grad_avg": self._running_grad_avg,
            "trauma_threshold": self.trauma_threshold,
        }
