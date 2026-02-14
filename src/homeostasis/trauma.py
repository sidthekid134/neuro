"""
Trauma: Orthogonal Subspace Learning - The Amygdala (Section 4.3)

When the model encounters a "Manifold Fracture" - an input so surprising
or contradictory that it generates dangerous gradient spikes - it dissociates.

Mechanism: The system spins up a temporary "Trauma Adapter" (O-LoRA).

The Wall (Orthogonality): The weight updates for this adapter are forced
to be mathematically orthogonal (perpendicular) to the main model's manifold.
This rotates the weights 90 degrees to the main thought vectors, rendering
them invisible during normal operation.

Therapy (Interpolation Integration): The system attempts to smooth the steep 
edges of the trauma pocket, slowly reintegrating it into the main manifold 
using gradient interpolation.
"""

import logging
from dataclasses import dataclass, field
from typing import List, Dict, Optional

import mlx.core as mx
import mlx.nn as nn

logger = logging.getLogger(__name__)


@dataclass
class TraumaEvent:
    """Record of a manifold fracture event."""
    timestamp: float = 0.0
    gradient_norm: float = 0.0
    spike_ratio: float = 0.0   # How many x the running average
    deficit_type: str = "unknown"
    adapter_weights: Optional[Dict[str, mx.array]] = None  # O-LoRA weights
    integrated: bool = False   # Whether therapy has reintegrated this


class TraumaHandler:
    """
    Handles manifold fractures through orthogonal subspace learning.
    
    When a trauma event is detected (gradient spike >> running average),
    the system:
    1. Creates a temporary O-LoRA adapter
    2. Projects weight updates to be orthogonal to the main manifold
    3. Stores the trauma for later integration
    """
    
    def __init__(
        self,
        model,
        lora_rank: int = 8,
        therapy_interpolation_rate: float = 0.1,
    ):
        """
        Args:
            model: The MLX language model
            lora_rank: Rank of the trauma adapter
            therapy_interpolation_rate: How fast to integrate trauma during therapy (0-1)
        """
        self.model = model
        self.lora_rank = lora_rank
        self.therapy_rate = therapy_interpolation_rate
        
        # Trauma history
        self._traumas: List[TraumaEvent] = []
        self._active_trauma: Optional[TraumaEvent] = None
        
        # Main adapter direction vectors (for orthogonality)
        self._main_directions: List[mx.array] = []
        
        # Statistics
        self._fracture_count = 0
        self._therapy_count = 0
        self._successful_integrations = 0
        
        logger.info(f"TraumaHandler initialized (lora_rank={lora_rank}, "
                    f"therapy_rate={therapy_interpolation_rate})")
    
    def detect_fracture(self, gradient_norm: float, running_avg: float, 
                        threshold_multiplier: float = 5.0) -> bool:
        """
        Detect whether a gradient spike constitutes a manifold fracture.
        
        Args:
            gradient_norm: Current gradient norm
            running_avg: Running average of gradient norms
            threshold_multiplier: How many times the average constitutes a fracture
            
        Returns:
            True if this is a manifold fracture
        """
        if running_avg <= 0:
            return False
        
        spike_ratio = gradient_norm / running_avg
        return spike_ratio > threshold_multiplier
    
    def handle_fracture(
        self,
        gradient_norm: float,
        spike_ratio: float,
        deficit_type: str,
        grads: Dict[str, mx.array],
    ) -> TraumaEvent:
        """
        Handle a manifold fracture by creating an orthogonal trauma adapter.
        
        The weight updates from this traumatic input are projected into
        a subspace orthogonal to the main model's manifold, keeping them
        "invisible" during normal operation.
        
        Args:
            gradient_norm: The gradient norm of the traumatic input
            spike_ratio: How many times the running average this spike is
            deficit_type: "factual", "contextual", or "both"
            grads: The actual gradient tensors from the traumatic input
            
        Returns:
            TraumaEvent record
        """
        import time
        
        self._fracture_count += 1
        
        logger.warning(
            f"Manifold fracture #{self._fracture_count}: "
            f"norm={gradient_norm:.2f}, spike_ratio={spike_ratio:.1f}x, "
            f"type={deficit_type}"
        )
        
        # Project gradients into orthogonal subspace
        orthogonal_weights = self._project_orthogonal(grads)
        
        trauma = TraumaEvent(
            timestamp=time.time(),
            gradient_norm=gradient_norm,
            spike_ratio=spike_ratio,
            deficit_type=deficit_type,
            adapter_weights=orthogonal_weights,
            integrated=False,
        )
        
        self._traumas.append(trauma)
        self._active_trauma = trauma
        
        return trauma
    
    def _project_orthogonal(self, grads: Dict[str, mx.array]) -> Dict[str, mx.array]:
        """
        Project gradient updates to be orthogonal to the main model's manifold.
        
        Uses Gram-Schmidt orthogonalization against existing adapter directions
        to ensure the trauma weights are perpendicular to the main weight space.
        """
        orthogonal_weights = {}
        
        for name, grad in grads.items():
            if not hasattr(grad, 'ndim'):
                continue
            
            if grad.ndim < 2:
                # Can't orthogonalize 1D vectors meaningfully, just scale down
                orthogonal_weights[name] = grad * 0.1
                continue
            
            # Flatten to 2D for orthogonalization
            original_shape = grad.shape
            flat_grad = grad.reshape(-1, grad.shape[-1]) if grad.ndim > 2 else grad
            
            # Gram-Schmidt orthogonalization against main directions
            orthogonal = flat_grad
            for direction in self._main_directions:
                if direction.shape == orthogonal.shape:
                    # Project out the component along this direction
                    # orthogonal = v - (v . d / d . d) * d
                    dot_product = mx.sum(orthogonal * direction)
                    direction_norm_sq = mx.sum(direction * direction)
                    if direction_norm_sq.item() > 1e-10:
                        projection = (dot_product / direction_norm_sq) * direction
                        orthogonal = orthogonal - projection
            
            # Reshape back to original
            orthogonal_weights[name] = orthogonal.reshape(original_shape)
        
        return orthogonal_weights
    
    def run_therapy(self) -> Dict:
        """
        Therapy: Attempt to reintegrate trauma adapters.
        
        Uses gradient interpolation to slowly smooth the trauma weights
        back into the main manifold.
        
        Returns:
            Dict with therapy results
        """
        self._therapy_count += 1
        
        unintegrated = [t for t in self._traumas if not t.integrated]
        
        if not unintegrated:
            logger.info("Therapy: No unintegrated traumas to process")
            return {"traumas_processed": 0, "integrated": 0}
        
        integrated_count = 0
        
        for trauma in unintegrated:
            if trauma.adapter_weights is None:
                trauma.integrated = True
                continue
            
            # Linear interpolation: blend trauma weights toward main manifold
            # This is the "smoothing" step - gradually making the trauma
            # less orthogonal and more aligned with normal operation
            for name, trauma_weight in trauma.adapter_weights.items():
                # Interpolate toward zero (the main manifold)
                # new = (1 - rate) * trauma + rate * 0 = trauma * (1 - rate)
                blended = trauma_weight * (1.0 - self.therapy_rate)
                trauma.adapter_weights[name] = blended
            
            # Check if the trauma is sufficiently integrated (weights near zero)
            max_norm = max(
                mx.sum(mx.abs(w)).item() 
                for w in trauma.adapter_weights.values()
                if hasattr(w, 'ndim')
            ) if trauma.adapter_weights else 0.0
            
            if max_norm < 0.01:
                trauma.integrated = True
                integrated_count += 1
                self._successful_integrations += 1
                logger.info(f"Trauma fully integrated (norm={max_norm:.6f})")
        
        logger.info(
            f"Therapy complete: processed {len(unintegrated)} traumas, "
            f"integrated {integrated_count}"
        )
        
        return {
            "traumas_processed": len(unintegrated),
            "integrated": integrated_count,
            "remaining": len(unintegrated) - integrated_count,
        }
    
    def update_main_directions(self, directions: List[mx.array]):
        """
        Update the main manifold directions for orthogonality checks.
        
        Called after LoRA training to record the current adapter directions
        so that future trauma adapters are orthogonal to them.
        """
        self._main_directions = directions
        logger.debug(f"Updated main manifold directions ({len(directions)} vectors)")
    
    @property
    def has_unintegrated_traumas(self) -> bool:
        return any(not t.integrated for t in self._traumas)
    
    @property
    def trauma_count(self) -> int:
        return len(self._traumas)
    
    def get_stats(self) -> dict:
        unintegrated = sum(1 for t in self._traumas if not t.integrated)
        return {
            "total_fractures": self._fracture_count,
            "total_traumas": len(self._traumas),
            "unintegrated": unintegrated,
            "therapy_sessions": self._therapy_count,
            "successful_integrations": self._successful_integrations,
        }
