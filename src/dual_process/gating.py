"""
Gating Mechanism - Logit Mixing (Section 2.3) - Mark IV Architecture.

The final output is a weighted sum of the SSM Stream (System 1) and 
Transformer Stream (System 2), controlled by a dynamic gating scalar alpha.

If alpha -> 0: The model acts on SSM habit (System 1).
If alpha -> 1: The Transformer overrides the habit (System 2).

Alpha is derived dynamically from the Entropy Monitor (Entropy + Dopamine).
"""

import logging
from typing import Optional

import mlx.core as mx

logger = logging.getLogger(__name__)


class GatingMechanism:
    """
    Implements logit mixing between SSM Stream and Transformer Stream.
    
    final_logits = (1 - alpha) * ssm_logits + alpha * transformer_logits
    
    Also tracks computational costs for metabolic budgeting.
    """
    
    def __init__(self):
        self._mix_count = 0
        self._transformer_activations = 0
        self._total_alpha_sum = 0.0
        
        # Cost tracking (Metabolic Units)
        self._total_cost = 0.0
        
        logger.info("GatingMechanism (Logit Mixer) initialized")
    
    def mix(self, 
            ssm_logits: mx.array, 
            transformer_logits: Optional[mx.array], 
            alpha: float) -> mx.array:
        """
        Mix SSM and Transformer logits based on alpha.
        
        Args:
            ssm_logits: Habitual logits [vocab_size]
            transformer_logits: Reflective logits [vocab_size] or None
            alpha: Gating value [0, 1]
            
        Returns:
            Mixed logits [vocab_size]
        """
        self._mix_count += 1
        self._total_alpha_sum += alpha
        
        # Calculate cost for this step
        # SSM = 1 unit
        # Transformer = 10 units (simplified base cost, N^2 handled in metabolism)
        step_cost = 1.0
        
        # If Transformer wasn't activated or alpha is negligible, just use SSM
        if transformer_logits is None or alpha < 0.01:
            self._total_cost += step_cost
            return ssm_logits
        
        self._transformer_activations += 1
        step_cost += 10.0
        self._total_cost += step_cost
        
        # Weighted sum: final = (1 - alpha) * SSM + alpha * Transformer
        alpha_mx = mx.array(alpha)
        mixed = (1.0 - alpha_mx) * ssm_logits + alpha_mx * transformer_logits
        
        return mixed
    
    def get_stats(self) -> dict:
        avg_alpha = self._total_alpha_sum / self._mix_count if self._mix_count > 0 else 0.0
        return {
            "mix_count": self._mix_count,
            "system2_activations": self._transformer_activations,  # Keep key for compatibility
            "system2_activation_rate": self._transformer_activations / self._mix_count if self._mix_count > 0 else 0.0,
            "average_alpha": avg_alpha,
            "total_cost": self._total_cost,
            "system1_generations": self._mix_count - self._transformer_activations,
            "system2_generations": self._transformer_activations
        }
