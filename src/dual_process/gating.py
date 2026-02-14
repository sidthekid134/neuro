"""
Gating Mechanism - Logit Mixing (Section 2.3)

The final output is a weighted sum of the habitual and reflective streams,
controlled by a dynamic gating scalar alpha (the "Thalamus Proxy").

If alpha -> 0: The model acts on habit (System 1).
If alpha -> 1: The Inner Monologue overrides the habit (System 2).

Alpha is derived dynamically from the Entropy Monitor.
"""

import logging
from typing import Optional

import mlx.core as mx

logger = logging.getLogger(__name__)


class GatingMechanism:
    """
    Implements logit mixing between System 1 and System 2.
    
    final_logits = (1 - alpha) * system1_logits + alpha * system2_logits
    
    When alpha is near 0, the output is purely habitual.
    When alpha is near 1, the reflective stream dominates.
    """
    
    def __init__(self):
        self._mix_count = 0
        self._system2_activations = 0
        self._total_alpha_sum = 0.0
        
        logger.info("GatingMechanism (Logit Mixer) initialized")
    
    def mix(self, 
            system1_logits: mx.array, 
            system2_logits: Optional[mx.array], 
            alpha: float) -> mx.array:
        """
        Mix System 1 and System 2 logits based on alpha.
        
        Args:
            system1_logits: Habitual logits [vocab_size]
            system2_logits: Reflective logits [vocab_size] or None if System 2 inactive
            alpha: Gating value [0, 1] from the Entropy Monitor
            
        Returns:
            Mixed logits [vocab_size]
        """
        self._mix_count += 1
        self._total_alpha_sum += alpha
        
        # If System 2 wasn't activated or alpha is negligible, just use System 1
        if system2_logits is None or alpha < 0.01:
            return system1_logits
        
        self._system2_activations += 1
        
        # Weighted sum: final = (1 - alpha) * S1 + alpha * S2
        alpha_mx = mx.array(alpha)
        mixed = (1.0 - alpha_mx) * system1_logits + alpha_mx * system2_logits
        
        return mixed
    
    def get_stats(self) -> dict:
        avg_alpha = self._total_alpha_sum / self._mix_count if self._mix_count > 0 else 0.0
        return {
            "mix_count": self._mix_count,
            "system2_activations": self._system2_activations,
            "system2_activation_rate": self._system2_activations / self._mix_count if self._mix_count > 0 else 0.0,
            "average_alpha": avg_alpha,
        }
