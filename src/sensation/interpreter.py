"""
Gradient Interpreter - Meta-Cognitive Translation (Section 3.1)

A lightweight module that receives the gradient topology and translates
it into a semantic thought (e.g., "Uncertainty detected in causal logic layer"),
which is fed into the Inner Monologue (System 2).

In the full paper, this would be a LoRA adapter that takes the gradient
tensor as an embedding input. For the base implementation, we use a
rule-based mapping from gradient topology to semantic thoughts.
"""

import logging
from typing import Optional

from src.sensation.gradient_sensor import GradientTopology

logger = logging.getLogger(__name__)


class GradientInterpreter:
    """
    Translates gradient topology into semantic meta-cognitive thoughts.
    
    These thoughts are injected into System 2's context buffer to give
    the Inner Monologue awareness of the model's uncertainty state.
    """
    
    def __init__(self):
        self._interpretation_count = 0
        logger.info("GradientInterpreter initialized")
    
    def interpret(self, topology: GradientTopology) -> Optional[str]:
        """
        Translate a gradient topology into a semantic thought.
        
        Args:
            topology: The analyzed gradient topology from GradientSensor
            
        Returns:
            A semantic thought string, or None if no significant signal
        """
        self._interpretation_count += 1
        
        # No significant gradient signal
        if topology.total_grad_norm < 0.01:
            return None
        
        # Trauma-level event - generate urgent thought
        if topology.is_trauma_spike:
            return self._interpret_trauma(topology)
        
        # Normal-level interpretation
        return self._interpret_normal(topology)
    
    def _interpret_trauma(self, topology: GradientTopology) -> str:
        """Generate thought for trauma-level gradient spike."""
        if topology.deficit_type == "factual":
            return (
                f"CRITICAL: Severe factual knowledge gap detected. "
                f"MLP gradient spike at {topology.mlp_grad_norm:.2f}. "
                f"The input contains entities or facts outside my knowledge manifold."
            )
        elif topology.deficit_type == "contextual":
            return (
                f"CRITICAL: Severe contextual coherence failure. "
                f"Attention gradient spike at {topology.attention_grad_norm:.2f}. "
                f"The logical structure of the input is contradicting my model of the conversation."
            )
        else:
            return (
                f"CRITICAL: Manifold fracture detected. "
                f"Total gradient norm: {topology.total_grad_norm:.2f}. "
                f"The input is fundamentally surprising across both factual and contextual dimensions."
            )
    
    def _interpret_normal(self, topology: GradientTopology) -> Optional[str]:
        """Generate thought for normal gradient signals."""
        if topology.deficit_type == "factual":
            # MLP-dominant gradient = factual deficit
            severity = self._severity_label(topology.mlp_grad_norm)
            return (
                f"Factual uncertainty ({severity}): "
                f"Knowledge gap detected in entity or fact processing. "
                f"Consider whether I have sufficient information to respond accurately."
            )
        
        elif topology.deficit_type == "contextual":
            # Attention-dominant gradient = contextual deficit
            severity = self._severity_label(topology.attention_grad_norm)
            return (
                f"Contextual uncertainty ({severity}): "
                f"Attention layers indicate difficulty tracking logical coherence. "
                f"The causal chain may have gaps or contradictions."
            )
        
        elif topology.deficit_type == "both":
            return (
                f"Mixed uncertainty: "
                f"Both factual (MLP: {topology.mlp_grad_norm:.2f}) and "
                f"contextual (Attn: {topology.attention_grad_norm:.2f}) deficits detected. "
                f"This topic may require both new knowledge and careful reasoning."
            )
        
        # No significant deficit pattern
        return None
    
    def _severity_label(self, norm: float) -> str:
        """Convert a gradient norm to a human-readable severity label."""
        if norm < 0.5:
            return "mild"
        elif norm < 2.0:
            return "moderate"
        elif norm < 5.0:
            return "significant"
        else:
            return "severe"
    
    def get_stats(self) -> dict:
        return {
            "interpretation_count": self._interpretation_count,
        }
