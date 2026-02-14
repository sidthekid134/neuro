"""
Computational Proprioception for Mark IV Architecture.

Allows the model to "feel" its own hardware and cognitive state.
"""

from dataclasses import dataclass
from typing import Literal, Dict, Any

@dataclass
class ProprioceptionState:
    ssm_saturation_feeling: Literal["normal", "overwhelmed"]
    transformer_latency_feeling: Literal["normal", "groggy"]
    transformer_latency_ms: float
    ssm_saturation: float

class ComputationalProprioception:
    """
    Somatic sensing layer. Translates raw metrics into "feelings" 
    that influence behavior.
    """
    
    def __init__(self):
        self.state = ProprioceptionState(
            ssm_saturation_feeling="normal",
            transformer_latency_feeling="normal",
            transformer_latency_ms=0.0,
            ssm_saturation=0.0
        )
        
        # Thresholds
        self.saturation_threshold = 100.0  # Arbitrary magnitude threshold
        self.latency_threshold_ms = 200.0  # 200ms latency = groggy
        
    def update(self, ssm_saturation: float, transformer_latency_ms: float):
        """Update proprioceptive state based on latest metrics."""
        self.state.ssm_saturation = ssm_saturation
        self.state.transformer_latency_ms = transformer_latency_ms
        
        # Determine feelings
        if ssm_saturation > self.saturation_threshold:
            self.state.ssm_saturation_feeling = "overwhelmed"
        else:
            self.state.ssm_saturation_feeling = "normal"
            
        if transformer_latency_ms > self.latency_threshold_ms:
            self.state.transformer_latency_feeling = "groggy"
        else:
            self.state.transformer_latency_feeling = "normal"
            
    def get_status(self) -> Dict[str, Any]:
        """Return current proprioceptive status."""
        return {
            "ssm_saturation_feeling": self.state.ssm_saturation_feeling,
            "transformer_latency_feeling": self.state.transformer_latency_feeling,
            "transformer_latency_ms": self.state.transformer_latency_ms,
            "ssm_saturation": self.state.ssm_saturation
        }
        
    def get_pain_signal(self) -> float:
        """
        Calculate somatic pain signal from dysregulation.
        Returns 0.0 - 1.0
        """
        pain = 0.0
        if self.state.ssm_saturation_feeling == "overwhelmed":
            pain += 0.3
        if self.state.transformer_latency_feeling == "groggy":
            pain += 0.2
        return min(1.0, pain)
