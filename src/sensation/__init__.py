"""
Sensation Module - Cognitive Dynamics (Section 3)

Implements:
- Backpropagation as Sensation (gradient proprioception)
- Kalman Gain Damper (learning rate modulation)
- Epistemic Curiosity (discovery loop)
"""

from src.sensation.gradient_sensor import GradientSensor, GradientTopology
from src.sensation.interpreter import GradientInterpreter
from src.sensation.kalman_damper import KalmanDamper
from src.sensation.discovery import DiscoveryLoop, DiscoveryResult, DiscoveryMode

__all__ = [
    "GradientSensor",
    "GradientTopology",
    "GradientInterpreter",
    "KalmanDamper",
    "DiscoveryLoop",
    "DiscoveryResult",
    "DiscoveryMode",
]
