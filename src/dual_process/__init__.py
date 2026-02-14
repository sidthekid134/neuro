"""
Dual-Process Cognitive Architecture (Section 2)

Implements the Gated Superposition architecture that mediates between:
- System 1 (Habitual): Rapid, low-cost token generation from frozen weights
- System 2 (Reflective): Inner Monologue that critiques and steers output

The gating mechanism (alpha) is derived from real-time entropy monitoring.
"""

from src.dual_process.entropy_monitor import EntropyMonitor
from src.dual_process.system1 import System1
from src.dual_process.system2 import System2
from src.dual_process.gating import GatingMechanism
from src.dual_process.engine import DualProcessEngine

__all__ = [
    "EntropyMonitor",
    "System1",
    "System2",
    "GatingMechanism",
    "DualProcessEngine",
]
