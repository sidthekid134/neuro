"""
Hybrid SSM-Transformer Architecture (Mark IV).

Implements the Hybrid Global Workspace that mediates between:
- SSM Stream (System 1): Continuous, O(1) inference via recurrent state.
- Transformer Stream (System 2): Reflective, O(N^2) reasoning on demand.

The gating mechanism (alpha) is derived from real-time entropy and dopamine monitoring.
"""

from src.dual_process.entropy_monitor import EntropyMonitor
from src.dual_process.ssm_stream import SSMStream
from src.dual_process.transformer_stream import TransformerStream
from src.dual_process.gating import GatingMechanism
from src.dual_process.hybrid_engine import HybridEngine, HybridEngineResult

__all__ = [
    "EntropyMonitor",
    "SSMStream",
    "TransformerStream",
    "GatingMechanism",
    "HybridEngine",
    "HybridEngineResult",
]
