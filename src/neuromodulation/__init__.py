"""
Neuromodulation Module

Implements the neuromodulation systems for the Living Model:
- Endocrine System: Global state persistence via Simulated Neurotransmitter
  Vector (SNV) with dopamine, norepinephrine, and serotonin axes.
- Reward Signal: User feedback → memory importance modulation.

The Endocrine System (Section 3.6) maintains a persistent mood state
that biases generation temperature, entropy threshold, KL penalty,
and memorability — analogous to how hormones create a "Context Window
of Mood" in biological brains.
"""

from src.neuromodulation.endocrine import EndocrineSystem, EndocrineState, derive_valence
from src.neuromodulation.reward import RewardSignal

__all__ = ["EndocrineSystem", "EndocrineState", "derive_valence", "RewardSignal"]
