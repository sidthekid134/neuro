"""
Entropy Monitor - The Thalamus Proxy (Section 2.3) - Mark IV Architecture.

Computes real-time token entropy and monitors dopamine levels to drive
the Hybrid SSM-Transformer gating mechanism.

When entropy OR dopamine is high: alpha -> 1 (Transformer engaged)
When both are low: alpha -> 0 (SSM stream dominates)
"""

import logging
import math
from dataclasses import dataclass
from typing import List

import mlx.core as mx

logger = logging.getLogger(__name__)


@dataclass
class EntropyReading:
    """A single entropy measurement."""
    entropy: float
    alpha: float
    token_position: int
    dopamine: float = 0.0


class EntropyMonitor:
    """
    Monitors token-level entropy and dopamine to drive the hybrid gating mechanism.
    
    Mark IV Update:
    - Added dopamine as a co-trigger alongside entropy.
    - Alpha now represents the "Transformer Gating Factor".
    """
    
    def __init__(self, threshold: float = 1.0, smoothing: float = 0.5):
        """
        Args:
            threshold: Base entropy threshold above which Transformer activates.
            smoothing: EMA smoothing factor for alpha.
        """
        self.base_threshold = threshold
        self.threshold = threshold
        self.smoothing = smoothing
        
        # Running state
        self._alpha: float = 0.0  # Current gating value [0, 1]
        self._entropy_history: List[float] = []
        self._readings: List[EntropyReading] = []
        self._token_count: int = 0
        
        # Adaptive thresholding
        self._warmup_tokens = 100
        self._adaptive_threshold = threshold
        
        logger.info(f"EntropyMonitor initialized (threshold={threshold}, smoothing={smoothing})")
    
    def compute_entropy(self, logits: mx.array) -> float:
        """Compute the Shannon entropy of a logit distribution."""
        if mx.isnan(logits).any():
            return 0.0

        if logits.ndim > 1:
            logits = logits.reshape(-1)
        
        # Compute entropy from the TOP-K logits only (K=50)
        top_k = min(50, logits.shape[0])
        top_indices = mx.argpartition(-logits, kth=top_k - 1)[:top_k]
        top_logits = logits[top_indices]
        
        probs = mx.softmax(top_logits, axis=-1)
        log_probs = mx.log(probs + 1e-10)
        entropy = -mx.sum(probs * log_probs).item()
        
        if math.isnan(entropy):
            return 0.0
            
        return entropy
    
    def update(self, logits: mx.array, dopamine: float = 0.0) -> float:
        """
        Process a new token's logits and dopamine level to update alpha.
        
        Alpha is driven by MAX(Entropy Signal, Dopamine Signal).
        High dopamine (curiosity) can force System 2 activation even if entropy is low.
        """
        entropy = self.compute_entropy(logits)
        self._entropy_history.append(entropy)
        self._token_count += 1
        
        # Adaptive thresholding logic
        effective_threshold = self.threshold
        if self._token_count > self._warmup_tokens:
            recent = self._entropy_history[-100:]
            sorted_recent = sorted(recent)
            p80 = sorted_recent[int(len(sorted_recent) * 0.8)]
            effective_threshold = (self.base_threshold + p80) / 2.0
            
        # 1. Calculate Entropy-driven Alpha
        scale = 3.0
        entropy_alpha = 1.0 / (1.0 + math.exp(-(entropy - effective_threshold) * scale))
        
        # 2. Calculate Dopamine-driven Alpha
        # Dopamine > 0.7 starts pushing alpha up
        # Dopamine = 1.0 pushes alpha to ~0.8 (high chance of S2)
        dopamine_alpha = 0.0
        if dopamine > 0.6:
            dopamine_alpha = (dopamine - 0.6) * 2.0  # Maps 0.6-1.0 to 0.0-0.8
            
        # Combine signals: Max of entropy or dopamine drive
        raw_alpha = max(entropy_alpha, dopamine_alpha)
        
        # Asymmetric EMA smoothing
        if raw_alpha >= self._alpha:
            effective_smoothing = self.smoothing
        else:
            effective_smoothing = min(1.0, self.smoothing * 2.0)
        
        self._alpha = effective_smoothing * raw_alpha + (1.0 - effective_smoothing) * self._alpha
        
        reading = EntropyReading(
            entropy=entropy,
            alpha=self._alpha,
            token_position=self._token_count,
            dopamine=dopamine
        )
        self._readings.append(reading)
        
        return self._alpha
    
    @property
    def alpha(self) -> float:
        """Current gating value. 0 = SSM, 1 = Transformer."""
        return self._alpha
    
    @property
    def current_entropy(self) -> float:
        return self._entropy_history[-1] if self._entropy_history else 0.0
    
    @property
    def mean_entropy(self) -> float:
        if not self._entropy_history:
            return 0.0
        recent = self._entropy_history[-50:]
        return sum(recent) / len(recent)
    
    @property
    def entropy_variance(self) -> float:
        if len(self._entropy_history) < 2:
            return 0.0
        recent = self._entropy_history[-50:]
        mean = sum(recent) / len(recent)
        return sum((e - mean) ** 2 for e in recent) / len(recent)
    
    def set_threshold(self, threshold: float):
        """Dynamically update the entropy threshold."""
        self.threshold = max(0.1, min(5.0, threshold))
    
    def reset(self):
        """Reset the monitor for a new conversation."""
        self._alpha = 0.0
        self._entropy_history.clear()
        self._readings.clear()
        self._token_count = 0
    
    def get_stats(self) -> dict:
        return {
            "alpha": self._alpha,
            "current_entropy": self.current_entropy,
            "mean_entropy": self.mean_entropy,
            "entropy_variance": self.entropy_variance,
            "token_count": self._token_count,
            "threshold": self.threshold,
        }
