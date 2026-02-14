"""
Entropy Monitor - The Thalamus Proxy (Section 2.3)

Computes real-time token entropy from logits during generation.
Produces the gating scalar alpha that controls the balance between
System 1 (habitual) and System 2 (reflective).

When entropy is low: alpha -> 0 (System 1 dominates, habit mode)
When entropy is high: alpha -> 1 (System 2 activated, reflective mode)
"""

import logging
import math
from dataclasses import dataclass, field
from typing import List

import mlx.core as mx

logger = logging.getLogger(__name__)


@dataclass
class EntropyReading:
    """A single entropy measurement."""
    entropy: float
    alpha: float
    token_position: int


class EntropyMonitor:
    """
    Monitors token-level entropy to drive the dual-process gating mechanism.
    
    The entropy of the logit distribution measures the model's uncertainty.
    High entropy = uncertain = System 2 should engage.
    Low entropy = confident = System 1 can handle it.
    """
    
    def __init__(self, threshold: float = 2.0, smoothing: float = 0.5):
        """
        Args:
            threshold: Base entropy threshold above which System 2 activates.
                       Typical range: 1.0-4.0 (higher = less System 2 activation)
            smoothing: EMA smoothing factor for alpha. 0 = no smoothing, 1 = instant.
                       0.5 gives balanced tracking without excessive inertia.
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
        """
        Compute the Shannon entropy of a logit distribution.
        
        Args:
            logits: Raw logits from the model [vocab_size] or [1, vocab_size]
            
        Returns:
            Entropy in nats (natural log base)
        """
        # Check for NaNs in input logits
        if mx.isnan(logits).any():
            return 0.0

        # Flatten to 1D if needed
        if logits.ndim > 1:
            logits = logits.reshape(-1)
        
        # Compute entropy from the TOP-K logits only.
        #
        # With a 128K vocabulary, the full softmax is utterly dominated by
        # the peak token — thousands of irrelevant tokens with tiny logits
        # make the distribution appear maximally confident even when the
        # model is genuinely uncertain among its top candidates.
        #
        # By restricting to the top K logits we measure the "spread" among
        # actual candidates:
        #   - Easy token (one clear winner):  entropy ≈ 0.1-0.5
        #   - Hard token (several plausible):  entropy ≈ 1.5-3.5
        #
        # K=50 captures the realistic decision boundary while filtering
        # out the long tail of impossible tokens.
        top_k = min(50, logits.shape[0])
        top_indices = mx.argpartition(-logits, kth=top_k - 1)[:top_k]
        top_logits = logits[top_indices]
        
        # Softmax over only the top-K candidates
        probs = mx.softmax(top_logits, axis=-1)
        
        # Shannon entropy: H = -sum(p * log(p))
        log_probs = mx.log(probs + 1e-10)
        entropy = -mx.sum(probs * log_probs).item()
        
        if math.isnan(entropy):
            return 0.0
            
        return entropy
    
    def update(self, logits: mx.array) -> float:
        """
        Process a new token's logits and update the gating alpha.
        
        Args:
            logits: Raw logits for the current token position [vocab_size]
            
        Returns:
            The current alpha gating value [0, 1]
        """
        entropy = self.compute_entropy(logits)
        self._entropy_history.append(entropy)
        self._token_count += 1
        
        # Compute raw alpha from entropy
        # Sigmoid-like mapping: alpha = sigmoid((entropy - threshold) * scale)
        # This gives a smooth transition around the threshold
        
        # Adaptive thresholding: use 80th percentile of recent history after warmup
        effective_threshold = self.threshold
        if self._token_count > self._warmup_tokens:
            # Update adaptive threshold occasionally or use running stats
            # Simple approach: use recent history percentile
            recent = self._entropy_history[-100:]
            sorted_recent = sorted(recent)
            p80 = sorted_recent[int(len(sorted_recent) * 0.8)]
            # Blend configured threshold with observed behavior
            effective_threshold = (self.base_threshold + p80) / 2.0
            
        # Sigmoid transition around the threshold.
        # scale=3.0 gives a sharper transition centered on the threshold.
        #
        # Calibration with threshold=1.0:
        #   entropy=0.3  → raw_alpha ≈ 0.08  (very easy token, System 1)
        #   entropy=0.5  → raw_alpha ≈ 0.18  (easy token, mostly System 1)
        #   entropy=0.8  → raw_alpha ≈ 0.35  (moderate uncertainty)
        #   entropy=1.0  → raw_alpha = 0.50  (threshold crossing)
        #   entropy=1.3  → raw_alpha ≈ 0.71  (uncertain, System 2 engaging)
        #   entropy=1.5  → raw_alpha ≈ 0.82  (System 2 dominant)
        #   entropy=2.0  → raw_alpha ≈ 0.95  (highly uncertain)
        #
        # This gives a smoother ramp that engages System 2 more
        # progressively as entropy rises above the threshold.
        scale = 3.0
        raw_alpha = 1.0 / (1.0 + math.exp(-(entropy - effective_threshold) * scale))
        
        # Asymmetric EMA smoothing: rise slowly, decay fast.
        # When entropy spikes (raw_alpha > current alpha), we ramp up at
        # the configured smoothing rate — this prevents a single noisy
        # token from immediately firing System 2.
        # When entropy drops (raw_alpha < current alpha), we decay at
        # 2x the smoothing rate so alpha falls quickly back toward 0 —
        # this prevents the EMA from keeping alpha artificially elevated
        # after brief entropy spikes on easy prompts.
        if raw_alpha >= self._alpha:
            # Rising: use configured smoothing (conservative ramp-up)
            effective_smoothing = self.smoothing
        else:
            # Falling: decay faster so alpha doesn't linger
            effective_smoothing = min(1.0, self.smoothing * 2.0)
        
        self._alpha = effective_smoothing * raw_alpha + (1.0 - effective_smoothing) * self._alpha
        
        reading = EntropyReading(
            entropy=entropy,
            alpha=self._alpha,
            token_position=self._token_count,
        )
        self._readings.append(reading)
        
        return self._alpha
    
    @property
    def alpha(self) -> float:
        """Current gating value. 0 = System 1, 1 = System 2."""
        return self._alpha
    
    @property
    def current_entropy(self) -> float:
        """Most recent entropy reading."""
        return self._entropy_history[-1] if self._entropy_history else 0.0
    
    @property
    def mean_entropy(self) -> float:
        """Mean entropy over recent history."""
        if not self._entropy_history:
            return 0.0
        recent = self._entropy_history[-50:]  # Last 50 tokens
        return sum(recent) / len(recent)
    
    @property
    def entropy_variance(self) -> float:
        """Variance of recent entropy (used by Kalman Damper)."""
        if len(self._entropy_history) < 2:
            return 0.0
        recent = self._entropy_history[-50:]
        mean = sum(recent) / len(recent)
        return sum((e - mean) ** 2 for e in recent) / len(recent)
    
    def set_threshold(self, threshold: float):
        """
        Dynamically update the entropy threshold.
        
        Called by the Endocrine System to modulate System 2 activation:
        - Dopamine lowers threshold (more curious, System 2 activates easier)
        - Norepinephrine raises threshold (more rigid, System 1 dominates)
        
        Args:
            threshold: New entropy threshold value
        """
        self.threshold = max(0.1, min(5.0, threshold))
    
    def reset(self):
        """Reset the monitor for a new conversation."""
        self._alpha = 0.0
        self._entropy_history.clear()
        self._readings.clear()
        self._token_count = 0
    
    def get_stats(self) -> dict:
        """Get monitoring statistics."""
        return {
            "alpha": self._alpha,
            "current_entropy": self.current_entropy,
            "mean_entropy": self.mean_entropy,
            "entropy_variance": self.entropy_variance,
            "token_count": self._token_count,
            "threshold": self.threshold,
        }
