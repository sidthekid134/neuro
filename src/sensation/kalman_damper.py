"""
Kalman Gain Damper - The Physics of Queasiness (Section 3.2)

"Queasiness" (Q) is the signal that drives learning - a mismatch between
the internal map and external reality. However, not all error signals
should drive plasticity.

The Kalman Gain Damper implements a dynamic gain coefficient (K) that
modulates the learning rate based on internal confidence variance:

- High Error + Low Confidence: The model knows it is confused.
  K ≈ 1. The system opens the gate to massive structural change (Learning).
  
- High Error + High Confidence: The model is sure, but the data is wrong.
  K ≈ 0. The system treats the input as Noise and rejects the update.

Confidence is derived from intra-generation entropy variance: when per-token
entropy fluctuates wildly within a single response (e.g. some tokens are
confident, others are uncertain), the model is genuinely confused.  When
entropy is uniformly low (easy prompt) or uniformly moderate (fluent on
a well-understood topic), confidence stays high and the gate stays closed.
"""

import logging
import math
from dataclasses import dataclass
from typing import List, Optional

logger = logging.getLogger(__name__)


@dataclass
class QueasinessSignal:
    """The Q signal - represents the mismatch between map and territory."""
    error: float           # Prediction error magnitude
    confidence: float      # Model's confidence (inverse of entropy variance)
    kalman_gain: float     # K coefficient [0, 1]
    effective_lr: float    # base_lr * K
    should_learn: bool     # Whether the signal warrants learning
    is_noise: bool         # Whether the signal is likely noise


class KalmanDamper:
    """
    Modulates learning rate based on the interplay between error and confidence.
    
    The key insight: not all surprise should trigger adaptation. If the model
    is very confident and encounters high error, the input is likely noise
    or adversarial. If the model is already uncertain and encounters error,
    it should learn aggressively.
    
    Confidence is computed from intra-generation entropy variance (how stable
    is uncertainty within the current response) blended with a cross-generation
    EMA (how much has uncertainty been shifting across interactions).
    """
    
    def __init__(self, 
                 base_lr: float = 1e-6,
                 confidence_decay: float = 0.95,
                 learning_threshold: float = 0.3):
        """
        Args:
            base_lr: Base learning rate for TTT updates
            confidence_decay: EMA decay for cross-generation tracking
            learning_threshold: Minimum K value to trigger learning
        """
        self.base_lr = base_lr
        self.confidence_decay = confidence_decay
        self.learning_threshold = learning_threshold
        
        # Running statistics (cross-generation EMA)
        self._entropy_ema: float = 0.0          # EMA of per-generation mean entropy
        self._entropy_var_ema: float = 0.0       # EMA of intra-generation variance
        self._error_ema: float = 0.0             # EMA of prediction error
        self._initialized: bool = False
        
        # Last intra-generation variance (for confidence calculation)
        self._last_intra_var: float = 0.0
        
        self._update_count: int = 0
        self._learn_count: int = 0
        self._reject_count: int = 0
        
        logger.info(f"KalmanDamper initialized (base_lr={base_lr}, "
                    f"confidence_decay={confidence_decay})")
    
    def update(self, entropies: List[float], prediction_error: float) -> QueasinessSignal:
        """
        Process per-token entropy data from a generation and compute the Kalman Gain.
        
        Uses intra-generation entropy variance as the primary confidence signal:
        high variance within a response means the model oscillates between
        confident and uncertain tokens — genuine confusion.  Low variance means
        either uniformly confident (easy prompt) or uniformly uncertain (hard
        but fluent) — in both cases the model has a stable internal state.
        
        Args:
            entropies: Per-token entropy values from the generation
            prediction_error: Average prediction error (NLL) for the generation
            
        Returns:
            QueasinessSignal with the computed K coefficient and effective learning rate
        """
        self._update_count += 1
        
        # Compute intra-generation statistics from per-token data
        if len(entropies) > 1:
            avg_entropy = sum(entropies) / len(entropies)
            intra_var = sum((e - avg_entropy) ** 2 for e in entropies) / len(entropies)
        elif len(entropies) == 1:
            avg_entropy = entropies[0]
            intra_var = 0.0
        else:
            avg_entropy = 0.0
            intra_var = 0.0
        
        self._last_intra_var = intra_var
        
        # Initialize on first call
        if not self._initialized:
            self._entropy_ema = avg_entropy
            self._error_ema = prediction_error
            self._entropy_var_ema = intra_var
            self._initialized = True
        
        # Update cross-generation EMA
        self._entropy_ema = (
            self.confidence_decay * self._entropy_ema +
            (1 - self.confidence_decay) * avg_entropy
        )
        
        # Track intra-generation variance across generations
        self._entropy_var_ema = (
            self.confidence_decay * self._entropy_var_ema +
            (1 - self.confidence_decay) * intra_var
        )
        
        # Error EMA
        self._error_ema = (
            self.confidence_decay * self._error_ema +
            (1 - self.confidence_decay) * prediction_error
        )
        
        # Compute confidence from INTRA-generation entropy variance.
        # Use the max of the current generation's variance and the EMA,
        # so a single highly-variable generation immediately drops confidence
        # rather than being smoothed away over multiple interactions.
        effective_var = max(intra_var, self._entropy_var_ema)
        
        # Scaling factor: intra-generation variance of ~0.3 should drop
        # confidence to ~0.25, variance of ~0.1 → confidence ~0.5,
        # variance of ~0.01 → confidence ~0.91.
        confidence = 1.0 / (1.0 + 10.0 * effective_var)
        
        # Compute Kalman Gain K
        # K = error * (1 - confidence)
        # High error + low confidence -> K near 1 (learn)
        # High error + high confidence -> K near 0 (reject as noise)
        # Low error -> K near 0 regardless (nothing to learn)
        normalized_error = min(prediction_error / (self._error_ema + 1e-10), 3.0)  # Cap at 3x average
        
        # Confidence-gated component
        confidence_gated = normalized_error * (1.0 - confidence)
        
        # Error-only component: high error alone should contribute some gain.
        # This ensures we learn from high-surprise factual errors even if
        # confidence is high. Kicks in at 1.2x baseline with a 0.5 multiplier
        # so that a 2x error gives error_only=0.4, exceeding the 0.3 threshold.
        error_only = max(0.0, (normalized_error - 1.2) * 0.5)
        
        # Entropy-level component: even with low variance, sustained high
        # average entropy indicates the model is in unfamiliar territory.
        # This adds a small gain contribution when entropy is well above
        # the historical baseline, preventing K=0 when the model is
        # uniformly uncertain (low variance but high entropy).
        entropy_excess = max(0.0, avg_entropy - self._entropy_ema * 1.3)
        entropy_component = min(0.4, entropy_excess * 0.3)
        
        # Blend: primarily confidence-gated, but error or entropy can break through
        kalman_gain = min(1.0, max(confidence_gated, error_only, entropy_component))
        
        # Compute effective learning rate
        effective_lr = self.base_lr * kalman_gain
        
        # Determine if this warrants learning or is noise
        should_learn = kalman_gain >= self.learning_threshold
        is_noise = prediction_error > self._error_ema * 2.0 and confidence > 0.7
        
        if should_learn:
            self._learn_count += 1
        if is_noise:
            self._reject_count += 1
        
        signal = QueasinessSignal(
            error=prediction_error,
            confidence=confidence,
            kalman_gain=kalman_gain,
            effective_lr=effective_lr,
            should_learn=should_learn,
            is_noise=is_noise,
        )
        
        logger.debug(
            f"Kalman: error={prediction_error:.4f}, confidence={confidence:.3f}, "
            f"K={kalman_gain:.3f}, effective_lr={effective_lr:.2e}, "
            f"intra_var={intra_var:.4f}, entropy_excess={entropy_excess:.3f}, "
            f"learn={should_learn}, noise={is_noise}"
        )
        
        return signal
    
    @property
    def current_confidence(self) -> float:
        """Current model confidence (inverse of scaled entropy variance)."""
        effective_var = max(self._last_intra_var, self._entropy_var_ema)
        return 1.0 / (1.0 + 10.0 * effective_var)
    
    @property
    def current_error_baseline(self) -> float:
        """Current baseline prediction error (EMA)."""
        return self._error_ema
    
    def get_stats(self) -> dict:
        return {
            "update_count": self._update_count,
            "learn_count": self._learn_count,
            "reject_count": self._reject_count,
            "learn_rate": self._learn_count / self._update_count if self._update_count > 0 else 0,
            "current_confidence": self.current_confidence,
            "error_baseline": self._error_ema,
            "entropy_ema": self._entropy_ema,
            "entropy_variance_ema": self._entropy_var_ema,
            "last_intra_variance": self._last_intra_var,
        }
