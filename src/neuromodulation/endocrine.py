"""
Endocrine System - Global State Persistence (Section 3.6 & 8.2)

Biological brains do not reset their emotional state after every sentence.
Hormones like cortisol and dopamine persist in the bloodstream, creating
a "Context Window of Mood" that biases future interactions.

This module implements the Simulated Neurotransmitter Vector (SNV):
    E_t = (E_{t-1} * λ) + V_amygdala

Four Hormonal Axes (Mark III):
- Dopamine (Curiosity / Reward Prediction):
    Trigger: Positive valence spikes.
    Effect: Increases temperature (exploration), lowers entropy threshold
    for System 2 activation. High dopamine = creative, inquisitive.

- Cortisol (Stress / Alertness) [formerly Norepinephrine]:
    Trigger: Negative valence or high gradient "pain."
    Effect: Decreases temperature (exploitation), forces System 1 rigid
    adherence. High cortisol = terse, literal, defensive.

- Serotonin (Satiety / Ego Stability):
    Trigger: Consistent low-entropy successful predictions.
    Effect: Modulates satisfaction. High serotonin = calm.
    Opponent: Depleted by high Dopamine.

- Oxytocin (Trust / Identity Permeability):
    Trigger: Positive interaction with trusted user.
    Effect: Relaxes the Ego Barrier (lowers KL penalty).
    Opponent: Blocked by high Cortisol.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Dict, Any

logger = logging.getLogger(__name__)


@dataclass
class EndocrineState:
    """Snapshot of the current hormonal state."""
    dopamine: float = 0.0
    cortisol: float = 0.0
    serotonin: float = 0.5  # Baseline: balanced
    oxytocin: float = 0.0
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dopamine": round(self.dopamine, 4),
            "cortisol": round(self.cortisol, 4),
            "serotonin": round(self.serotonin, 4),
            "oxytocin": round(self.oxytocin, 4),
        }


class EndocrineSystem:
    """
    The Simulated Neurotransmitter Vector (SNV).

    Maintains a persistent global mood vector that carries over across
    inference steps, decaying slowly like biological hormones.

    E_t = (E_{t-1} * λ) + V_amygdala

    The SNV modulates:
    - Generation temperature (dopamine ↑ temp, cortisol ↓ temp)
    - Entropy threshold for System 2 activation (dopamine ↓, cortisol ↑)
    - KL penalty weight for ego anchoring (oxytocin ↓ penalty when high)
    - Memorability threshold (dopamine ↓ threshold = more receptive)
    """

    def __init__(
        self,
        decay: float = 0.995,
        dopamine_sensitivity: float = 0.3,
        cortisol_sensitivity: float = 0.3,
        oxytocin_sensitivity: float = 0.1,
        serotonin_boost: float = 0.05,
        serotonin_drain: float = 0.02,
        opponent_drain_rate: float = 0.05,
        base_temperature: float = 0.7,
        base_entropy_threshold: float = 2.0,
        base_kl_penalty: float = 0.1,
        # Backward compatibility args (ignored but kept to prevent init errors)
        norepinephrine_sensitivity: float = 0.0, 
    ):
        """
        Args:
            decay: λ — metabolic half-life decay factor per step
            dopamine_sensitivity: How much positive valence drives dopamine
            cortisol_sensitivity: How much negative valence drives cortisol
            oxytocin_sensitivity: How much trust drives oxytocin
            serotonin_boost: How much consistent success boosts serotonin
            serotonin_drain: How much failure drains serotonin
            opponent_drain_rate: Rate at which opponent hormones deplete each other
            base_temperature: Default generation temperature
            base_entropy_threshold: Default entropy threshold
            base_kl_penalty: Default KL penalty weight
        """
        self.decay = decay
        self.dopamine_sensitivity = dopamine_sensitivity
        self.cortisol_sensitivity = cortisol_sensitivity
        self.oxytocin_sensitivity = oxytocin_sensitivity
        self.serotonin_boost = serotonin_boost
        self.serotonin_drain = serotonin_drain
        self.opponent_drain_rate = opponent_drain_rate

        # Base parameters (unmodulated)
        self.base_temperature = base_temperature
        self.base_entropy_threshold = base_entropy_threshold
        self.base_kl_penalty = base_kl_penalty

        # SNV State Vector
        self._dopamine: float = 0.0        # [0, 1] Curiosity / Reward
        self._cortisol: float = 0.0        # [0, 1] Stress / Alertness
        self._serotonin: float = 0.5       # [0, 1] Satiety / Ego Stability
        self._oxytocin: float = 0.0        # [0, 1] Trust / Plasticity

        # Statistics
        self._update_count: int = 0
        self._last_valence: float = 0.0

        logger.info(
            f"EndocrineSystem initialized (decay={decay}, "
            f"base_temp={base_temperature}, base_entropy_thresh={base_entropy_threshold})"
        )

    def update(
        self,
        salience: float,
        valence: float,
        gradient_pain: float = 0.0,
        avg_entropy: float = 0.0,
        is_trauma: bool = False,
    ):
        """
        Update the SNV based on the amygdala vector and gradient signals.

        Args:
            salience: Amygdala intensity σ ∈ [0, 1]
            valence: Interaction valence ν ∈ [-1, +1]
            gradient_pain: Normalized gradient magnitude (proprioceptive pain)
            avg_entropy: Average entropy of the generation
            is_trauma: Whether a trauma spike was detected
        """
        # Step 1: Decay existing levels (metabolic half-life)
        self._dopamine *= self.decay
        self._cortisol *= self.decay
        self._oxytocin *= self.decay
        # Serotonin decays toward baseline (0.5)
        self._serotonin = 0.5 + (self._serotonin - 0.5) * self.decay

        # Step 2: Dopamine — driven by positive valence spikes
        if valence > 0:
            self._dopamine += salience * valence * self.dopamine_sensitivity

        # Step 3: Cortisol — driven by negative valence or gradient pain
        if valence < 0:
            self._cortisol += salience * abs(valence) * self.cortisol_sensitivity
        if is_trauma:
            self._cortisol += 0.5  # Trauma is a large stress spike
        
        if gradient_pain > 1.5:
            excess_pain = gradient_pain - 1.5
            self._cortisol += min(excess_pain * 0.1, 0.2)

        # Step 4: Serotonin — driven by consistent low-entropy success
        entropy_threshold = self.base_entropy_threshold
        if avg_entropy < entropy_threshold and valence >= 0 and not is_trauma:
            self._serotonin += self.serotonin_boost
        elif is_trauma or (valence < -0.5 and salience > 0.5):
            self._serotonin -= self.serotonin_drain
            
        # Step 5: Oxytocin - driven by positive interactions (simplified trust model)
        # In a full model, this would depend on "Trust(User)"
        if valence > 0.5:
            self._oxytocin += 0.05 * self.oxytocin_sensitivity

        # Step 6: Opponent Dynamics (Section 8.2)
        # Dopamine depletes Serotonin
        self._serotonin -= self._dopamine * self.opponent_drain_rate
        
        # Oxytocin counters Cortisol, but Cortisol blocks Oxytocin
        # If stress is high, trust drops
        self._oxytocin = max(0, self._oxytocin - self._cortisol * self.opponent_drain_rate)
        
        # Step 7: Clamp all values to valid ranges
        self._dopamine = max(0.0, min(1.0, self._dopamine))
        self._cortisol = max(0.0, min(1.0, self._cortisol))
        self._serotonin = max(0.0, min(1.0, self._serotonin))
        self._oxytocin = max(0.0, min(1.0, self._oxytocin))

        self._update_count += 1
        self._last_valence = valence

        logger.debug(
            f"SNV updated: DA={self._dopamine:.3f}, CORT={self._cortisol:.3f}, "
            f"5HT={self._serotonin:.3f}, OXY={self._oxytocin:.3f}"
        )

    def apply_user_feedback(self, rating: float):
        """
        Apply user feedback as an external reward/aversive signal.
        """
        if rating > 0:
            self._dopamine += rating * 0.2
            self._serotonin += rating * 0.05
            self._oxytocin += rating * 0.1
        elif rating < 0:
            self._cortisol += abs(rating) * 0.2
            self._serotonin -= abs(rating) * 0.05
            self._oxytocin -= abs(rating) * 0.1

        self._dopamine = max(0.0, min(1.0, self._dopamine))
        self._cortisol = max(0.0, min(1.0, self._cortisol))
        self._serotonin = max(0.0, min(1.0, self._serotonin))
        self._oxytocin = max(0.0, min(1.0, self._oxytocin))

    # ─── Modulation Effects ────────────────────────────────────────────

    @property
    def temperature(self) -> float:
        """
        Modulated generation temperature.
        Dopamine INCREASES, Cortisol DECREASES.
        """
        modifier = (self._dopamine * 0.3) - (self._cortisol * 0.3)
        temp = self.base_temperature + modifier
        return max(0.1, min(1.5, temp))

    @property
    def entropy_threshold(self) -> float:
        """
        Modulated entropy threshold for System 2 activation.
        Dopamine LOWERS (curious), Cortisol RAISES (rigid).
        """
        modifier = -(self._dopamine * 0.5) + (self._cortisol * 0.5)
        threshold = self.base_entropy_threshold + modifier
        return max(0.5, min(5.0, threshold))

    @property
    def kl_penalty_weight(self) -> float:
        """
        Modulated KL penalty weight for ego anchoring.
        High Oxytocin → LOWER penalty (permeable identity).
        High Serotonin → LOWER penalty (secure).
        """
        # Oxytocin is the primary driver for identity permeability in Mark III
        # Serotonin also contributes to stability
        
        # Baseline penalty
        penalty = self.base_kl_penalty
        
        # Oxytocin reduces penalty (trust allows change)
        penalty *= (1.0 - self._oxytocin * 0.8) 
        
        # Serotonin stabilizes (prevents erratic shifts, but high serotonin allows safe exploration)
        # Let's say high serotonin keeps it near baseline, low serotonin raises it (insecurity)
        if self._serotonin < 0.3:
            penalty *= 1.5
            
        return max(self.base_kl_penalty * 0.1, min(self.base_kl_penalty * 3.0, penalty))

    @property
    def memorability_modifier(self) -> float:
        """
        Modulates the memorability threshold.
        High dopamine → LOWER threshold (receptive).
        High cortisol → HIGHER threshold (selective).
        """
        modifier = 1.0 - (self._dopamine * 0.3) + (self._cortisol * 0.2)
        return max(0.5, min(1.5, modifier))

    # ─── State Access ──────────────────────────────────────────────────

    @property
    def state(self) -> EndocrineState:
        """Current hormonal state snapshot."""
        return EndocrineState(
            dopamine=self._dopamine,
            cortisol=self._cortisol,
            serotonin=self._serotonin,
            oxytocin=self._oxytocin,
        )

    @property
    def dopamine(self) -> float:
        return self._dopamine

    @property
    def cortisol(self) -> float:
        return self._cortisol
        
    @property
    def norepinephrine(self) -> float:
        """Alias for backward compatibility"""
        return self._cortisol

    @property
    def serotonin(self) -> float:
        return self._serotonin
        
    @property
    def oxytocin(self) -> float:
        return self._oxytocin

    def on_new_conversation(self):
        """
        Partial reset on new conversation.
        """
        context_switch_decay = 0.7
        self._dopamine *= context_switch_decay
        self._cortisol *= context_switch_decay
        self._oxytocin *= context_switch_decay
        self._serotonin = 0.5 + (self._serotonin - 0.5) * context_switch_decay
        logger.info(f"Endocrine context switch: DA={self._dopamine:.3f}, "
                    f"CORT={self._cortisol:.3f}, 5HT={self._serotonin:.3f}")

    def get_stats(self) -> Dict[str, Any]:
        """Get endocrine statistics for monitoring."""
        return {
            "dopamine": round(self._dopamine, 4),
            "cortisol": round(self._cortisol, 4),
            "serotonin": round(self._serotonin, 4),
            "oxytocin": round(self._oxytocin, 4),
            "modulated_temperature": round(self.temperature, 4),
            "modulated_entropy_threshold": round(self.entropy_threshold, 4),
            "modulated_kl_penalty": round(self.kl_penalty_weight, 4),
            "memorability_modifier": round(self.memorability_modifier, 4),
            "base_temperature": self.base_temperature,
            "base_entropy_threshold": self.base_entropy_threshold,
            "base_kl_penalty": self.base_kl_penalty,
            "update_count": self._update_count,
            "last_valence": round(self._last_valence, 4),
        }


def derive_valence(
    kalman_error: float = 0.0,
    kalman_confidence: float = 0.5,
    kalman_gain: float = 0.0,
    is_trauma: bool = False,
    user_feedback: float = 0.0,
) -> float:
    """
    Derive a valence signal from existing system signals.
    """
    if user_feedback != 0.0:
        return max(-1.0, min(1.0, user_feedback))

    if is_trauma:
        return -1.0

    error_valence = 1.0 - 2.0 * min(1.0, kalman_error / 3.0)

    if kalman_gain > 0.5:
        error_valence += 0.2

    if kalman_error > 1.0 and kalman_confidence > 0.7:
        error_valence -= 0.3

    return max(-1.0, min(1.0, error_valence))
