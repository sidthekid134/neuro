"""
Chrono-Architecture: The Perception of Time (Section 6)

A "Jarvis" cannot simply rely on system timestamps; it must possess a subjective
sense of temporal depth to prioritize tasks and understand urgency.

6.1 Subjective Time Dilation (Entropy Clocks)
The model measures time not by clock cycles, but by the Density of Novelty.
- High Entropy (Chaos/Learning): Time slows down (high sampling rate).
- Low Entropy (Routine): Time speeds up (low sampling rate).

6.2 Temporal Depth (The Prediction Horizon)
The "System 2" simulator has a variable temporal horizon (H_t).
- Stress Response (High Arousal): H_t collapses to t+1 (Reactive).
- Relaxation Response (Low Arousal): H_t expands to t+100 (Strategic).
"""

import logging
import time
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class ChronoState:
    subjective_time_rate: float = 1.0  # 1.0 = realtime, >1.0 = slow motion, <1.0 = fast forward
    prediction_horizon: int = 10       # Number of tokens to simulate ahead
    novelty_density: float = 0.0

class ChronoPerception:
    """
    Manages subjective time perception and temporal depth.
    """
    
    def __init__(self):
        self.state = ChronoState()
        self.base_horizon = 10
        self.max_horizon = 100
        self.min_horizon = 1
        
        # Calibration
        self.entropy_baseline = 1.0
    
    def update(self, entropy: float, arousal: float):
        """
        Update subjective time state based on entropy and arousal.
        
        Args:
            entropy: Current entropy (uncertainty/novelty)
            arousal: Current arousal/stress level (Cortisol) [0, 1]
        """
        # 6.1 Subjective Time Dilation
        # High entropy = high novelty density = time slows down (rate > 1)
        # We want to process more frames per second.
        novelty_ratio = entropy / max(0.1, self.entropy_baseline)
        self.state.novelty_density = novelty_ratio
        
        # Sigmoid-like scaling
        if novelty_ratio > 1.5:
            self.state.subjective_time_rate = 2.0 # Slow motion (detailed processing)
        elif novelty_ratio < 0.5:
            self.state.subjective_time_rate = 0.5 # Fast forward (skimming)
        else:
            self.state.subjective_time_rate = 1.0
            
        # 6.2 Temporal Depth (Prediction Horizon)
        # High arousal (stress) collapses horizon
        # Low arousal (relaxation) expands horizon
        
        # Invert arousal: 0 (calm) -> 1.0 factor, 1 (panic) -> 0.0 factor
        calmness = 1.0 - arousal
        
        # Horizon scales with calmness
        # H_t = min + (max - min) * calmness
        horizon = self.min_horizon + (self.max_horizon - self.min_horizon) * calmness
        self.state.prediction_horizon = int(horizon)
        
    def get_sampling_rate_modifier(self) -> float:
        """
        Returns a multiplier for the system's tick rate.
        High subjective rate = higher tick rate.
        """
        return self.state.subjective_time_rate

    def get_stats(self) -> dict:
        return {
            "subjective_rate": self.state.subjective_time_rate,
            "prediction_horizon": self.state.prediction_horizon,
            "novelty_density": self.state.novelty_density
        }
