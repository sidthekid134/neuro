"""
The "Jarvis" Protocol: Theory of Mind (Section 4)

A true companion does not just process text; it models the user.

4.1 The User State Matrix (M_user)
The system maintains a dynamic probabilistic model of the user:
- Current State: (e.g., "User is Stressed," "User is in Deep Work").
- Goal State: (e.g., "User wants to complete code," "User wants to vent").

4.2 Narrative Relevance Filtering (Dynamic Gating)
Instead of remembering everything, the system uses Narrative Relevance with a
Dynamic Gating Threshold (tau).

The Dynamic Aperture:
    tau ~= Fatigue (L_t) / (Curiosity (D_t) * Trust (O_t))
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)

@dataclass
class UserState:
    current_state: str = "neutral"
    goal_state: str = "unknown"
    stress_level: float = 0.0  # 0-1 estimated user stress
    cognitive_load: float = 0.0 # 0-1 estimated user load
    confidence: float = 0.0    # how sure we are

class UserStateMatrix:
    """
    M_user — dynamic probabilistic model of the user.
    """
    
    def __init__(self):
        self.state = UserState()
        
    def update(self, interaction_signals: Dict[str, Any]):
        """
        Update user model from endocrine/entropy/content signals.
        
        Args:
            interaction_signals: Dict containing:
                - user_input: str
                - sentiment: float
                - complexity: float
        """
        # Placeholder logic for now - in a real system this would use an LLM classifier
        # or heuristics based on input length, speed, sentiment.
        
        # Simple heuristic:
        # Short, negative input -> Stressed
        # Long, complex input -> Deep Work
        
        # We can also infer from the model's own endocrine reaction (mirror neurons)
        # If the model feels "cortisol" spike, the user might be stressed.
        pass

    def get_narrative_relevance_tau(
        self, 
        fatigue: float, 
        curiosity: float, 
        trust: float
    ) -> float:
        """
        Calculate the Dynamic Gating Threshold (tau).
        
        tau ~= Fatigue / (Curiosity * Trust)
        
        - High Curiosity/Trust (low tau): "Sponge Mode" — record minor details
        - High Fatigue/Stress (high tau): "Survival Mode" — only critical directives pass
        
        Args:
            fatigue: Metabolic Load (normalized 0-1)
            curiosity: Dopamine level (0-1)
            trust: Oxytocin level (0-1)
        """
        # Avoid division by zero
        denominator = max(0.01, curiosity * trust)
        
        # Fatigue is metabolic load. Let's assume input is 0-1.
        numerator = max(0.1, fatigue)
        
        tau = numerator / denominator
        
        # Clamp to reasonable range for memorability threshold multiplier
        # Base threshold is usually around 1.0
        # If tau is low (0.1), we remember everything (threshold * 0.1)
        # If tau is high (10.0), we remember nothing (threshold * 10.0)
        
        return max(0.1, min(10.0, tau))

    def get_state(self) -> Dict[str, Any]:
        return {
            "current_state": self.state.current_state,
            "goal_state": self.state.goal_state,
            "stress_level": self.state.stress_level,
        }
