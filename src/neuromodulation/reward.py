"""
Reward Signal Processing

Implements dopamine-like modulation of memory consolidation.
User feedback (+1.0 good, -1.0 bad) affects:
1. Memory importance (affects forgetting/retention)
2. Training priority during sleep
3. Consolidation decisions

This is the user-facing neuromodulation system.
"""

import logging
from typing import Optional, Dict, Any, TYPE_CHECKING

if TYPE_CHECKING:
    from src.memory.hippocampus import Hippocampus
    from src.memory.consolidation import ConsolidationManager

logger = logging.getLogger(__name__)


class RewardSignal:
    """
    Dopamine-like modulation of memory consolidation.
    
    Tracks the most recent generation and allows the user to
    provide feedback that affects memory importance.
    
    Usage:
        reward_signal = RewardSignal(hippocampus, consolidation_manager)
        
        # After each generation:
        episode_id = consolidation_manager.process_interaction(...)
        reward_signal.register_generation(episode_id)
        
        # When user provides feedback:
        reward_signal.apply_feedback(1.0)   # positive
        reward_signal.apply_feedback(-1.0)  # negative
    """
    
    def __init__(self, 
                 hippocampus: 'Hippocampus',
                 consolidation_manager: Optional['ConsolidationManager'] = None):
        """
        Args:
            hippocampus: Memory storage for updating episode metadata
            consolidation_manager: Optional, for getting last stored episode ID
        """
        self.hippocampus = hippocampus
        self.consolidation_manager = consolidation_manager
        
        # Track the most recent episode for feedback
        self.pending_episode_id: Optional[str] = None
        
        # Statistics
        self.total_positive = 0
        self.total_negative = 0
        self.total_neutral = 0
        
        logger.info("RewardSignal initialized")
    
    def register_generation(self, episode_id: Optional[str]):
        """
        Track the most recent episode for feedback.
        
        Called after each generation, regardless of whether the
        episode was stored (episode_id may be None if below surprise threshold).
        
        Args:
            episode_id: The episode ID if stored, None otherwise
        """
        self.pending_episode_id = episode_id
        if episode_id:
            logger.debug(f"Registered episode {episode_id} for potential feedback")
    
    def apply_feedback(self, rating: float) -> bool:
        """
        Apply user feedback to the most recent episode.
        
        Args:
            rating: Feedback value, typically:
                    +1.0 = positive ("good response")
                    -1.0 = negative ("bad response")
                     0.0 = neutral (no effect)
                    Values are clamped to [-1.0, 1.0]
        
        Returns:
            True if feedback was applied successfully
        """
        # Clamp rating to valid range
        rating = max(-1.0, min(1.0, rating))
        
        # Try to get pending episode ID
        episode_id = self.pending_episode_id
        
        # Fallback: get from consolidation manager
        if not episode_id and self.consolidation_manager:
            episode_id = self.consolidation_manager.get_last_stored_episode_id()
        
        if not episode_id:
            logger.warning("No pending episode to apply feedback to")
            return False
        
        # Update the episode's reward in ChromaDB
        success = self.hippocampus.update_episode_metadata(
            episode_id, 
            {"reward": rating}
        )
        
        if success:
            # Update statistics
            if rating > 0:
                self.total_positive += 1
            elif rating < 0:
                self.total_negative += 1
            else:
                self.total_neutral += 1
            
            logger.info(f"Applied feedback {rating:+.1f} to episode {episode_id}")
            
            # Clear pending episode after feedback
            self.pending_episode_id = None
            
        return success
    
    def apply_feedback_by_id(self, episode_id: str, rating: float) -> bool:
        """
        Apply feedback to a specific episode by ID.
        
        Args:
            episode_id: The episode to update
            rating: Feedback value [-1.0, 1.0]
        
        Returns:
            True if feedback was applied successfully
        """
        rating = max(-1.0, min(1.0, rating))
        
        success = self.hippocampus.update_episode_metadata(
            episode_id,
            {"reward": rating}
        )
        
        if success:
            if rating > 0:
                self.total_positive += 1
            elif rating < 0:
                self.total_negative += 1
            else:
                self.total_neutral += 1
            
            logger.info(f"Applied feedback {rating:+.1f} to episode {episode_id}")
        
        return success
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get feedback statistics.
        
        Returns:
            Dict with positive/negative/neutral counts and ratio
        """
        total = self.total_positive + self.total_negative + self.total_neutral
        return {
            "total_feedback": total,
            "positive": self.total_positive,
            "negative": self.total_negative,
            "neutral": self.total_neutral,
            "positive_ratio": self.total_positive / total if total > 0 else 0.0,
            "pending_episode": self.pending_episode_id
        }
    
    def has_pending_feedback(self) -> bool:
        """Check if there's an episode waiting for feedback."""
        return self.pending_episode_id is not None


def parse_feedback_command(command: str) -> Optional[float]:
    """
    Parse a feedback command string into a rating.
    
    Args:
        command: User input like "/feedback good", "/feedback bad", etc.
    
    Returns:
        Rating value or None if not a valid feedback command
    """
    parts = command.strip().lower().split()
    
    if len(parts) < 2 or parts[0] != "/feedback":
        return None
    
    feedback_word = parts[1]
    
    # Map common words to ratings
    rating_map = {
        # Positive
        "good": 1.0,
        "great": 1.0,
        "excellent": 1.0,
        "helpful": 1.0,
        "correct": 1.0,
        "yes": 1.0,
        "+1": 1.0,
        "1": 1.0,
        
        # Negative
        "bad": -1.0,
        "wrong": -1.0,
        "unhelpful": -1.0,
        "incorrect": -1.0,
        "no": -1.0,
        "-1": -1.0,
        
        # Neutral
        "ok": 0.0,
        "okay": 0.0,
        "neutral": 0.0,
        "0": 0.0,
    }
    
    if feedback_word in rating_map:
        return rating_map[feedback_word]
    
    # Try parsing as a number
    try:
        value = float(feedback_word)
        return max(-1.0, min(1.0, value))
    except ValueError:
        return None
