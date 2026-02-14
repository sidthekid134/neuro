import logging
import time
import uuid
from typing import Optional, List
from src.memory.schemas import EpisodicMemory, MemoryBuffer
from src.memory.hippocampus import Hippocampus
from src.memory.config import (
    MEMORY_SIZE_THRESHOLD_MB, 
    CONSOLIDATION_INTERVAL_HOURS, 
    MEMORABILITY_THRESHOLD,
    WEIGHT_SURPRISE,
    WEIGHT_SALIENCE,
    WEIGHT_GRADIENT_DEFICIT,
    WEIGHT_KALMAN_UNCERTAINTY
)
from src.memory.forgetting import calculate_importance

logger = logging.getLogger(__name__)


class ConsolidationManager:
    """
    Manages the consolidation of memories from the buffer to long-term storage (Hippocampus).
    Handles sleep cycle triggers based on memory pressure.
    
    Now uses a multi-signal memorability gate (Amygdala-inspired) instead of just surprise.
    """
    
    def __init__(self, hippocampus: Hippocampus):
        self.hippocampus = hippocampus
        self.buffer = MemoryBuffer()
        self.running_token_count = 0
        
        # Track last stored episode for reward system (Phase 4)
        self.last_stored_episode_id: Optional[str] = None

    def should_consolidate(self) -> bool:
        """
        Determines if consolidation should happen based on buffer size or time.
        """
        current_size_mb = self.hippocampus.get_buffer_size_mb()
        if current_size_mb > MEMORY_SIZE_THRESHOLD_MB:
            return True
            
        time_since_last = time.time() - self.buffer.last_consolidation_time
        if time_since_last > (CONSOLIDATION_INTERVAL_HOURS * 3600):
            return True
            
        return False

    def process_interaction(self, 
                          interaction_text: str, 
                          surprise_score: float, 
                          tokens_generated: int, 
                          embedding: Optional[List[float]] = None,
                          reward: float = 0.0,
                          salience: float = 0.0,
                          gradient_deficit_magnitude: float = 0.0,
                          kalman_confidence: float = 0.5,
                          dynamic_threshold_tau: float = 1.0,
                          dopamine: float = 0.5) -> tuple[Optional[str], float]:
        """
        Evaluates an interaction and stores it if it meets the memorability threshold.
        
        Args:
            dopamine: Current dopamine level [0, 1] (for forgetting curve)
        """
        self.running_token_count += tokens_generated
        
        # Compute composite memorability score
        memorability = (
            surprise_score * WEIGHT_SURPRISE +
            salience * WEIGHT_SALIENCE +
            gradient_deficit_magnitude * WEIGHT_GRADIENT_DEFICIT +
            (1.0 - kalman_confidence) * WEIGHT_KALMAN_UNCERTAINTY
        )
        
        # Apply dynamic gating threshold (tau)
        effective_threshold = MEMORABILITY_THRESHOLD * dynamic_threshold_tau
        
        if memorability > effective_threshold:
            current_time = time.time()
            
            # Calculate initial importance (new memories start strong)
            # We use memorability as the base strength instead of just surprise
            initial_importance = calculate_importance(
                surprise=memorability, # Use memorability as the "surprise" factor
                retrieval_count=0,
                age_hours=0.0,
                salience=salience,
                dopamine=dopamine,
                reward=reward
            )
            
            episode = EpisodicMemory(
                id=str(uuid.uuid4()),
                interaction_text=interaction_text,
                surprise_score=surprise_score,
                tokens_generated=tokens_generated,
                embedding=embedding,
                timestamp=current_time,
                importance=initial_importance,
                retrieval_count=0,
                last_retrieved=0.0,
                reward=reward
            )
            
            # Include extended metadata for ChromaDB storage
            episode.metadata["importance"] = initial_importance
            episode.metadata["memorability"] = memorability
            episode.metadata["salience"] = salience
            episode.metadata["dopamine"] = dopamine
            episode.metadata["retrieval_count"] = 0
            episode.metadata["last_retrieved"] = 0.0
            episode.metadata["reward"] = reward
            
            # Add to buffer
            self.buffer.episodes.append(episode)
            
            # Write to Hippocampus
            stored_id = self.hippocampus.add_episode(episode)
            if stored_id:
                self.last_stored_episode_id = stored_id
                logger.info(f"Consolidated memory {stored_id} "
                           f"(mem={memorability:.2f}, sal={salience:.2f}, imp={initial_importance:.2f})")
                return stored_id, memorability
        else:
            logger.debug(f"Interaction discarded (Memorability {memorability:.2f} <= {effective_threshold:.2f})")
        
        return None, memorability
    
    def get_last_stored_episode_id(self) -> Optional[str]:
        """
        Get the ID of the most recently stored episode.
        Used by the reward system to apply feedback.
        """
        return self.last_stored_episode_id
