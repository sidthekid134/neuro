"""
Memory Forgetting and Importance Scoring

Implements biological memory dynamics:
- Ebbinghaus forgetting curve (exponential decay over time)
- Reconsolidation boost (retrieval strengthens memories)
- Reward modulation (feedback affects importance)
- Pruning of weak memories

Mark III Forgetting Curve:
    M_strength = e^(-t / (Salience * Dopamine))
"""

import logging
import math
import time
from typing import Dict, Any, List, Optional, TYPE_CHECKING

from src.memory.config import MEMORABILITY_THRESHOLD

if TYPE_CHECKING:
    from src.memory.hippocampus import Hippocampus
    from src.config import ConfigManager

logger = logging.getLogger(__name__)

# Default constants (can be overridden via config)
DEFAULT_HALF_LIFE_HOURS = 24.0
DEFAULT_PRUNING_THRESHOLD = 0.3
DEFAULT_RECONSOLIDATION_BOOST = 0.2


def calculate_importance(surprise: float,
                         retrieval_count: int,
                         age_hours: float,
                         salience: float = 0.5,
                         dopamine: float = 0.5,
                         reward: float = 0.0,
                         half_life_hours: float = DEFAULT_HALF_LIFE_HOURS) -> float:
    """
    Calculate memory importance using Mark III forgetting curve.
    
    The formula combines:
    1. Base strength from memorability/surprise (normalized)
    2. Reconsolidation boost from repeated retrieval
    3. Temporal decay: M_strength = e^(-t / (Salience * Dopamine * Scale))
    4. Reward modulation (user feedback)
    
    Args:
        surprise: Original memorability/surprise score when memory was formed
        retrieval_count: How many times the memory has been accessed
        age_hours: Hours since memory was formed
        salience: Amygdala importance score [0, 1]
        dopamine: Dopamine level at encoding [0, 1]
        reward: User feedback signal (-1.0 to +1.0)
        half_life_hours: Reference time scale
    
    Returns:
        Importance score (higher = more likely to survive pruning)
    """
    # 1. Base strength from surprise/memorability (normalize to ~1.0)
    base = surprise / MEMORABILITY_THRESHOLD if MEMORABILITY_THRESHOLD > 0 else surprise
    
    # 2. Reconsolidation: each retrieval strengthens the memory
    reconsolidation_boost = 1.0 + (DEFAULT_RECONSOLIDATION_BOOST * retrieval_count)
    
    # 3. Temporal decay (Mark III)
    # tau = (Salience * Dopamine) * MAX_LIFETIME
    # We use half_life_hours * 10 as a rough "Max Lifetime" reference
    # If S*D = 1.0, decay is very slow. If S*D = 0.01, decay is fast.
    
    # Clamp inputs
    salience = max(0.01, min(1.0, salience))
    dopamine = max(0.01, min(1.0, dopamine))
    
    sd_product = salience * dopamine
    # Use a scaling factor so that average memories (0.5 * 0.5 = 0.25) decay reasonably
    # If we want average memory to last ~24h, then tau should be ~24h.
    # tau = 0.25 * scale = 24 => scale = 96
    scale_factor = half_life_hours * 4.0 
    
    tau = sd_product * scale_factor
    
    if age_hours >= 0:
        decay = math.exp(-age_hours / tau)
    else:
        decay = 1.0
    
    # 4. Reward modulation
    reward = max(-1.0, min(1.0, reward))
    reward_factor = 1.0 + reward
    
    # Combine all factors
    importance = base * reconsolidation_boost * decay * reward_factor
    
    return max(0.0, importance)


class ForgettingManager:
    """
    Manages memory pruning and importance updates.
    """
    
    def __init__(self, hippocampus: 'Hippocampus', config: 'ConfigManager'):
        self.hippocampus = hippocampus
        self.config = config
        
        self.half_life_hours = getattr(config, 'MEMORY_HALF_LIFE_HOURS', DEFAULT_HALF_LIFE_HOURS)
        self.pruning_threshold = getattr(config, 'PRUNING_THRESHOLD', DEFAULT_PRUNING_THRESHOLD)
        
        self.total_pruned = 0
        self.last_prune_count = 0
        
        logger.info(f"ForgettingManager initialized")
    
    def update_all_importance_scores(self) -> int:
        """
        Recalculate importance for all memories in ChromaDB.
        """
        if not self.hippocampus.collection:
            return 0
        
        try:
            results = self.hippocampus.collection.get(include=["metadatas"])
            
            if not results or not results.get("ids"):
                return 0
            
            current_time = time.time()
            updated = 0
            
            for i, doc_id in enumerate(results["ids"]):
                metadata = results["metadatas"][i] if results.get("metadatas") else {}
                
                timestamp = metadata.get("timestamp", current_time)
                age_hours = (current_time - timestamp) / 3600.0
                
                surprise = metadata.get("surprise", 0.0)
                retrieval_count = metadata.get("retrieval_count", 0)
                reward = metadata.get("reward", 0.0)
                salience = metadata.get("salience", 0.5)
                dopamine = metadata.get("dopamine", 0.5)
                
                importance = calculate_importance(
                    surprise=surprise,
                    retrieval_count=retrieval_count,
                    age_hours=age_hours,
                    salience=salience,
                    dopamine=dopamine,
                    reward=reward,
                    half_life_hours=self.half_life_hours
                )
                
                self.hippocampus.update_episode_metadata(
                    doc_id, {"importance": importance}
                )
                updated += 1
            
            logger.info(f"Updated importance scores for {updated} memories")
            return updated
            
        except Exception as e:
            logger.error(f"Error updating importance scores: {e}")
            return 0
    
    def prune_weak_memories(self) -> int:
        """
        Delete memories with importance below the pruning threshold.
        """
        if not self.hippocampus.collection:
            return 0
        
        self.update_all_importance_scores()
        
        try:
            results = self.hippocampus.collection.get(include=["metadatas"])
            
            if not results or not results.get("ids"):
                return 0
            
            ids_to_prune = []
            for i, doc_id in enumerate(results["ids"]):
                metadata = results["metadatas"][i] if results.get("metadatas") else {}
                importance = metadata.get("importance", 1.0)
                
                if importance < self.pruning_threshold:
                    ids_to_prune.append(doc_id)
            
            if ids_to_prune:
                self.hippocampus.delete_episodes(ids_to_prune)
                self.total_pruned += len(ids_to_prune)
                self.last_prune_count = len(ids_to_prune)
                logger.info(f"Pruned {len(ids_to_prune)} weak memories")
            else:
                self.last_prune_count = 0
            
            return len(ids_to_prune)
            
        except Exception as e:
            logger.error(f"Error pruning memories: {e}")
            return 0
