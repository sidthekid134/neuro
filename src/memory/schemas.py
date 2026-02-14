from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
import time

@dataclass
class EpisodicMemory:
    """
    Represents a single interaction episode to be stored in memory.
    
    Memory lifecycle fields:
    - surprise_score: Initial novelty/importance signal (higher = more memorable)
    - importance: Computed strength based on surprise, recency, retrievals, and reward
    - retrieval_count: How many times this memory has been accessed (reconsolidation)
    - last_retrieved: Timestamp of last retrieval (for recency weighting)
    - reward: User feedback signal (-1.0 to +1.0, affects consolidation priority)
    """
    id: str
    interaction_text: str
    surprise_score: float
    timestamp: float = field(default_factory=time.time)
    embedding: Optional[List[float]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    tokens_generated: int = 0
    
    # Memory lifecycle fields (Phase 2: Forgetting/Reconsolidation)
    importance: float = 0.0          # Computed strength (set during consolidation)
    retrieval_count: int = 0         # How many times accessed (reconsolidation boost)
    last_retrieved: float = 0.0      # Timestamp of last retrieval
    reward: float = 0.0              # User feedback signal (-1.0 to +1.0)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "interaction_text": self.interaction_text,
            "surprise_score": self.surprise_score,
            "timestamp": self.timestamp,
            "tokens_generated": self.tokens_generated,
            "importance": self.importance,
            "retrieval_count": self.retrieval_count,
            "last_retrieved": self.last_retrieved,
            "reward": self.reward,
            **self.metadata
        }
    
    @classmethod
    def from_chromadb_result(cls, 
                              doc_id: str, 
                              document: str, 
                              metadata: Dict[str, Any],
                              embedding: Optional[List[float]] = None) -> 'EpisodicMemory':
        """
        Create an EpisodicMemory from ChromaDB query result.
        """
        return cls(
            id=doc_id,
            interaction_text=document,
            surprise_score=metadata.get('surprise', 0.0),
            timestamp=metadata.get('timestamp', 0.0),
            embedding=embedding,
            tokens_generated=metadata.get('tokens', 0),
            importance=metadata.get('importance', 0.0),
            retrieval_count=metadata.get('retrieval_count', 0),
            last_retrieved=metadata.get('last_retrieved', 0.0),
            reward=metadata.get('reward', 0.0),
            metadata={k: v for k, v in metadata.items() 
                     if k not in ['surprise', 'timestamp', 'tokens', 'importance', 
                                  'retrieval_count', 'last_retrieved', 'reward']}
        )

@dataclass
class MemoryBuffer:
    """
    Temporary buffer for episodes before consolidation.
    """
    episodes: List[EpisodicMemory] = field(default_factory=list)
    last_consolidation_time: float = field(default_factory=time.time)
    
    @property
    def buffer_size_bytes(self) -> int:
        # Rough estimation of text size
        return sum(len(e.interaction_text.encode('utf-8')) for e in self.episodes)
