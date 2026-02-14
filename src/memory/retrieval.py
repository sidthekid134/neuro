import logging
import time
from typing import List, Optional
from src.memory.hippocampus import Hippocampus
from src.memory.schemas import EpisodicMemory

logger = logging.getLogger(__name__)


class MemoryRetriever:
    """
    Handles semantic retrieval of episodes from ChromaDB.
    
    Implements reconsolidation: retrieving a memory strengthens it.
    Each retrieval increments the episode's retrieval_count and updates
    last_retrieved timestamp, which affects the importance calculation.
    """
    
    def __init__(self, hippocampus: Hippocampus):
        self.hippocampus = hippocampus
        self.enable_reconsolidation = True  # Can be disabled for testing

    def retrieve_relevant_episodes(self, 
                                 query_embedding: List[float], 
                                 top_k: int = 5, 
                                 min_surprise: float = 0.0,
                                 reconsolidate: bool = True) -> List[EpisodicMemory]:
        """
        Retrieves episodes similar to the query embedding.
        
        Implements reconsolidation: accessing a memory strengthens it.
        This mimics how recalling something makes it more memorable.
        
        Args:
            query_embedding: Vector to search for
            top_k: Maximum number of results
            min_surprise: Minimum surprise threshold for filtering
            reconsolidate: Whether to increment retrieval_count (default True)
        
        Returns:
            List of EpisodicMemory objects sorted by relevance
        """
        if not self.hippocampus.collection:
            return []

        try:
            results = self.hippocampus.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where={"surprise": {"$gte": min_surprise}}
            )
            
            episodes = []
            if results['ids'] and results['ids'][0]:
                ids = results['ids'][0]
                documents = results['documents'][0]
                metadatas = results['metadatas'][0]
                
                for i, doc_id in enumerate(ids):
                    meta = metadatas[i]
                    
                    # Create episode from result
                    episode = EpisodicMemory.from_chromadb_result(
                        doc_id=doc_id,
                        document=documents[i],
                        metadata=meta
                    )
                    episodes.append(episode)
                    
                    # Reconsolidation: strengthen the memory by incrementing retrieval count
                    if reconsolidate and self.enable_reconsolidation:
                        self.hippocampus.increment_retrieval_count(doc_id)
                
                if reconsolidate and self.enable_reconsolidation and episodes:
                    logger.debug(f"Reconsolidated {len(episodes)} retrieved memories")
                    
            return episodes
        except Exception as e:
            logger.error(f"Error retrieving episodes: {e}")
            return []
    
    def retrieve_by_importance(self,
                                query_embedding: List[float],
                                top_k: int = 5,
                                min_importance: float = 0.0) -> List[EpisodicMemory]:
        """
        Retrieve episodes filtered and sorted by importance.
        
        Unlike retrieve_relevant_episodes which uses semantic similarity,
        this method prioritizes importance scores (for training data selection).
        
        Args:
            query_embedding: Vector to search for
            top_k: Maximum number of results
            min_importance: Minimum importance threshold
        
        Returns:
            List of EpisodicMemory objects
        """
        if not self.hippocampus.collection:
            return []
        
        try:
            # First get semantically relevant episodes
            results = self.hippocampus.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k * 2,  # Get more, then filter
            )
            
            episodes = []
            if results['ids'] and results['ids'][0]:
                ids = results['ids'][0]
                documents = results['documents'][0]
                metadatas = results['metadatas'][0]
                
                for i, doc_id in enumerate(ids):
                    meta = metadatas[i]
                    importance = meta.get('importance', 0.0)
                    
                    if importance >= min_importance:
                        episode = EpisodicMemory.from_chromadb_result(
                            doc_id=doc_id,
                            document=documents[i],
                            metadata=meta
                        )
                        episodes.append(episode)
            
            # Sort by importance and return top_k
            episodes.sort(key=lambda e: e.importance, reverse=True)
            return episodes[:top_k]
            
        except Exception as e:
            logger.error(f"Error retrieving by importance: {e}")
            return []

    def retrieve_by_time_window(self, 
                                  start_timestamp: float, 
                                  end_timestamp: float,
                                  reconsolidate: bool = False) -> List[EpisodicMemory]:
        """
        Retrieves episodes within a specific time window.
        
        Args:
            start_timestamp: Start of time window (Unix timestamp)
            end_timestamp: End of time window (Unix timestamp)
            reconsolidate: Whether to increment retrieval counts (default False)
        
        Returns:
            List of EpisodicMemory objects within the time window
        """
        if not self.hippocampus.collection:
            return []
            
        try:
            results = self.hippocampus.collection.get(
                where={
                    "$and": [
                        {"timestamp": {"$gte": start_timestamp}},
                        {"timestamp": {"$lte": end_timestamp}}
                    ]
                },
                include=["documents", "metadatas"]
            )
            
            episodes = []
            if results.get("ids"):
                for i, doc_id in enumerate(results["ids"]):
                    meta = results["metadatas"][i] if results.get("metadatas") else {}
                    doc = results["documents"][i] if results.get("documents") else ""
                    
                    episode = EpisodicMemory.from_chromadb_result(
                        doc_id=doc_id,
                        document=doc,
                        metadata=meta
                    )
                    episodes.append(episode)
                    
                    if reconsolidate and self.enable_reconsolidation:
                        self.hippocampus.increment_retrieval_count(doc_id)
            
            # Sort by timestamp (most recent first)
            episodes.sort(key=lambda e: e.timestamp, reverse=True)
            return episodes
            
        except Exception as e:
            logger.error(f"Error retrieving by time: {e}")
            return []
