import logging
import os
import chromadb
import time
from typing import List, Optional, Dict, Any
from src.config import ConfigManager
from src.memory.config import COLLECTION_NAME
from src.memory.schemas import EpisodicMemory

logger = logging.getLogger(__name__)

class Hippocampus:
    """
    Episodic memory system using ChromaDB.
    Manages storage and retrieval of high-surprise interactions.
    """
    def __init__(self, config: ConfigManager):
        self.config = config
        self.client = None
        self.collection = None
        self._initialize_db()

    def _initialize_db(self):
        """
        Initializes the ChromaDB client and collection.
        """
        try:
            # Ensure directory exists
            os.makedirs(self.config.DB_PATH, exist_ok=True)
            
            self.client = chromadb.PersistentClient(path=self.config.DB_PATH)
            self.collection = self.client.get_or_create_collection(
                name=COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"}
            )
            logger.info(f"Hippocampus initialized at {self.config.DB_PATH}")
        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB: {e}")
            raise

    def add_episode(self, episode: EpisodicMemory) -> Optional[str]:
        """
        Stores an episode if it meets the surprise threshold.
        Returns the ID if stored, None otherwise.
        """
        if not self.collection:
            logger.error("ChromaDB collection not available.")
            return None

        try:
            # Prepare metadata
            metadata = {
                "surprise": episode.surprise_score,
                "tokens": episode.tokens_generated,
                "timestamp": episode.timestamp,
                **episode.metadata
            }
            
            # Ensure embedding is present (if not, Chroma might compute it if we had an embedding function set up, 
            # but here we expect it to be passed or handled upstream. For now, we assume upstream handles it 
            # or we pass text and let Chroma's default (if configured) handle it. 
            # The plan says 'embedding: List[float]'.
            
            embeddings = [episode.embedding] if episode.embedding else None
            
            self.collection.add(
                ids=[episode.id],
                documents=[episode.interaction_text],
                embeddings=embeddings,
                metadatas=[metadata]
            )
            logger.debug(f"Stored episode {episode.id} (Surprise: {episode.surprise_score:.2f})")
            return episode.id
        except Exception as e:
            logger.error(f"Failed to add episode {episode.id}: {e}")
            return None

    def get_episode_count(self) -> int:
        """
        Returns the total number of episodes stored in memory.
        """
        if not self.collection:
            return 0
        try:
            return self.collection.count()
        except Exception as e:
            logger.error(f"Error getting episode count: {e}")
            return 0

    def get_buffer_size_mb(self) -> float:
        """
        Returns the size of the memory storage in MB.
        """
        try:
            if not os.path.exists(self.config.DB_PATH):
                return 0.0
                
            total_size = 0
            for dirpath, dirnames, filenames in os.walk(self.config.DB_PATH):
                for f in filenames:
                    fp = os.path.join(dirpath, f)
                    if not os.path.islink(fp):
                        total_size += os.path.getsize(fp)
            return total_size / (1024 * 1024)
        except Exception as e:
            logger.error(f"Error calculating memory size: {e}")
            return 0.0

    def clear_buffer(self) -> Dict[str, Any]:
        """
        Returns memory statistics during sleep consolidation.
        Actual pruning is now handled by ForgettingManager.
        """
        size_mb = self.get_buffer_size_mb()
        count = self.collection.count() if self.collection else 0
        
        logger.info(f"Sleep consolidation: {count} episodes stored, Size: {size_mb:.2f}MB")
        
        return {
            'episodes_consolidated': count,
            'size_mb': size_mb,
            'timestamp': time.time()
        }
    
    def update_episode_metadata(self, episode_id: str, updates: Dict[str, Any]) -> bool:
        """
        Update metadata for an existing episode.
        
        Used for:
        - Incrementing retrieval_count (reconsolidation)
        - Updating importance scores
        - Adding reward signals
        
        Args:
            episode_id: The episode ID to update
            updates: Dict of metadata fields to update
        
        Returns:
            True if update successful
        """
        if not self.collection:
            return False
        
        try:
            # Get current metadata
            result = self.collection.get(ids=[episode_id], include=["metadatas"])
            
            if not result or not result.get("ids"):
                logger.debug(f"Episode {episode_id} not found for update")
                return False
            
            # Merge updates with existing metadata
            current_meta = result["metadatas"][0] if result.get("metadatas") is not None else {}
            updated_meta = {**current_meta, **updates}
            
            # Update in ChromaDB
            self.collection.update(
                ids=[episode_id],
                metadatas=[updated_meta]
            )
            
            logger.debug(f"Updated episode {episode_id}: {list(updates.keys())}")
            return True
            
        except Exception as e:
            logger.error(f"Error updating episode {episode_id}: {e}")
            return False
    
    def delete_episodes(self, episode_ids: List[str]) -> int:
        """
        Delete episodes by their IDs.
        
        Used during memory pruning to implement forgetting.
        
        Args:
            episode_ids: List of episode IDs to delete
        
        Returns:
            Number of episodes deleted
        """
        if not self.collection or not episode_ids:
            return 0
        
        try:
            self.collection.delete(ids=episode_ids)
            logger.info(f"Deleted {len(episode_ids)} episodes")
            return len(episode_ids)
        except Exception as e:
            logger.error(f"Error deleting episodes: {e}")
            return 0
    
    def get_all_episodes_metadata(self) -> List[Dict[str, Any]]:
        """
        Get metadata for all episodes (for importance recalculation).
        
        Returns:
            List of dicts with id and metadata for each episode
        """
        if not self.collection:
            return []
        
        try:
            results = self.collection.get(include=["metadatas"])
            
            episodes = []
            for i, doc_id in enumerate(results.get("ids", [])):
                meta = results["metadatas"][i] if results.get("metadatas") is not None else {}
                episodes.append({
                    "id": doc_id,
                    **meta
                })
            
            return episodes
            
        except Exception as e:
            logger.error(f"Error getting episode metadata: {e}")
            return []
    
    def get_top_episodes(self, 
                          n: int = 10, 
                          sort_by: str = "importance") -> List[EpisodicMemory]:
        """
        Get the top N episodes sorted by a specified field.
        
        Used by dreaming to replay high-importance memories.
        
        Args:
            n: Number of episodes to return
            sort_by: Field to sort by ("importance", "surprise", "timestamp")
        
        Returns:
            List of EpisodicMemory objects
        """
        if not self.collection:
            return []
        
        try:
            results = self.collection.get(
                include=["documents", "metadatas", "embeddings"]
            )
            
            if not results or not results.get("ids"):
                return []
            
            # Build episode list
            episodes = []
            for i, doc_id in enumerate(results["ids"]):
                meta = results["metadatas"][i] if results.get("metadatas") is not None else {}
                doc = results["documents"][i] if results.get("documents") is not None else ""
                emb = results["embeddings"][i] if results.get("embeddings") is not None else None
                
                episode = EpisodicMemory.from_chromadb_result(
                    doc_id=doc_id,
                    document=doc,
                    metadata=meta,
                    embedding=emb
                )
                episodes.append(episode)
            
            # Sort by specified field
            if sort_by == "importance":
                episodes.sort(key=lambda e: e.importance, reverse=True)
            elif sort_by == "surprise":
                episodes.sort(key=lambda e: e.surprise_score, reverse=True)
            elif sort_by == "timestamp":
                episodes.sort(key=lambda e: e.timestamp, reverse=True)
            
            return episodes[:n]
            
        except Exception as e:
            logger.error(f"Error getting top episodes: {e}")
            return []
    
    def increment_retrieval_count(self, episode_id: str) -> bool:
        """
        Increment retrieval count for reconsolidation.
        
        Called when an episode is retrieved for context injection.
        This strengthens the memory (reconsolidation boost).
        
        Args:
            episode_id: The episode ID that was retrieved
        
        Returns:
            True if update successful
        """
        if not self.collection:
            return False
        
        try:
            # Get current count
            result = self.collection.get(ids=[episode_id], include=["metadatas"])
            
            if not result or not result.get("ids"):
                return False
            
            current_meta = result["metadatas"][0] if result.get("metadatas") is not None else {}
            current_count = current_meta.get("retrieval_count", 0)
            
            # Update with incremented count and new last_retrieved
            updates = {
                "retrieval_count": current_count + 1,
                "last_retrieved": time.time()
            }
            
            return self.update_episode_metadata(episode_id, updates)
            
        except Exception as e:
            logger.error(f"Error incrementing retrieval count: {e}")
            return False
