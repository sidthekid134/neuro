import logging
import time
from typing import List
from src.memory.retrieval import MemoryRetriever

logger = logging.getLogger(__name__)


class ContextInjector:
    """
    Retrieves relevant episodic memories and formats them as context
    to be injected into the system prompt. Does NOT wrap user input —
    the caller (NeuroSystem) handles message assembly.
    """
    def __init__(self, retriever: MemoryRetriever):
        self.retriever = retriever

    def build_memory_context(
        self,
        query_embedding: List[float],
        max_context_tokens: int = 2000,
    ) -> str:
        """
        Retrieves relevant past memories and formats them as a context string.
        Returns empty string if no relevant memories found.
        """
        episodes = self.retriever.retrieve_relevant_episodes(query_embedding)

        if not episodes:
            return ""

        context_parts = []
        current_tokens = 0

        for episode in episodes:
            # Rough token estimation (4 chars per token)
            est_tokens = len(episode.interaction_text) // 4

            if current_tokens + est_tokens > max_context_tokens:
                break

            timestamp_str = time.strftime(
                '%Y-%m-%d %H:%M', time.localtime(episode.timestamp)
            )
            context_parts.append(
                f"[{timestamp_str}] {episode.interaction_text}"
            )
            current_tokens += est_tokens

        if not context_parts:
            return ""

        memory_text = "\n---\n".join(context_parts)
        logger.info(
            f"Built memory context: {len(episodes)} episodes (~{current_tokens} tokens)"
        )
        return memory_text
