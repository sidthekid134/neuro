"""
Context Window - Sliding Token Window for Continuous Perception

Maintains a sliding window of recent tokens the model uses as context.
Supports source tagging for conversation extraction and chat context building.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any
from collections import deque

logger = logging.getLogger(__name__)


@dataclass
class TokenEntry:
    """A single token in the context window with metadata."""
    token_id: int
    source: str  # "user", "assistant", "rss", "file_watcher", "system_log", etc.
    timestamp: float
    chunk_id: Optional[str] = None  # Links back to the originating StreamChunk
    text: Optional[str] = None  # Optional decoded text for this token


@dataclass
class ConversationTurn:
    """A single turn in the conversation (user or assistant)."""
    role: str  # "user" or "assistant"
    content: str
    timestamp: float
    token_ids: List[int] = field(default_factory=list)


class ContextWindow:
    """
    Sliding window of recent tokens the model uses as context.
    
    Features:
    - Fixed max size in tokens (slides forward when exceeded)
    - Source tagging for each token (user, assistant, stream sources)
    - Conversation turn extraction for chat context building
    - Efficient append and slide operations
    """
    
    def __init__(self, max_tokens: int = 2048, tokenizer=None):
        """
        Args:
            max_tokens: Maximum number of tokens in the window
            tokenizer: Tokenizer for encoding/decoding (optional, used for text extraction)
        """
        self.max_tokens = max_tokens
        self.tokenizer = tokenizer
        
        # The main token storage
        self._tokens: deque[TokenEntry] = deque(maxlen=max_tokens)
        
        # Track conversation turns separately for efficient chat context extraction
        self._conversation_turns: List[ConversationTurn] = []
        
        # Statistics
        self.total_tokens_processed = 0
        self.total_slides = 0
        
        logger.info(f"ContextWindow initialized (max_tokens={max_tokens})")
    
    def __len__(self) -> int:
        """Return current number of tokens in the window."""
        return len(self._tokens)
    
    @property
    def is_full(self) -> bool:
        """Check if the window is at max capacity."""
        return len(self._tokens) >= self.max_tokens
    
    def append_tokens(
        self,
        token_ids: List[int],
        source: str,
        chunk_id: Optional[str] = None,
        text: Optional[str] = None
    ) -> int:
        """
        Append tokens to the context window.
        
        Args:
            token_ids: List of token IDs to append
            source: Source identifier ("user", "assistant", "rss", etc.)
            chunk_id: Optional chunk ID for linking back to stream chunks
            text: Optional text content (will be distributed across tokens)
        
        Returns:
            Number of tokens that were dropped due to overflow
        """
        if not token_ids:
            return 0
        
        timestamp = time.time()
        dropped = 0
        
        # Calculate how many will be dropped
        overflow = len(self._tokens) + len(token_ids) - self.max_tokens
        if overflow > 0:
            dropped = overflow
            self.total_slides += 1
        
        # Create entries for each token
        for i, token_id in enumerate(token_ids):
            entry = TokenEntry(
                token_id=token_id,
                source=source,
                timestamp=timestamp,
                chunk_id=chunk_id,
                text=None  # Could decode individual tokens if needed
            )
            self._tokens.append(entry)
        
        self.total_tokens_processed += len(token_ids)
        
        # Track conversation turns for user/assistant messages
        if source in ("user", "assistant") and text:
            self._add_conversation_turn(source, text, token_ids, timestamp)
        
        logger.debug(f"Appended {len(token_ids)} tokens from {source}, dropped {dropped}")
        return dropped
    
    def _add_conversation_turn(
        self,
        role: str,
        content: str,
        token_ids: List[int],
        timestamp: float
    ):
        """Track a conversation turn for chat context extraction."""
        turn = ConversationTurn(
            role=role,
            content=content,
            timestamp=timestamp,
            token_ids=token_ids.copy()
        )
        self._conversation_turns.append(turn)
        
        # Prune old turns if we have too many (keep last 20 turns)
        max_turns = 20
        if len(self._conversation_turns) > max_turns:
            self._conversation_turns = self._conversation_turns[-max_turns:]
    
    def get_token_ids(self) -> List[int]:
        """Get all token IDs in the current window."""
        return [entry.token_id for entry in self._tokens]
    
    def get_recent_token_ids(self, n: int) -> List[int]:
        """Get the last n token IDs."""
        tokens = list(self._tokens)
        return [entry.token_id for entry in tokens[-n:]]
    
    def get_tokens_by_source(self, source: str) -> List[TokenEntry]:
        """Get all tokens from a specific source."""
        return [entry for entry in self._tokens if entry.source == source]
    
    def get_chat_context(
        self,
        system_prompt: str,
        max_turns: int = 10
    ) -> List[Dict[str, str]]:
        """
        Extract chat context for response generation.
        
        Returns messages in OpenAI format: [{"role": "...", "content": "..."}]
        Suitable for passing to the model's chat template.
        
        Args:
            system_prompt: The system prompt to include
            max_turns: Maximum number of conversation turns to include
        
        Returns:
            List of message dicts for the chat template
        """
        messages = [{"role": "system", "content": system_prompt}]
        
        # Get recent conversation turns
        recent_turns = self._conversation_turns[-max_turns:]
        
        for turn in recent_turns:
            messages.append({
                "role": turn.role,
                "content": turn.content
            })
        
        return messages
    
    def get_conversation_turns(self, max_turns: int = 10) -> List[ConversationTurn]:
        """Get recent conversation turns."""
        return self._conversation_turns[-max_turns:]
    
    def clear_conversation(self):
        """
        Clear conversation turns but keep stream context.
        
        Use when starting a new conversation while preserving
        the model's awareness of the stream.
        """
        self._conversation_turns.clear()
        logger.info("Conversation turns cleared")
    
    def clear(self):
        """Clear all tokens and conversation turns."""
        self._tokens.clear()
        self._conversation_turns.clear()
        logger.info("Context window cleared")
    
    def get_context_summary(self) -> Dict[str, Any]:
        """
        Get a summary of the current context window state.
        
        Useful for debugging and status display.
        """
        source_counts: Dict[str, int] = {}
        for entry in self._tokens:
            source_counts[entry.source] = source_counts.get(entry.source, 0) + 1
        
        oldest_timestamp = None
        newest_timestamp = None
        if self._tokens:
            oldest_timestamp = self._tokens[0].timestamp
            newest_timestamp = self._tokens[-1].timestamp
        
        return {
            "current_tokens": len(self._tokens),
            "max_tokens": self.max_tokens,
            "utilization": len(self._tokens) / self.max_tokens if self.max_tokens > 0 else 0,
            "source_distribution": source_counts,
            "conversation_turns": len(self._conversation_turns),
            "total_tokens_processed": self.total_tokens_processed,
            "total_slides": self.total_slides,
            "oldest_timestamp": oldest_timestamp,
            "newest_timestamp": newest_timestamp,
            "time_span_seconds": (newest_timestamp - oldest_timestamp) if oldest_timestamp and newest_timestamp else 0
        }
    
    def get_tokens_since(self, timestamp: float) -> List[TokenEntry]:
        """Get all tokens added since a specific timestamp."""
        return [entry for entry in self._tokens if entry.timestamp >= timestamp]
    
    def encode_and_append(
        self,
        text: str,
        source: str,
        chunk_id: Optional[str] = None
    ) -> Tuple[List[int], int]:
        """
        Encode text and append to the window.
        
        Convenience method that handles tokenization.
        Requires tokenizer to be set.
        
        Args:
            text: Text to encode and append
            source: Source identifier
            chunk_id: Optional chunk ID
        
        Returns:
            Tuple of (token_ids, dropped_count)
        """
        if self.tokenizer is None:
            raise ValueError("Tokenizer not set. Use append_tokens() directly or set tokenizer.")
        
        token_ids = self.tokenizer.encode(text)
        dropped = self.append_tokens(token_ids, source, chunk_id, text)
        return token_ids, dropped
    
    def get_stats(self) -> Dict[str, Any]:
        """Get context window statistics."""
        return {
            "current_size": len(self._tokens),
            "max_size": self.max_tokens,
            "total_processed": self.total_tokens_processed,
            "total_slides": self.total_slides,
            "conversation_turns": len(self._conversation_turns),
            "is_full": self.is_full
        }
