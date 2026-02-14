"""
User Input Stream Source - Handles user prompts as high-priority stream chunks.
"""

import asyncio
import logging
from typing import Optional, Callable, Awaitable

from src.stream.models import StreamChunk
from src.stream.sources.base import EventBasedSource

logger = logging.getLogger(__name__)


class UserInputSource(EventBasedSource):
    """
    Handles user input as high-priority stream chunks.
    
    This source doesn't poll or watch anything - it receives
    user messages injected from the WebSocket handler or CLI.
    
    User messages are always priority 1.0 (highest).
    """
    
    def __init__(self, queue_size: int = 50):
        """
        Args:
            queue_size: Max pending user messages to buffer
        """
        super().__init__(name="user", queue_size=queue_size)
        
        # Callback for when a response is generated
        self._response_callback: Optional[Callable[[str, str], Awaitable[None]]] = None
        
        # Track pending messages awaiting response
        self._pending_chunk_ids: set[str] = set()
    
    async def start(self) -> None:
        """Start the user input source."""
        self.running = True
        self._stop_event.clear()
        logger.info("User input source started")
    
    async def stop(self) -> None:
        """Stop the user input source."""
        self.running = False
        self._stop_event.set()
        logger.info("User input source stopped")
    
    async def inject(self, text: str, **metadata) -> StreamChunk:
        """
        Inject a user message into the stream.
        
        Called by the WebSocket handler or CLI when a user sends a message.
        
        Args:
            text: The user's message
            **metadata: Additional metadata (e.g., user_id, session_id)
        
        Returns:
            The created StreamChunk (useful for tracking responses)
        """
        chunk = StreamChunk.user_message(text, **metadata)
        
        # Track as pending
        self._pending_chunk_ids.add(chunk.chunk_id)
        
        # Add to queue
        await self.enqueue(chunk)
        
        logger.debug(f"User input injected: {text[:50]}...")
        return chunk
    
    def set_response_callback(
        self, 
        callback: Callable[[str, str], Awaitable[None]]
    ):
        """
        Set callback for when responses are generated.
        
        Args:
            callback: Async function(chunk_id, response_text)
        """
        self._response_callback = callback
    
    async def deliver_response(self, chunk_id: str, response: str):
        """
        Deliver a response for a user message.
        
        Called by the organism when a response is generated.
        
        Args:
            chunk_id: The chunk ID of the original user message
            response: The generated response text
        """
        if chunk_id in self._pending_chunk_ids:
            self._pending_chunk_ids.discard(chunk_id)
        
        if self._response_callback:
            await self._response_callback(chunk_id, response)
    
    def has_pending(self) -> bool:
        """Check if there are pending user messages awaiting response."""
        return len(self._pending_chunk_ids) > 0
    
    def get_pending_count(self) -> int:
        """Get count of pending user messages."""
        return len(self._pending_chunk_ids)
    
    def get_stats(self) -> dict:
        """Get user input statistics."""
        stats = super().get_stats()
        stats.update({
            "pending_responses": len(self._pending_chunk_ids),
        })
        return stats
