"""
Stream Manager - Multiplexes all stream sources into a single priority queue.
"""

import asyncio
import heapq
import logging
import time
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, AsyncIterator, Callable, Awaitable

from src.stream.models import StreamChunk, StreamStats
from src.stream.sources.base import StreamSource
from src.stream.sources.user import UserInputSource

logger = logging.getLogger(__name__)


@dataclass(order=True)
class PrioritizedChunk:
    """
    Wrapper for priority queue ordering.
    
    Higher priority chunks are processed first.
    Within same priority, earlier timestamps are processed first.
    """
    # Negative priority so higher priority = lower value for min-heap
    neg_priority: float
    timestamp: float
    chunk: StreamChunk = field(compare=False)
    
    @classmethod
    def from_chunk(cls, chunk: StreamChunk) -> "PrioritizedChunk":
        return cls(
            neg_priority=-chunk.priority,
            timestamp=chunk.timestamp,
            chunk=chunk,
        )


class StreamManager:
    """
    Multiplexes multiple stream sources into a single async stream.
    
    Features:
    - Priority queue: user prompts processed first
    - Rate limiting per source to prevent flooding
    - User input injection for WebSocket/CLI integration
    - Statistics tracking
    - Graceful shutdown
    """
    
    def __init__(
        self,
        sources: Optional[List[StreamSource]] = None,
        max_queue_size: int = 500,
        rate_limits: Optional[Dict[str, float]] = None,
    ):
        """
        Args:
            sources: List of StreamSource instances
            max_queue_size: Maximum chunks to buffer
            rate_limits: Chunks per second limits by source name
        """
        self.sources: List[StreamSource] = sources or []
        self.max_queue_size = max_queue_size
        self.rate_limits = rate_limits or {
            "user": 10.0,       # 10 messages/sec
            "rss": 1.0,         # 1 article/sec
            "file_watcher": 5.0, # 5 events/sec
            "system_log": 10.0,  # 10 lines/sec
        }
        
        # Priority queue for chunks
        self._queue: list[PrioritizedChunk] = []
        self._queue_lock = asyncio.Lock()
        self._queue_not_empty = asyncio.Event()
        
        # User input source (special handling)
        self._user_source: Optional[UserInputSource] = None
        
        # Rate limiting state
        self._last_emit_time: Dict[str, float] = {}
        
        # Statistics
        self.stats = StreamStats()
        
        # Control
        self.running = False
        self._stop_event = asyncio.Event()
        self._source_tasks: List[asyncio.Task] = []
        
        # Event callbacks
        self._on_chunk_callbacks: List[Callable[[StreamChunk], Awaitable[None]]] = []
    
    def add_source(self, source: StreamSource):
        """Add a stream source."""
        self.sources.append(source)
        
        # Track user source specially
        if isinstance(source, UserInputSource):
            self._user_source = source
    
    def on_chunk(self, callback: Callable[[StreamChunk], Awaitable[None]]):
        """Register a callback for when chunks are processed."""
        self._on_chunk_callbacks.append(callback)
    
    async def start(self) -> None:
        """Start all sources and begin multiplexing."""
        self.running = True
        self._stop_event.clear()
        
        # Start all sources
        for source in self.sources:
            await source.start()
        
        # Create tasks to consume from each source
        for source in self.sources:
            task = asyncio.create_task(
                self._consume_source(source),
                name=f"stream_consumer_{source.name}"
            )
            self._source_tasks.append(task)
        
        logger.info(f"StreamManager started with {len(self.sources)} sources")
    
    async def stop(self) -> None:
        """Stop all sources and clean up."""
        self.running = False
        self._stop_event.set()
        self._queue_not_empty.set()  # Wake up any waiting consumers
        
        # Stop all sources
        for source in self.sources:
            source.request_stop()
            await source.stop()
        
        # Cancel consumer tasks
        for task in self._source_tasks:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        
        self._source_tasks.clear()
        logger.info("StreamManager stopped")
    
    async def _consume_source(self, source: StreamSource):
        """Consume chunks from a source and add to the priority queue."""
        try:
            async for chunk in source.chunks():
                if self._stop_event.is_set():
                    break
                
                await self._enqueue(chunk)
                
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"Error consuming from {source.name}: {e}")
    
    async def _enqueue(self, chunk: StreamChunk):
        """Add a chunk to the priority queue."""
        async with self._queue_lock:
            if len(self._queue) >= self.max_queue_size:
                # Drop lowest priority chunk
                self._queue.sort()
                dropped = heapq.heappop(self._queue)
                logger.warning(f"Queue full, dropped chunk from {dropped.chunk.source}")
            
            heapq.heappush(self._queue, PrioritizedChunk.from_chunk(chunk))
            self._queue_not_empty.set()
    
    async def inject_user_input(self, text: str, **metadata) -> StreamChunk:
        """
        Inject a user message into the stream.
        
        Convenience method that delegates to the UserInputSource.
        
        Args:
            text: User message
            **metadata: Additional metadata
        
        Returns:
            The created StreamChunk
        """
        if self._user_source:
            return await self._user_source.inject(text, **metadata)
        else:
            # Create directly if no user source
            chunk = StreamChunk.user_message(text, **metadata)
            await self._enqueue(chunk)
            return chunk
    
    async def get_next(self) -> Optional[StreamChunk]:
        """
        Get the next chunk from the queue.
        
        Blocks until a chunk is available or stop is requested.
        Applies rate limiting.
        
        Returns:
            Next StreamChunk or None if stopped
        """
        while self.running:
            # Wait for something in queue
            await self._queue_not_empty.wait()
            
            if self._stop_event.is_set():
                return None
            
            async with self._queue_lock:
                if not self._queue:
                    self._queue_not_empty.clear()
                    continue
                
                # Get highest priority chunk
                prioritized = heapq.heappop(self._queue)
                chunk = prioritized.chunk
                
                if not self._queue:
                    self._queue_not_empty.clear()
            
            # Apply rate limiting
            await self._apply_rate_limit(chunk.source)
            
            return chunk
        
        return None
    
    async def _apply_rate_limit(self, source: str):
        """Apply rate limiting for a source."""
        limit = self.rate_limits.get(source, 10.0)
        min_interval = 1.0 / limit
        
        last_time = self._last_emit_time.get(source, 0)
        elapsed = time.time() - last_time
        
        if elapsed < min_interval:
            await asyncio.sleep(min_interval - elapsed)
        
        self._last_emit_time[source] = time.time()
    
    async def __aiter__(self) -> AsyncIterator[StreamChunk]:
        """Async iterator interface for consuming chunks."""
        while self.running:
            chunk = await self.get_next()
            if chunk is None:
                break
            
            # Update stats
            self.stats.record_chunk(chunk)
            
            # Fire callbacks
            for callback in self._on_chunk_callbacks:
                try:
                    await callback(chunk)
                except Exception as e:
                    logger.error(f"Error in chunk callback: {e}")
            
            yield chunk
    
    def get_queue_size(self) -> int:
        """Get current queue size."""
        return len(self._queue)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get manager statistics."""
        source_stats = {s.name: s.get_stats() for s in self.sources}
        
        return {
            "running": self.running,
            "queue_size": len(self._queue),
            "max_queue_size": self.max_queue_size,
            "source_count": len(self.sources),
            "sources": source_stats,
            "stream_stats": self.stats.to_dict(),
        }
    
    async def run(self):
        """
        Main run loop - just keeps the manager alive.
        
        The actual work happens in _consume_source tasks.
        This method blocks until stop() is called.
        """
        await self._stop_event.wait()
