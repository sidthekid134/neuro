"""
Base Stream Source - Abstract interface for all input sources.
"""

import asyncio
import logging
from abc import ABC, abstractmethod
from typing import AsyncIterator, Optional, Dict, Any

from src.stream.models import StreamChunk

logger = logging.getLogger(__name__)


class StreamSource(ABC):
    """
    Abstract base class for all stream sources.
    
    A stream source produces StreamChunk objects from some external
    data source (RSS feeds, file system, logs, etc.).
    
    Implementations must provide:
    - start(): Initialize and begin producing chunks
    - stop(): Clean up and stop producing chunks
    - chunks(): Async generator yielding StreamChunk objects
    """
    
    def __init__(self, name: str):
        """
        Args:
            name: Human-readable name for this source
        """
        self.name = name
        self.running = False
        self.error_count = 0
        self.chunk_count = 0
        self._stop_event = asyncio.Event()
    
    @abstractmethod
    async def start(self) -> None:
        """
        Initialize the source and prepare to produce chunks.
        
        Called once when the organism starts. Should set up any
        connections, file handles, etc.
        """
        pass
    
    @abstractmethod
    async def stop(self) -> None:
        """
        Clean up and stop producing chunks.
        
        Called when the organism shuts down. Should close connections,
        release resources, etc.
        """
        pass
    
    @abstractmethod
    async def chunks(self) -> AsyncIterator[StreamChunk]:
        """
        Async generator that yields StreamChunk objects.
        
        This is the main production method. Should yield chunks
        as they become available from the source.
        
        The generator should check self._stop_event periodically
        and exit gracefully when it's set.
        """
        # Example implementation pattern:
        # while not self._stop_event.is_set():
        #     chunk = await self._get_next_chunk()
        #     if chunk:
        #         yield chunk
        #     await asyncio.sleep(self.poll_interval)
        yield  # type: ignore
    
    def request_stop(self):
        """Signal the source to stop producing chunks."""
        self._stop_event.set()
    
    def is_stopping(self) -> bool:
        """Check if a stop has been requested."""
        return self._stop_event.is_set()
    
    async def wait_for_stop(self, timeout: Optional[float] = None) -> bool:
        """
        Wait for the stop event.
        
        Args:
            timeout: Maximum seconds to wait (None = wait forever)
        
        Returns:
            True if stop was signaled, False if timeout expired
        """
        try:
            await asyncio.wait_for(self._stop_event.wait(), timeout)
            return True
        except asyncio.TimeoutError:
            return False
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about this source."""
        return {
            "name": self.name,
            "running": self.running,
            "chunk_count": self.chunk_count,
            "error_count": self.error_count,
        }
    
    def _record_chunk(self):
        """Record that a chunk was produced."""
        self.chunk_count += 1
    
    def _record_error(self, error: Exception):
        """Record an error during chunk production."""
        self.error_count += 1
        logger.error(f"[{self.name}] Error: {error}")


class PollBasedSource(StreamSource):
    """
    Base class for sources that poll periodically.
    
    Useful for RSS feeds, APIs, or anything that needs to
    be checked at regular intervals.
    """
    
    def __init__(self, name: str, poll_interval: float = 60.0):
        """
        Args:
            name: Human-readable name
            poll_interval: Seconds between polls
        """
        super().__init__(name)
        self.poll_interval = poll_interval
    
    @abstractmethod
    async def poll(self) -> list[StreamChunk]:
        """
        Poll the source and return any new chunks.
        
        Called periodically at poll_interval.
        
        Returns:
            List of new chunks (empty list if none available)
        """
        pass
    
    async def chunks(self) -> AsyncIterator[StreamChunk]:
        """Yields chunks by polling at regular intervals."""
        while not self._stop_event.is_set():
            try:
                new_chunks = await self.poll()
                for chunk in new_chunks:
                    self._record_chunk()
                    yield chunk
            except Exception as e:
                self._record_error(e)
            
            # Wait for next poll or stop signal
            try:
                await asyncio.wait_for(
                    self._stop_event.wait(),
                    timeout=self.poll_interval
                )
                # Stop event was set
                break
            except asyncio.TimeoutError:
                # Time to poll again
                continue


class EventBasedSource(StreamSource):
    """
    Base class for sources that produce events asynchronously.
    
    Useful for file watchers, websockets, or anything that
    pushes events rather than being polled.
    """
    
    def __init__(self, name: str, queue_size: int = 100):
        """
        Args:
            name: Human-readable name
            queue_size: Max events to buffer
        """
        super().__init__(name)
        self._queue: asyncio.Queue[StreamChunk] = asyncio.Queue(maxsize=queue_size)
    
    async def enqueue(self, chunk: StreamChunk):
        """
        Add a chunk to the queue.
        
        Called by subclass event handlers.
        """
        try:
            self._queue.put_nowait(chunk)
            self._record_chunk()
        except asyncio.QueueFull:
            logger.warning(f"[{self.name}] Queue full, dropping chunk")
    
    async def chunks(self) -> AsyncIterator[StreamChunk]:
        """Yields chunks from the internal queue."""
        while not self._stop_event.is_set():
            try:
                chunk = await asyncio.wait_for(
                    self._queue.get(),
                    timeout=1.0
                )
                yield chunk
            except asyncio.TimeoutError:
                # Check if we should stop
                continue
            except Exception as e:
                self._record_error(e)
