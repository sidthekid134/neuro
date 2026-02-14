"""
Stream Models - Data structures for the stream system.
"""

import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, Any, Optional


@dataclass
class StreamChunk:
    """
    A chunk of data from an input stream.
    
    This is the fundamental unit that flows through the perception system.
    Each chunk represents a piece of input that the organism will process,
    predict against, and potentially respond to.
    """
    # Core content
    text: str
    
    # Source identification
    source: str  # "rss", "file_watcher", "system_log", "user"
    
    # Timing
    timestamp: float = field(default_factory=time.time)
    
    # Priority (0.0 = background, 1.0 = highest priority like user input)
    priority: float = 0.0
    
    # Source-specific metadata
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    # Unique identifier
    chunk_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    
    # Processing state (set by the perception loop)
    processed: bool = False
    prediction_error: Optional[float] = None
    
    def __post_init__(self):
        """Validate and normalize fields."""
        # Ensure text is a string
        if not isinstance(self.text, str):
            self.text = str(self.text)
        
        # Clamp priority to valid range
        self.priority = max(0.0, min(1.0, self.priority))
    
    def mark_processed(self, prediction_error: float):
        """Mark this chunk as processed with the resulting prediction error."""
        self.processed = True
        self.prediction_error = prediction_error
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "text": self.text,
            "source": self.source,
            "timestamp": self.timestamp,
            "priority": self.priority,
            "metadata": self.metadata,
            "chunk_id": self.chunk_id,
            "processed": self.processed,
            "prediction_error": self.prediction_error,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StreamChunk":
        """Create from dictionary."""
        return cls(
            text=data["text"],
            source=data["source"],
            timestamp=data.get("timestamp", time.time()),
            priority=data.get("priority", 0.0),
            metadata=data.get("metadata", {}),
            chunk_id=data.get("chunk_id", str(uuid.uuid4())),
        )
    
    @classmethod
    def user_message(cls, text: str, **metadata) -> "StreamChunk":
        """Factory for creating user message chunks (highest priority)."""
        return cls(
            text=text,
            source="user",
            priority=1.0,
            metadata=metadata,
        )
    
    @classmethod
    def rss_article(cls, title: str, summary: str, feed_name: str, url: str, **metadata) -> "StreamChunk":
        """Factory for creating RSS article chunks."""
        text = f"[{feed_name}] {title}: {summary}"
        return cls(
            text=text,
            source="rss",
            priority=0.3,  # Medium-low priority
            metadata={"feed_name": feed_name, "url": url, "title": title, **metadata},
        )
    
    @classmethod
    def file_event(cls, path: str, event_type: str, content: Optional[str] = None, **metadata) -> "StreamChunk":
        """Factory for creating file watcher event chunks."""
        if content:
            text = f"[File {event_type}] {path}: {content[:500]}"
        else:
            text = f"[File {event_type}] {path}"
        return cls(
            text=text,
            source="file_watcher",
            priority=0.2,  # Low priority
            metadata={"path": path, "event_type": event_type, **metadata},
        )
    
    @classmethod
    def log_line(cls, line: str, log_path: str, **metadata) -> "StreamChunk":
        """Factory for creating system log chunks."""
        text = f"[Log] {line}"
        return cls(
            text=text,
            source="system_log",
            priority=0.1,  # Lowest priority
            metadata={"log_path": log_path, **metadata},
        )


@dataclass
class StreamStats:
    """Statistics for stream processing."""
    total_chunks: int = 0
    chunks_by_source: Dict[str, int] = field(default_factory=dict)
    total_errors: int = 0
    avg_prediction_error: float = 0.0
    last_chunk_timestamp: Optional[float] = None
    
    def record_chunk(self, chunk: StreamChunk):
        """Record a processed chunk."""
        self.total_chunks += 1
        self.chunks_by_source[chunk.source] = self.chunks_by_source.get(chunk.source, 0) + 1
        self.last_chunk_timestamp = chunk.timestamp
        
        if chunk.prediction_error is not None:
            # Running average
            n = self.total_chunks
            self.avg_prediction_error = (
                (self.avg_prediction_error * (n - 1) + chunk.prediction_error) / n
            )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "total_chunks": self.total_chunks,
            "chunks_by_source": self.chunks_by_source,
            "total_errors": self.total_errors,
            "avg_prediction_error": self.avg_prediction_error,
            "last_chunk_timestamp": self.last_chunk_timestamp,
        }
