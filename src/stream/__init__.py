"""
Stream Module - Continuous Input Feeds for the Organism

Provides abstractions for various input sources (RSS, file watcher, logs)
that feed the continuous perception loop.
"""

from src.stream.models import StreamChunk
from src.stream.manager import StreamManager

__all__ = ["StreamChunk", "StreamManager"]
