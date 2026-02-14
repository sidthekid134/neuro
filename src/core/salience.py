"""
Salience Detector - Determines when the system should speak.

Evaluates incoming chunks and perception results to decide:
1. User prompts: Always respond
2. Anomalies: High prediction error may warrant spontaneous output
3. Pattern matches: Configurable topics/keywords to watch for
4. Insights: Patterns across multiple chunks

Includes cooldown logic to prevent excessive spontaneous output.
"""

import asyncio
import logging
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Dict, Any, Optional, Set

from src.stream.models import StreamChunk
from src.core.prediction_loop import PerceptionResult

logger = logging.getLogger(__name__)


class SalienceReason(Enum):
    """Reason why something is salient."""
    USER_PROMPT = "user_prompt"
    ANOMALY = "anomaly"
    PATTERN_MATCH = "pattern_match"
    THRESHOLD_CROSSED = "threshold_crossed"
    TOPIC_OF_INTEREST = "topic_of_interest"


@dataclass
class SalienceEvent:
    """An event that warrants attention or response."""
    reason: SalienceReason
    priority: float  # 0.0 to 1.0
    chunk: Optional[StreamChunk] = None
    perception_result: Optional[PerceptionResult] = None
    matched_patterns: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    
    @property
    def requires_response(self) -> bool:
        """Check if this event requires a direct response."""
        return self.reason == SalienceReason.USER_PROMPT
    
    @property
    def allows_spontaneous(self) -> bool:
        """Check if this event allows spontaneous output."""
        return self.reason in (
            SalienceReason.ANOMALY,
            SalienceReason.PATTERN_MATCH,
            SalienceReason.TOPIC_OF_INTEREST,
        )


@dataclass
class SalienceStats:
    """Statistics for salience detection."""
    total_evaluations: int = 0
    user_prompts: int = 0
    anomalies_detected: int = 0
    pattern_matches: int = 0
    spontaneous_outputs: int = 0
    outputs_suppressed_by_cooldown: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_evaluations": self.total_evaluations,
            "user_prompts": self.user_prompts,
            "anomalies_detected": self.anomalies_detected,
            "pattern_matches": self.pattern_matches,
            "spontaneous_outputs": self.spontaneous_outputs,
            "outputs_suppressed_by_cooldown": self.outputs_suppressed_by_cooldown,
        }


class SalienceDetector:
    """
    Determines when the system should generate output.
    
    Handles:
    - User prompts (always respond)
    - Anomaly detection (high prediction error)
    - Pattern matching (keywords, topics)
    - Cooldown management (prevent chatty behavior)
    """
    
    def __init__(
        self,
        anomaly_threshold: float = 3.0,
        spontaneous_cooldown: float = 60.0,
        min_spontaneous_priority: float = 0.5,
        watch_patterns: Optional[List[str]] = None,
        topics_of_interest: Optional[List[str]] = None,
    ):
        """
        Args:
            anomaly_threshold: Prediction error above this triggers anomaly
            spontaneous_cooldown: Min seconds between spontaneous outputs
            min_spontaneous_priority: Min priority for spontaneous output
            watch_patterns: Regex patterns to watch for
            topics_of_interest: Keywords/topics that increase salience
        """
        self.anomaly_threshold = anomaly_threshold
        self.spontaneous_cooldown = spontaneous_cooldown
        self.min_spontaneous_priority = min_spontaneous_priority
        
        # Compile watch patterns
        self.watch_patterns: List[re.Pattern] = []
        if watch_patterns:
            for pattern in watch_patterns:
                try:
                    self.watch_patterns.append(re.compile(pattern, re.IGNORECASE))
                except re.error as e:
                    logger.warning(f"Invalid watch pattern '{pattern}': {e}")
        
        # Topics of interest (simple keyword matching)
        self.topics_of_interest: Set[str] = set()
        if topics_of_interest:
            self.topics_of_interest = {t.lower() for t in topics_of_interest}
        
        # Cooldown state
        self._last_spontaneous_output: float = 0.0
        self._pending_events: List[SalienceEvent] = []
        
        # Statistics
        self.stats = SalienceStats()
    
    def evaluate_chunk(self, chunk: StreamChunk) -> Optional[SalienceEvent]:
        """
        Evaluate a stream chunk for salience.
        
        Called before perception to catch user prompts immediately.
        
        Args:
            chunk: The stream chunk to evaluate
        
        Returns:
            SalienceEvent if chunk is salient, None otherwise
        """
        self.stats.total_evaluations += 1
        
        # User prompts are always salient
        if chunk.source == "user":
            self.stats.user_prompts += 1
            return SalienceEvent(
                reason=SalienceReason.USER_PROMPT,
                priority=1.0,
                chunk=chunk,
            )
        
        # Check for pattern matches
        matched_patterns = self._check_patterns(chunk.text)
        if matched_patterns:
            self.stats.pattern_matches += 1
            return SalienceEvent(
                reason=SalienceReason.PATTERN_MATCH,
                priority=0.7,
                chunk=chunk,
                matched_patterns=matched_patterns,
            )
        
        # Check for topics of interest
        matched_topics = self._check_topics(chunk.text)
        if matched_topics:
            return SalienceEvent(
                reason=SalienceReason.TOPIC_OF_INTEREST,
                priority=0.5,
                chunk=chunk,
                matched_patterns=matched_topics,
            )
        
        return None
    
    def evaluate_perception(self, result: PerceptionResult) -> Optional[SalienceEvent]:
        """
        Evaluate a perception result for salience.
        
        Called after perception to detect anomalies.
        
        Args:
            result: The perception result
        
        Returns:
            SalienceEvent if result is salient, None otherwise
        """
        # Anomaly detection
        if result.is_surprising and result.prediction_error > self.anomaly_threshold:
            self.stats.anomalies_detected += 1
            
            # Priority scales with prediction error
            priority = min(1.0, result.prediction_error / (self.anomaly_threshold * 2))
            
            return SalienceEvent(
                reason=SalienceReason.ANOMALY,
                priority=priority,
                chunk=result.chunk,
                perception_result=result,
                metadata={
                    "prediction_error": result.prediction_error,
                    "perplexity": result.perplexity,
                }
            )
        
        return None
    
    def should_output_spontaneous(self, event: SalienceEvent) -> bool:
        """
        Check if a spontaneous output should be generated.
        
        Applies cooldown and priority checks.
        
        Args:
            event: The salience event
        
        Returns:
            True if output should be generated
        """
        # User prompts always get responses
        if event.requires_response:
            return True
        
        # Check priority
        if event.priority < self.min_spontaneous_priority:
            return False
        
        # Check cooldown
        elapsed = time.time() - self._last_spontaneous_output
        if elapsed < self.spontaneous_cooldown:
            self.stats.outputs_suppressed_by_cooldown += 1
            logger.debug(
                f"Spontaneous output suppressed by cooldown "
                f"({elapsed:.1f}s < {self.spontaneous_cooldown}s)"
            )
            return False
        
        return True
    
    def record_spontaneous_output(self):
        """Record that a spontaneous output was generated."""
        self._last_spontaneous_output = time.time()
        self.stats.spontaneous_outputs += 1
    
    def _check_patterns(self, text: str) -> List[str]:
        """Check text against watch patterns."""
        matches = []
        for pattern in self.watch_patterns:
            if pattern.search(text):
                matches.append(pattern.pattern)
        return matches
    
    def _check_topics(self, text: str) -> List[str]:
        """Check text for topics of interest."""
        text_lower = text.lower()
        matches = []
        for topic in self.topics_of_interest:
            if topic in text_lower:
                matches.append(topic)
        return matches
    
    def add_watch_pattern(self, pattern: str):
        """Add a regex pattern to watch for."""
        try:
            compiled = re.compile(pattern, re.IGNORECASE)
            self.watch_patterns.append(compiled)
            logger.info(f"Added watch pattern: {pattern}")
        except re.error as e:
            logger.error(f"Invalid pattern '{pattern}': {e}")
    
    def add_topic_of_interest(self, topic: str):
        """Add a topic to watch for."""
        self.topics_of_interest.add(topic.lower())
        logger.info(f"Added topic of interest: {topic}")
    
    def get_cooldown_remaining(self) -> float:
        """Get seconds remaining in cooldown."""
        elapsed = time.time() - self._last_spontaneous_output
        remaining = self.spontaneous_cooldown - elapsed
        return max(0.0, remaining)
    
    def is_in_cooldown(self) -> bool:
        """Check if currently in cooldown period."""
        return self.get_cooldown_remaining() > 0
    
    def get_stats(self) -> Dict[str, Any]:
        """Get salience detector statistics."""
        return {
            "stats": self.stats.to_dict(),
            "cooldown_remaining": self.get_cooldown_remaining(),
            "is_in_cooldown": self.is_in_cooldown(),
            "anomaly_threshold": self.anomaly_threshold,
            "spontaneous_cooldown": self.spontaneous_cooldown,
            "watch_patterns_count": len(self.watch_patterns),
            "topics_count": len(self.topics_of_interest),
        }
