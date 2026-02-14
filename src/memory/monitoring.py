import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)

class MemoryMonitor:
    """
    Tracks metrics for the memory system.
    """
    def __init__(self):
        self.metrics = {
            "total_episodes_stored": 0,
            "total_consolidations": 0,
            "total_memory_freed": 0,
            "average_surprise_score": 0.0,
            "generation_interruptions": 0
        }
        self._surprise_sum = 0.0
        self._surprise_count = 0

    def record_episode(self, surprise_score: float, tokens: int, memory_size_mb: float, consolidation_triggered: bool):
        self.metrics["total_episodes_stored"] += 1
        
        self._surprise_sum += surprise_score
        self._surprise_count += 1
        self.metrics["average_surprise_score"] = self._surprise_sum / self._surprise_count
        
        if consolidation_triggered:
            self.metrics["total_consolidations"] += 1

    def get_metrics(self) -> Dict[str, Any]:
        return self.metrics
