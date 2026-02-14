import os
import logging
import shutil
from pathlib import Path
from typing import Optional, Callable
from src.config import ConfigManager

logger = logging.getLogger(__name__)

class MemoryMonitor:
    """
    Tracks memory usage (specifically ChromaDB size) and manages cleanup thresholds.
    """
    def __init__(self, config: ConfigManager):
        self.config = config
        self.db_path = Path(config.DB_PATH)

    def get_memory_usage_mb(self) -> float:
        """
        Calculates the size of the ChromaDB directory in MB.
        """
        if not self.db_path.exists():
            return 0.0
        
        total_size = 0
        for dirpath, dirnames, filenames in os.walk(self.db_path):
            for f in filenames:
                fp = os.path.join(dirpath, f)
                # skip if it is symbolic link
                if not os.path.islink(fp):
                    total_size += os.path.getsize(fp)
        
        return total_size / (1024 * 1024)

    def check_memory_threshold(self) -> bool:
        """
        Checks if memory usage exceeds the configured threshold.
        """
        usage = self.get_memory_usage_mb()
        return usage >= self.config.MEMORY_THRESHOLD_MB

    def get_memory_status(self) -> dict:
        """
        Returns current memory metrics.
        """
        usage = self.get_memory_usage_mb()
        return {
            "usage_mb": usage,
            "threshold_mb": self.config.MEMORY_THRESHOLD_MB,
            "is_overflow": usage >= self.config.MEMORY_THRESHOLD_MB
        }
