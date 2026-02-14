"""
Sleep Manager - Memory consolidation cycle management.

Manages periodic "sleep" consolidation cycles triggered by token generation
volume or memory pressure. In the Mark III architecture, this acts as a
lightweight consolidation trigger rather than a full offline sleep cycle,
working alongside the continuous Shadow Thread.
"""

import logging
import time
from typing import Dict, Any

from src.memory.hippocampus import Hippocampus

logger = logging.getLogger(__name__)

# Default sleep thresholds
DEFAULT_TOKEN_THRESHOLD = 10_000  # Tokens generated before considering sleep
DEFAULT_MIN_INTERVAL_SECONDS = 3600  # Minimum time between sleep cycles (1 hour)


class SleepManager:
    """
    Manages sleep/consolidation cycles based on token generation pressure.

    Tracks cumulative tokens generated and triggers consolidation when
    the threshold is exceeded, respecting a minimum interval between cycles.
    """

    def __init__(self, hippocampus: Hippocampus,
                 token_threshold: int = DEFAULT_TOKEN_THRESHOLD,
                 min_interval_seconds: float = DEFAULT_MIN_INTERVAL_SECONDS):
        self.hippocampus = hippocampus
        self.token_threshold = token_threshold
        self.min_interval_seconds = min_interval_seconds

        self.tokens_since_last_sleep = 0
        self.last_sleep_time = time.time()
        self.total_sleep_cycles = 0

        logger.info(
            f"SleepManager initialized (token_threshold={token_threshold}, "
            f"min_interval={min_interval_seconds}s)"
        )

    def should_interrupt_generation(self, tokens_generated: int) -> bool:
        """
        Determines if generation should be interrupted for a consolidation cycle.

        Args:
            tokens_generated: Number of tokens generated in the current interaction.

        Returns:
            True if a sleep cycle should be triggered.
        """
        self.tokens_since_last_sleep += tokens_generated

        if self.tokens_since_last_sleep < self.token_threshold:
            return False

        elapsed = time.time() - self.last_sleep_time
        if elapsed < self.min_interval_seconds:
            return False

        # Also check memory pressure
        size_mb = self.hippocampus.get_buffer_size_mb()
        if size_mb > 0:
            logger.debug(
                f"Sleep check: {self.tokens_since_last_sleep} tokens, "
                f"{size_mb:.1f}MB memory, {elapsed:.0f}s elapsed"
            )

        return True

    def trigger_sleep_cycle(self) -> Dict[str, Any]:
        """
        Executes a consolidation (sleep) cycle.

        Returns:
            Dict with consolidation results and a 'message' key.
        """
        logger.info(
            f"Triggering sleep cycle after {self.tokens_since_last_sleep} tokens"
        )

        # Run hippocampal consolidation
        consolidation_result = self.hippocampus.clear_buffer()

        # Reset counters
        self.tokens_since_last_sleep = 0
        self.last_sleep_time = time.time()
        self.total_sleep_cycles += 1

        result = {
            **consolidation_result,
            "cycle_number": self.total_sleep_cycles,
            "message": (
                f"Memory consolidation cycle {self.total_sleep_cycles} complete — "
                f"{consolidation_result.get('episodes_consolidated', 0)} episodes, "
                f"{consolidation_result.get('size_mb', 0):.1f}MB"
            ),
        }

        logger.info(result["message"])
        return result
