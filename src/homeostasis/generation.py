import logging
import time
from typing import Optional
from src.homeostasis.models import HomeostaticState, SystemStatus

logger = logging.getLogger(__name__)

class GenerationMonitor:
    """
    Monitors generation for critical status and throttles if needed.
    """
    def __init__(self):
        pass

    def check_and_interrupt(self, state: HomeostaticState, current_output: str) -> str:
        """
        Checks if status is CRITICAL. If so, appends message.
        """
        if state.status == SystemStatus.CRITICAL:
            logger.warning("CRITICAL status detected during generation. Throttling...")
            
            # Append message
            interrupted_output = current_output + "\n[System exhausted. Ending response.]"
            
            return interrupted_output
            
        return current_output
