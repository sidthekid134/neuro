import logging
import time
from src.homeostasis.models import SystemStatus

logger = logging.getLogger(__name__)

class StatusEvaluator:
    """
    Determines system status based on glucose levels.
    """
    def __init__(self, config):
        self.config = config

    def evaluate_status(self, glucose: float) -> SystemStatus:
        if glucose < self.config.starvation_threshold:
            return SystemStatus.CRITICAL
        elif glucose > self.config.abundance_threshold:
            return SystemStatus.ABUNDANCE
        elif glucose < 0.5: # Arbitrary "tired" threshold for now
            return SystemStatus.TIRED
        else:
            return SystemStatus.NORMAL
