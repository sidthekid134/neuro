from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional
from src.homeostasis.models import SystemStatus

@dataclass
class LoopState:
    """
    Represents the current state of the main control loop.
    """
    current_perplexity: float = 0.0
    homeostatic_pressure: float = 0.0
    token_count: int = 0
    last_measurement_time: float = field(default_factory=lambda: datetime.now().timestamp())
    sleep_mode_active: bool = False
    generation_buffer: str = ""
    status: SystemStatus = SystemStatus.ALERT
