from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional
from datetime import datetime
import time

class SystemStatus(Enum):
    NORMAL = "NORMAL"
    TIRED = "TIRED"     # High metabolic load
    CRITICAL = "CRITICAL" # Starvation
    ABUNDANCE = "ABUNDANCE" # High glucose

@dataclass
class HomeostasisConfig:
    base_rate: float = 0.01
    perplexity_weight: float = 0.1
    # Metabolic thresholds
    starvation_threshold: float = 0.3
    abundance_threshold: float = 0.8
    memory_limit_mb: float = 500.0

@dataclass
class HomeostaticState:
    glucose: float = 1.0  # Starts full
    metabolic_load: float = 0.0
    status: SystemStatus = SystemStatus.NORMAL
    last_update_timestamp: float = field(default_factory=time.time)
    token_count: int = 0
    perplexity_history: List[float] = field(default_factory=list)
