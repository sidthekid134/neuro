from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime
from src.homeostasis.models import SystemStatus

class HomeostaticStateSchema(BaseModel):
    sleep_pressure: float
    status: str
    last_sleep_timestamp: float
    token_count: int
    perplexity_history: List[float]

class HomeostasisConfigSchema(BaseModel):
    base_rate: float
    perplexity_weight: float
    critical_threshold: float
    tired_threshold: float
    memory_limit_mb: float
    sleep_duration_seconds: float
