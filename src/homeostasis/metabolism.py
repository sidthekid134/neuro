"""
Metabolic System - Virtual Glucose (Section 8.1) - Mark IV Architecture.

Metabolic Load (L_t) is a hard constraint derived from hardware telemetry.
It dictates the "energy price" of thought.

Mark IV Updates:
- Glucose Formula: G_t = Battery * Thermal_Headroom (Removed CPU idle factor)
- Cost Model: SSM (1 unit) vs Transformer (10 + N^2 units)
- Thresholds: Starvation < 20%, Abundance > 80%
"""

import logging
import psutil
import time
from dataclasses import dataclass
from typing import Dict, Any

logger = logging.getLogger(__name__)

@dataclass
class MetabolicState:
    glucose: float = 1.0
    metabolic_load: float = 0.0
    battery_level: float = 1.0
    thermal_headroom: float = 1.0
    is_starving: bool = False
    is_abundant: bool = False
    daydreaming: bool = False  # New in Mark IV

class MetabolicSystem:
    """
    Manages the organism's energy budget.
    """
    
    def __init__(self, config):
        self.config = config
        
        # Consumption costs (units per token)
        self.COSTS = {
            "ssm": 1.0,           # System 1 (O(1))
            "transformer": 10.0,  # System 2 Base Cost
            "shadow": 5.0
        }
        
        # Scale factor to map units to glucose drain
        self.COST_SCALE = 0.0001
        
        self.glucose = 1.0
        self.metabolic_load = 0.0
        
        # Thresholds (Mark IV)
        self.STARVATION_THRESHOLD = 0.1
        self.ABUNDANCE_THRESHOLD = 0.3
        
        logger.info("MetabolicSystem initialized (Mark IV)")

    def update_glucose(self) -> float:
        """
        Recalculate G_t based on hardware telemetry.
        Mark IV Formula: G_t = P_battery * T_thermal_headroom
        """
        # 1. Battery (P_battery)
        battery = psutil.sensors_battery()
        p_battery = battery.percent / 100.0 if battery else 1.0
        
        # 2. Thermal Headroom (T_thermal)
        # Mocking thermal for now
        t_thermal = 1.0 
        
        # Mark IV: Removed CPU idle factor to allow high utilization if battery/thermal permits
        
        # Calculate Base Glucose Availability
        hardware_glucose = p_battery * t_thermal
        
        # Refill rate: 5% per update towards hardware limit
        self.glucose = self.glucose + (hardware_glucose - self.glucose) * 0.05
        
        # Clamp
        self.glucose = max(0.0, min(1.0, self.glucose))
        
        return self.glucose

    def consume(self, system: str, tokens: int, complexity_n: int = 0):
        """
        Deduct energy based on the system used.
        
        Args:
            system: "ssm", "transformer", or "shadow"
            tokens: Number of tokens generated
            complexity_n: Sequence length (for Transformer N^2 cost)
        """
        base_cost = self.COSTS.get(system, 1.0)
        
        # Add N^2 cost for Transformer
        if system == "transformer" and complexity_n > 0:
            # Normalized N^2 factor (scaled down to be reasonable)
            n_squared_cost = (complexity_n / 1000.0) ** 2 * 5.0
            base_cost += n_squared_cost
            
        drain = base_cost * tokens * self.COST_SCALE
        self.glucose = max(0.0, self.glucose - drain)
        
        # Add to metabolic load (accumulated fatigue)
        self.metabolic_load += drain

    @property
    def is_starving(self) -> bool:
        return self.glucose < self.STARVATION_THRESHOLD

    @property
    def is_abundant(self) -> bool:
        return self.glucose > self.ABUNDANCE_THRESHOLD
        
    @property
    def is_daydreaming(self) -> bool:
        """Daydreaming enabled in Abundance mode."""
        return self.is_abundant

    def get_stats(self) -> Dict[str, Any]:
        return {
            "glucose": round(self.glucose, 4),
            "metabolic_load": round(self.metabolic_load, 4),
            "is_starving": self.is_starving,
            "is_abundant": self.is_abundant,
            "daydreaming": self.is_daydreaming,
        }
