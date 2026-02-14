"""
Metabolic System - Virtual Glucose (Section 8.1)

Metabolic Load (L_t) is a hard constraint derived from hardware telemetry.
It dictates the "energy price" of thought.

Glucose (G_t) Calculation:
    G_t = P_battery * T_thermal_headroom * C_idle

Consumption Rates:
    System 1 (Reflex): 1 unit/token
    System 2 (Simulation): 10 units/token
    Shadow Thread (Plasticity): 5 units/token

Protocols:
    Starvation (G_t < 0.3): Inhibit System 2 and Shadow Thread.
    Abundance (G_t > 0.8): Disinhibit Dopamine (curiosity).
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
    cpu_idle: float = 1.0
    is_starving: bool = False
    is_abundant: bool = False

class MetabolicSystem:
    """
    Manages the organism's energy budget.
    """
    
    def __init__(self, config):
        self.config = config
        
        # Consumption costs (units per token)
        self.COSTS = {
            "system1": 1.0,
            "system2": 10.0,
            "shadow": 5.0
        }
        
        # Scale factor to map units to glucose drain
        # If glucose is 0-1, and we want 1000 tokens of S1 to drain 10%
        # 1000 * 1 * scale = 0.1 => scale = 0.0001
        self.COST_SCALE = 0.0001
        
        self.glucose = 1.0
        self.metabolic_load = 0.0
        
        # Thresholds
        self.STARVATION_THRESHOLD = 0.3
        self.ABUNDANCE_THRESHOLD = 0.8
        
        logger.info("MetabolicSystem initialized")

    def update_glucose(self) -> float:
        """
        Recalculate G_t based on hardware telemetry.
        G_t = P_battery * T_thermal_headroom * C_idle
        """
        # 1. Battery (P_battery)
        battery = psutil.sensors_battery()
        p_battery = battery.percent / 100.0 if battery else 1.0
        
        # 2. Thermal Headroom (T_thermal)
        # Mocking thermal for now as it's platform specific and tricky in python
        # On Mac, `sysctl` is needed. We'll assume 1.0 (cool) for now unless we add platform code.
        t_thermal = 1.0 
        
        # 3. CPU Idle (C_idle)
        # cpu_percent returns usage, so idle = 1 - usage
        cpu_usage = psutil.cpu_percent(interval=None) / 100.0
        c_idle = 1.0 - cpu_usage
        
        # Calculate Base Glucose Availability from Hardware
        # This acts as a "cap" or "refill rate"
        hardware_glucose = p_battery * t_thermal * c_idle
        
        # We blend the hardware availability with the current internal glucose
        # to simulate a "tank" that refills based on hardware state
        # Refill rate: 5% per update towards hardware limit
        self.glucose = self.glucose + (hardware_glucose - self.glucose) * 0.05
        
        # Clamp
        self.glucose = max(0.0, min(1.0, self.glucose))
        
        return self.glucose

    def consume(self, system: str, tokens: int):
        """
        Deduct energy based on the system used.
        """
        cost = self.COSTS.get(system, 1.0)
        drain = cost * tokens * self.COST_SCALE
        self.glucose = max(0.0, self.glucose - drain)
        
        # Add to metabolic load (accumulated fatigue)
        self.metabolic_load += drain

    @property
    def is_starving(self) -> bool:
        return self.glucose < self.STARVATION_THRESHOLD

    @property
    def is_abundant(self) -> bool:
        return self.glucose > self.ABUNDANCE_THRESHOLD

    def get_stats(self) -> Dict[str, Any]:
        return {
            "glucose": round(self.glucose, 4),
            "metabolic_load": round(self.metabolic_load, 4),
            "is_starving": self.is_starving,
            "is_abundant": self.is_abundant,
        }
