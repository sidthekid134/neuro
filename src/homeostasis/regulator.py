import logging
from typing import Dict, Any, Optional, List
import mlx.core as mx
from src.homeostasis.models import HomeostaticState, HomeostasisConfig, SystemStatus
from src.homeostasis.pressure import PerplexityCalculator, MetabolicLoadAccumulator
from src.homeostasis.status import StatusEvaluator
from src.homeostasis.generation import GenerationMonitor
from src.homeostasis.metabolism import MetabolicSystem
from src.memory.hippocampus import Hippocampus

logger = logging.getLogger(__name__)


class AllostasisController:
    """
    Predictive Regulation (Section 8.3).
    
    The system does not just react to errors; it anticipates them.
    Predicts cognitive load based on context triggers and proactively allocates resources.
    """
    def __init__(self):
        pass
        
    def predict_load(self, context: str) -> float:
        """
        Predict upcoming cognitive load based on context.
        
        Args:
            context: User input or environmental context.
            
        Returns:
            Predicted load factor [0, 1]
        """
        # Simple heuristics for now
        predicted_load = 0.0
        
        # Code context triggers high load
        if "```" in context or "def " in context or "class " in context:
            predicted_load += 0.5
            
        # "Solve" or "Calculate" implies work
        if "solve" in context.lower() or "calculate" in context.lower():
            predicted_load += 0.3
            
        return min(1.0, predicted_load)
        
    def allocate_resources(self, predicted_load: float, metabolism: MetabolicSystem):
        """
        Proactively allocate resources based on prediction.
        
        Args:
            predicted_load: Predicted load [0, 1]
            metabolism: The metabolic system to adjust
        """
        if predicted_load > 0.5:
            logger.info(f"Allostasis: High load predicted ({predicted_load:.2f}). Allocating glucose.")
            pass


class HomeostaticRegulator:
    """
    Main orchestrator for the Homeostatic Regulation System.
    Manages metabolic load and glucose levels.
    """
    def __init__(self, config: HomeostasisConfig, hippocampus: Hippocampus, model):
        self.config = config
        self.state = HomeostaticState()
        
        # Components
        self.perplexity_calc = PerplexityCalculator(model)
        self.load_acc = MetabolicLoadAccumulator(config)
        self.status_eval = StatusEvaluator(config)
        self.gen_monitor = GenerationMonitor()
        self.metabolism = MetabolicSystem(config)
        self.allostasis = AllostasisController()

    def update_with_generation(self, 
                             token_ids: Optional[List[int]] = None,
                             logprobs: Optional[List[mx.array]] = None,
                             tokens_generated: int = 0) -> HomeostaticState:
        """
        Updates homeostatic state based on a generation step.
        Uses real token IDs and logprobs from stream_generate.
        
        Note: Energy consumption is now handled explicitly via consume()
        to support granular SSM/Transformer attribution.
        """
        # 1. Calculate Perplexity from real data
        perplexity = self.perplexity_calc.calculate_perplexity(token_ids, logprobs)
        self.state.perplexity_history.append(perplexity)
        
        # 2. Accumulate Metabolic Load
        self.state.metabolic_load = self.load_acc.accumulate_load(
            self.state.metabolic_load, perplexity, tokens_generated
        )
        self.state.token_count += tokens_generated
        
        # 3. Update Glucose via Metabolic System (refill only)
        self.metabolism.update_glucose()
        self.state.glucose = self.metabolism.glucose
        
        # 4. Evaluate Status
        self.state.status = self.status_eval.evaluate_status(self.state.glucose)
            
        return self.state
    
    def update_with_observation(self,
                               perplexity: float,
                               tokens_processed: int = 0) -> HomeostaticState:
        """
        Updates homeostatic state based on a stream observation.
        """
        # 1. Record perplexity
        self.state.perplexity_history.append(perplexity)
        
        # Trim history to prevent unbounded growth
        max_history = 1000
        if len(self.state.perplexity_history) > max_history:
            self.state.perplexity_history = self.state.perplexity_history[-max_history:]
        
        # 2. Accumulate load (at a lower rate than generation)
        observation_weight = 0.1  # 10% of normal rate
        load_increase = (perplexity * self.config.perplexity_weight * observation_weight) + \
                           (tokens_processed * self.config.base_rate * observation_weight)
        
        self.state.metabolic_load += load_increase
        self.state.token_count += tokens_processed
        
        # 3. Update Glucose
        self.metabolism.update_glucose()
        self.metabolism.consume("ssm", tokens_processed) # Observation is cheap (SSM)
        self.state.glucose = self.metabolism.glucose
        
        # 4. Evaluate Status
        self.state.status = self.status_eval.evaluate_status(self.state.glucose)
        
        return self.state
    
    def consume(self, system: str, tokens: int, complexity_n: int = 0):
        """Delegate consumption to metabolic system."""
        self.metabolism.consume(system, tokens, complexity_n)
        self.state.glucose = self.metabolism.glucose
        # Re-evaluate status after consumption
        self.state.status = self.status_eval.evaluate_status(self.state.glucose)

    @property
    def is_starving(self) -> bool:
        return self.metabolism.is_starving

    @property
    def is_abundant(self) -> bool:
        return self.metabolism.is_abundant

    def predict_and_allocate(self, context: str):
        """
        Run allostatic prediction and allocation.
        """
        load = self.allostasis.predict_load(context)
        self.allostasis.allocate_resources(load, self.metabolism)
    
    def get_recent_perplexity(self, n: int = 10) -> float:
        """Get average perplexity over the last n observations."""
        if not self.state.perplexity_history:
            return 0.0
        recent = self.state.perplexity_history[-n:]
        return sum(recent) / len(recent)

    def get_status(self) -> Dict[str, Any]:
        return {
            "metabolic_load": self.state.metabolic_load,
            "glucose": self.state.glucose,
            "status": self.state.status.value,
            "token_count": self.state.token_count,
            "recent_perplexity": self.get_recent_perplexity(),
            "daydreaming": self.metabolism.is_daydreaming,
        }
