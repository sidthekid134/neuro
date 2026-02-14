import logging
import math
import mlx.core as mx
from typing import Optional, List

logger = logging.getLogger(__name__)


class PerplexityCalculator:
    """
    Calculates perplexity from real logprobs produced by stream_generate.
    """
    def __init__(self, model):
        self.model = model

    def calculate_perplexity(
        self,
        token_ids: Optional[List[int]] = None,
        logprobs: Optional[List[mx.array]] = None,
    ) -> float:
        """
        Computes perplexity = exp(mean(-log P(token_i))) from real logprobs.

        Args:
            token_ids: List of generated token IDs.
            logprobs: List of log-probability vectors (one per token).

        Returns:
            Perplexity value. Higher = model was more uncertain.
        """
        if not token_ids or not logprobs:
            logger.warning("Perplexity calculation skipped: no token data provided")
            return 0.0

        try:
            total_nll = 0.0
            count = 0
            for token_id, lp_vector in zip(token_ids, logprobs):
                total_nll += -lp_vector[token_id].item()
                count += 1

            if count == 0:
                return 0.0

            avg_nll = total_nll / count
            perplexity = math.exp(avg_nll)
            return float(perplexity)
        except Exception as e:
            logger.error(f"Error calculating perplexity: {e}")
            return 0.0


class MetabolicLoadAccumulator:
    """
    Manages the accumulation of metabolic load.
    """
    def __init__(self, config):
        self.config = config

    def accumulate_load(self, 
                          current_load: float, 
                          perplexity: float, 
                          tokens_generated: int) -> float:
        """
        Formula: load += (perplexity * weight) + (tokens * base_rate)
        """
        increase = (perplexity * self.config.perplexity_weight) + \
                   (tokens_generated * self.config.base_rate)
        
        new_load = current_load + increase
        return new_load
