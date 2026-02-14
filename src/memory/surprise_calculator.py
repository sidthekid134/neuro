import logging
import mlx.core as mx
from typing import Optional, List

logger = logging.getLogger(__name__)


class SurpriseCalculator:
    """
    Calculates surprise (average negative log-probability) for generated sequences.
    Uses real logprobs from stream_generate rather than a separate forward pass.
    """
    def __init__(self, model):
        self.model = model

    def calculate_surprise(
        self,
        token_ids: Optional[List[int]] = None,
        logprobs: Optional[List[mx.array]] = None,
    ) -> float:
        """
        Computes the surprise score for a generated sequence.
        Surprise = mean(-log P(token_i)) across all generated tokens.

        Args:
            token_ids: List of generated token IDs.
            logprobs: List of log-probability vectors (one per token).

        Returns:
            Average surprise (nats). Higher = more surprising.
        """
        if not token_ids or not logprobs:
            logger.warning("Surprise calculation skipped: no token data provided")
            return 0.0

        try:
            total_nll = 0.0
            count = 0
            for token_id, lp_vector in zip(token_ids, logprobs):
                total_nll += -lp_vector[token_id].item()
                count += 1

            if count == 0:
                return 0.0

            mean_surprise = total_nll / count
            return float(mean_surprise)
        except Exception as e:
            logger.error(f"Error calculating surprise: {e}")
            return 0.0
