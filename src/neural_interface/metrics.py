"""
Neural Interface Metrics

Canonical source for perplexity and surprise calculations.
Other modules (homeostasis/pressure.py, memory/surprise_calculator.py) have
their own implementations for historical reasons, but new code should use this.

Perplexity: exp(mean(-log P(token_i))) — measures model uncertainty
Surprise: mean(-log P(token_i)) — raw prediction error signal
"""

import logging
import math
import mlx.core as mx
from typing import List, Optional

logger = logging.getLogger(__name__)


class MetricsCalculator:
    """
    Calculates inference metrics from real logprobs produced by stream_generate.
    
    This is the canonical implementation for:
    - Perplexity: exp(mean NLL) — used for homeostasis sleep pressure
    - Surprise: mean NLL — used for memory consolidation gating
    """
    def calculate_perplexity_from_logprobs(
        self, tokens: List[int], logprobs: List[mx.array]
    ) -> float:
        """
        Computes perplexity from real per-token log-probability vectors.
        perplexity = exp(mean(-log P(token_i)))
        """
        try:
            if not tokens or not logprobs:
                return 0.0

            total_nll = 0.0
            for token_id, lp_vector in zip(tokens, logprobs):
                total_nll += -lp_vector[token_id].item()

            avg_nll = total_nll / len(tokens)
            return math.exp(avg_nll)
        except Exception as e:
            logger.error(f"Error calculating perplexity: {e}")
            return 0.0

    def calculate_surprise_from_logprobs(
        self, tokens: List[int], logprobs: List[mx.array]
    ) -> float:
        """
        Computes average surprise (mean negative log-prob) from real data.
        """
        try:
            if not tokens or not logprobs:
                return 0.0

            total_nll = 0.0
            for token_id, lp_vector in zip(tokens, logprobs):
                total_nll += -lp_vector[token_id].item()

            return total_nll / len(tokens)
        except Exception as e:
            logger.error(f"Error calculating surprise: {e}")
            return 0.0
