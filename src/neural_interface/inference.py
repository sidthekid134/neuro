import logging
import mlx.core as mx
from typing import Tuple, Dict, Any, List
from src.neural_interface.core import NeuralInterface, GenerationResult

logger = logging.getLogger(__name__)


class InferenceEngine:
    """
    Handles inference with real metrics calculation from stream_generate logprobs.
    """
    def __init__(self, interface: NeuralInterface):
        self.interface = interface

    def generate_with_metrics(
        self, messages: List[Dict[str, str]], max_tokens: int = 256
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Generates text from a messages list and returns real metrics
        computed from the model's actual logprobs.
        """
        gen_result: GenerationResult = self.interface.generate(messages, max_tokens)

        # Compute real surprise and perplexity from actual logprobs
        surprise_score = 0.0
        perplexity = 0.0

        if gen_result.tokens and gen_result.logprobs:
            surprise_score = self._compute_surprise(gen_result.tokens, gen_result.logprobs)
            perplexity = self._compute_perplexity(gen_result.tokens, gen_result.logprobs)

        metrics = {
            "perplexity": perplexity,
            "surprise_score": surprise_score,
            "tokens_generated": gen_result.tokens_generated,
            "token_ids": gen_result.tokens,
            "logprobs": gen_result.logprobs,
            "prompt_tokens": gen_result.prompt_tokens,
            "prompt_tps": gen_result.prompt_tps,
            "generation_tps": gen_result.generation_tps,
            "peak_memory": gen_result.peak_memory,
        }
        return gen_result.text, metrics

    def _compute_surprise(self, tokens: List[int], logprobs: List[mx.array]) -> float:
        """
        Computes the average surprise (negative log-probability) of the generated tokens.
        Surprise = -mean(log P(token_i)) for each generated token.
        """
        try:
            token_surprises = []
            for token_id, lp_vector in zip(tokens, logprobs):
                # lp_vector is the full vocab log-prob vector at this step
                # The surprise for the chosen token is its negative log-prob
                token_nll = -lp_vector[token_id].item()
                token_surprises.append(token_nll)

            if not token_surprises:
                return 0.0

            return sum(token_surprises) / len(token_surprises)
        except Exception as e:
            logger.error(f"Error computing surprise: {e}")
            return 0.0

    def _compute_perplexity(self, tokens: List[int], logprobs: List[mx.array]) -> float:
        """
        Computes perplexity = exp(average negative log-probability).
        """
        try:
            avg_surprise = self._compute_surprise(tokens, logprobs)
            if avg_surprise <= 0.0:
                return 0.0
            import math
            return math.exp(avg_surprise)
        except Exception as e:
            logger.error(f"Error computing perplexity: {e}")
            return 0.0
