"""
System 1: The Autonomic Stream (Habitual) - Section 2.1

Rapid, low-cost token generation based on frozen pre-trained weights.
This is the "default mode" network.

Hardware Mapping: Executed on the Apple Neural Engine (NE) for maximum power efficiency.
Characteristics: High speed, low latency, heuristic-based.

Uses KV caching for incremental token generation — each new token only
requires a single forward pass over that token, not the entire sequence.
"""

import logging
from typing import List, Dict, Optional, Any

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache

logger = logging.getLogger(__name__)


class System1:
    """
    System 1: The Habitual Stream.
    
    Wraps the frozen model forward pass and returns habitual logits.
    No weight updates are ever applied through this pathway.
    The frozen backbone serves as the stable "default mode" network.
    
    Supports KV-cached generation for efficient autoregressive decoding:
    - create_cache() → creates a fresh KV cache for a new generation
    - prefill(input_ids, cache) → processes the full prompt, fills cache
    - cached_step(token_id, cache) → processes a single new token incrementally
    """
    
    def __init__(self, model, tokenizer):
        """
        Args:
            model: The MLX language model (frozen backbone)
            tokenizer: The model tokenizer
        """
        self.model = model
        self.tokenizer = tokenizer
        self._forward_count = 0
        
        logger.info("System 1 (Habitual) initialized")

    # ─── Cached generation methods ────────────────────────────────────

    def create_cache(self) -> List[Any]:
        """
        Create a fresh KV cache for a new generation session.

        Returns:
            List of KVCache objects (one per transformer layer).
        """
        return make_prompt_cache(self.model)

    def prefill(self, input_ids: mx.array, cache: List[Any]) -> mx.array:
        """
        Prefill the KV cache with prompt tokens and return last-token logits.

        Processes the entire prompt in one forward pass, filling the cache
        with key-value pairs for all prompt positions. Subsequent tokens
        can then be generated incrementally via cached_step().

        Args:
            input_ids: Prompt token IDs [1, seq_len]
            cache: KV cache list from create_cache()

        Returns:
            Logits [vocab_size] for the next-token prediction position.
        """
        logits = self.model(input_ids, cache=cache)
        # Evaluate logits and cache states to ensure they are materialised
        mx.eval(logits)
        mx.eval([c.state for c in cache])
        self._forward_count += 1

        last_logits = logits[0, -1, :]
        if mx.isnan(last_logits).any():
            logger.warning("System 1 prefill produced NaN logits, replacing with zeros")
            return mx.zeros_like(last_logits)
        return last_logits

    def cached_step(self, token_id: int, cache: List[Any]) -> mx.array:
        """
        Process a single new token using the KV cache (incremental decode).

        Only the new token is passed through the model; the cache provides
        the key-value context from all previous positions. This is O(1) in
        sequence length per step (vs O(n) for a full forward pass).

        Args:
            token_id: The token ID to process.
            cache: KV cache list (updated in-place).

        Returns:
            Logits [vocab_size] for the next-token prediction position.
        """
        token_input = mx.array([[token_id]])
        logits = self.model(token_input, cache=cache)
        mx.eval(logits)
        self._forward_count += 1

        last_logits = logits[0, -1, :]
        if mx.isnan(last_logits).any():
            logger.warning("System 1 cached step produced NaN logits, replacing with zeros")
            return mx.zeros_like(last_logits)
        return last_logits

    # ─── Uncached methods (used by gradient sensor, etc.) ─────────────

    def forward(self, input_ids: mx.array) -> mx.array:
        """
        Run the habitual forward pass (uncached, full sequence).
        
        Args:
            input_ids: Token IDs [1, seq_len]
            
        Returns:
            Logits [1, seq_len, vocab_size] from the frozen backbone
        """
        logits = self.model(input_ids)
        mx.eval(logits)
        self._forward_count += 1
        return logits
    
    def get_last_token_logits(self, input_ids: mx.array) -> mx.array:
        """
        Get logits for just the last (next-token prediction) position (uncached).
        
        Args:
            input_ids: Token IDs [1, seq_len]
            
        Returns:
            Logits [vocab_size] for the next token
        """
        logits = self.forward(input_ids)
        
        if mx.isnan(logits).any():
            logger.warning("System 1 produced NaN logits, replacing with zeros")
            return mx.zeros_like(logits[0, -1, :])
            
        return logits[0, -1, :]  # [vocab_size]
    
    def get_stats(self) -> dict:
        return {
            "forward_count": self._forward_count,
        }
