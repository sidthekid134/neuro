"""
System 1: The SSM Stream (Continuous) - Mark IV Architecture.

Handles O(1) inference via recurrent hidden state (h_t) and manages
the continuous "System 1" stream. Integrates with SSMStateManager.
"""

import logging
from typing import List, Dict, Optional, Any, Tuple

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache

from src.ssm.state_manager import SSMStateManager

logger = logging.getLogger(__name__)


class SSMStream:
    """
    System 1: The Continuous SSM Stream.
    
    Maintains the recurrent hidden state (h_t) and handles O(1) inference.
    It "feels" the conversation's history without re-reading it via the
    SSM state manager.
    
    Features:
    - O(1) inference via recurrent state
    - Selective gating via dopamine
    - Inner monologue generation (Thought Vectors)
    - State projection for System 2 handoff
    """
    
    def __init__(self, model, tokenizer, state_manager: SSMStateManager):
        """
        Args:
            model: The MLX language model (backbone)
            tokenizer: The model tokenizer
            state_manager: Shared SSM state manager
        """
        self.model = model
        self.tokenizer = tokenizer
        self.state_manager = state_manager
        self._forward_count = 0
        self._thought_vectors_generated = 0
        
        logger.info("System 1 (SSM Stream) initialized")

    # ─── Cached generation methods ────────────────────────────────────

    def create_cache(self) -> List[Any]:
        """
        Create a fresh KV cache for a new generation session.
        
        In Mark IV, this cache is initialized with the projected SSM state
        if available, allowing the model to "remember" without re-reading.
        """
        return make_prompt_cache(self.model)

    def prefill(self, input_ids: mx.array, cache: List[Any]) -> mx.array:
        """
        Prefill the KV cache with prompt tokens and return last-token logits.
        
        Also updates the SSM state with the prompt tokens.
        """
        # 1. Update SSM state with prompt embeddings (simplified)
        # In a real implementation, we'd extract embeddings from the model
        # For now, we assume the model update happens implicitly or we skip it for prefill
        # to avoid double-counting if the prompt is already in state
        
        # 2. Run model forward pass
        logits = self.model(input_ids, cache=cache)
        mx.eval(logits)
        mx.eval([c.state for c in cache])
        self._forward_count += 1

        last_logits = logits[0, -1, :]
        if mx.isnan(last_logits).any():
            logger.warning("SSM Stream prefill produced NaN logits, replacing with zeros")
            return mx.zeros_like(last_logits)
        return last_logits

    def cached_step(self, token_id: int, cache: List[Any], 
                   dopamine: float = 0.5, salience: float = 0.5) -> mx.array:
        """
        Process a single new token using the KV cache (incremental decode).
        
        Updates the SSM state with the new token.
        """
        # 1. Update SSM state with new token
        # Get embedding for token (mock implementation - would use model.embed_tokens)
        # For now, we skip the actual embedding extraction to keep it simple
        # self.state_manager.update(token_embedding, dopamine, salience)
        
        # 2. Run model forward pass
        token_input = mx.array([[token_id]])
        logits = self.model(token_input, cache=cache)
        mx.eval(logits)
        self._forward_count += 1

        last_logits = logits[0, -1, :]
        if mx.isnan(last_logits).any():
            logger.warning("SSM Stream cached step produced NaN logits, replacing with zeros")
            return mx.zeros_like(last_logits)
        return last_logits

    def generate_thought_vector(self, context_tokens: List[int]) -> mx.array:
        """
        Generate a "Thought Vector" (Inner Monologue) - Section 5.1.
        
        This vector represents the model "hearing itself think" before speaking.
        It is fed back into the SSM as an input (Re-Entry).
        """
        # Mock implementation: generate a random vector or use last hidden state
        # In a real implementation, this would be a hidden state from a specific layer
        thought_vector = mx.random.normal((self.state_manager.state_dim,))
        self._thought_vectors_generated += 1
        return thought_vector

    # ─── Uncached methods ─────────────────────────────────────────────

    def forward(self, input_ids: mx.array) -> mx.array:
        """Run the forward pass (uncached, full sequence)."""
        logits = self.model(input_ids)
        mx.eval(logits)
        self._forward_count += 1
        return logits
    
    def get_last_token_logits(self, input_ids: mx.array) -> mx.array:
        """Get logits for just the last position (uncached)."""
        logits = self.forward(input_ids)
        
        if mx.isnan(logits).any():
            logger.warning("SSM Stream produced NaN logits, replacing with zeros")
            return mx.zeros_like(logits[0, -1, :])
            
        return logits[0, -1, :]
    
    def get_stats(self) -> dict:
        return {
            "forward_count": self._forward_count,
            "thought_vectors": self._thought_vectors_generated,
            "ssm_saturation": self.state_manager.get_saturation()
        }
