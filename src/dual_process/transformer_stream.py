"""
System 2: The Transformer Stream (Reflective) - Mark IV Architecture.

A latent, parallel stream that generates "thoughts" (hidden states) to
critique and steer the output. Activated only when System 1 detects
high uncertainty or high dopamine (curiosity).

Accepts projected SSM state from System 1 as context (Handoff).
"""

import logging
from typing import List, Dict, Optional, Any

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache

logger = logging.getLogger(__name__)


class TransformerStream:
    """
    System 2: The Reflective Transformer Stream.
    
    Activated by high surprisal or high dopamine.
    Accepts the projected SSM state from System 1 into its KV cache
    to provide context without re-reading the full history.
    """
    
    def __init__(self, model, tokenizer):
        """
        Args:
            model: The MLX language model
            tokenizer: The model tokenizer
        """
        self.model = model
        self.tokenizer = tokenizer
        
        # The context buffer holds meta-cognitive thoughts injected by
        # the Gradient Interpreter. These augment the prompt for System 2.
        self._context_buffer: List[str] = []
        
        # KV cache for incremental decoding
        self._cache: Optional[List[Any]] = None
        self._cached_seq_len: int = 0  # How many tokens the cache covers
        # Track thought state to know when cache must be invalidated
        self._cached_thought_hash: Optional[int] = None
        
        self._activation_count = 0
        
        logger.info("System 2 (Transformer Stream) initialized")
    
    def inject_thought(self, thought: str):
        """Inject a meta-cognitive thought into the context buffer."""
        self._context_buffer.append(thought)
        logger.debug(f"System 2 thought injected: {thought}")
    
    def _get_thought_hash(self) -> int:
        """Hash of current thought context, used to detect when cache must be rebuilt."""
        thoughts = tuple(self._context_buffer[-3:]) if self._context_buffer else ()
        return hash(thoughts)
    
    def _ensure_cache(self, full_input_ids: mx.array, ssm_state_projection: Optional[Any] = None) -> mx.array:
        """
        Ensure the KV cache is up to date with the current sequence.
        
        If ssm_state_projection is provided, it is used to initialize the cache
        context (Handoff Mechanism).
        """
        # Build the augmented sequence (thoughts + base tokens)
        augmented_ids = self.get_augmented_input(full_input_ids)
        current_len = augmented_ids.shape[1]
        current_thought_hash = self._get_thought_hash()
        
        # Case 1: Cache doesn't exist or thoughts changed — full rebuild
        if (self._cache is None or 
            self._cached_thought_hash != current_thought_hash):
            
            self._cache = make_prompt_cache(self.model)
            
            # TODO: Integrate SSM state projection into KV cache here
            # For now, we assume the projection is handled via context augmentation
            # or implicitly if we had access to the cache internals
            
            logits = self.model(augmented_ids, cache=self._cache)
            mx.eval(logits)
            mx.eval([c.state for c in self._cache])
            self._cached_seq_len = current_len
            self._cached_thought_hash = current_thought_hash
            self._activation_count += 1
            return logits[0, -1, :]
        
        # Case 2: Cache exists and thoughts haven't changed — incremental update
        new_tokens_count = current_len - self._cached_seq_len
        
        if new_tokens_count <= 0:
            last_token = augmented_ids[:, -1:]
            logits = self.model(last_token, cache=self._cache)
            mx.eval(logits)
            self._activation_count += 1
            return logits[0, -1, :]
        
        new_tokens = augmented_ids[:, self._cached_seq_len:]
        logits = self.model(new_tokens, cache=self._cache)
        mx.eval(logits)
        mx.eval([c.state for c in self._cache])
        self._cached_seq_len = current_len
        self._activation_count += 1
        return logits[0, -1, :]
    
    def get_augmented_input(self, base_input_ids: mx.array) -> mx.array:
        """Augment the input with context buffer thoughts."""
        if not self._context_buffer:
            return base_input_ids
        
        # Format thoughts as a special prefix
        thought_text = " ".join(f"[THOUGHT: {t}]" for t in self._context_buffer[-3:])
        thought_tokens = self.tokenizer.encode(thought_text)
        
        # Prepend thought tokens to the input
        thought_tensor = mx.array([thought_tokens])
        augmented = mx.concatenate([thought_tensor, base_input_ids], axis=1)
        
        return augmented
    
    def get_last_token_logits(self, input_ids: mx.array, ssm_state_projection: Optional[Any] = None) -> mx.array:
        """
        Get reflective logits for the next-token position.
        Accepts optional SSM state projection for context handoff.
        """
        return self._ensure_cache(input_ids, ssm_state_projection)
    
    def reset_cache(self):
        """Reset the KV cache."""
        self._cache = None
        self._cached_seq_len = 0
        self._cached_thought_hash = None
    
    def clear_context_buffer(self):
        """Clear the meta-cognitive thought buffer."""
        self._context_buffer.clear()
        self._cached_thought_hash = None
    
    def get_stats(self) -> dict:
        return {
            "activation_count": self._activation_count,
            "thoughts_in_buffer": len(self._context_buffer),
            "recent_thoughts": self._context_buffer[-3:] if self._context_buffer else [],
            "cache_active": self._cache is not None,
            "cached_seq_len": self._cached_seq_len,
        }
