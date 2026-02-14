"""
System 2: The Inner Monologue (Reflective) - Section 2.2

A latent, parallel stream that generates "thoughts" (hidden states) to
critique and steer the output. Activated only when System 1 detects
high uncertainty (via the Entropy Monitor).

Hardware Mapping: Executed on the GPU and AMX (Apple Matrix Coprocessor)
to handle the computational density of real-time gradient analysis.

This stream does NOT output to the user. It outputs to a Context Buffer
that modifies the state of System 1.

Performance: Uses a KV cache for incremental decoding, similar to System 1.
The cache is invalidated and rebuilt whenever the thought context changes
(since new thoughts alter the prefix of the sequence). Between thought
changes, each activation is a single O(1) step instead of a full O(n)
forward pass over the entire sequence.
"""

import logging
from typing import List, Dict, Optional, Any

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache

logger = logging.getLogger(__name__)


class System2:
    """
    System 2: The Reflective Inner Monologue.
    
    When activated by high entropy, this system runs a forward pass with 
    an augmented context that includes gradient-derived meta-cognitive 
    thoughts from the Interpreter Adapter. The resulting logits represent
    the "reflective" distribution that gets mixed with System 1's output.
    
    Uses KV-cached generation: the augmented prompt is prefilled once,
    then each subsequent activation does a single cached step for only
    the new token. The cache is rebuilt when thoughts change.
    """
    
    def __init__(self, model, tokenizer):
        """
        Args:
            model: The MLX language model (same model, but with LoRA adapters active)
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
        
        logger.info("System 2 (Reflective / Inner Monologue) initialized with KV-cache support")
    
    def inject_thought(self, thought: str):
        """
        Inject a meta-cognitive thought into the context buffer.
        
        These thoughts come from the Gradient Interpreter (sensation module)
        and represent the model's proprioceptive awareness of its own
        uncertainty patterns.
        
        Args:
            thought: Semantic thought string (e.g., "Uncertainty detected in factual knowledge")
        """
        self._context_buffer.append(thought)
        logger.debug(f"System 2 thought injected: {thought}")
    
    def _get_thought_hash(self) -> int:
        """Hash of current thought context, used to detect when cache must be rebuilt."""
        thoughts = tuple(self._context_buffer[-3:]) if self._context_buffer else ()
        return hash(thoughts)
    
    def _ensure_cache(self, full_input_ids: mx.array) -> mx.array:
        """
        Ensure the KV cache is up to date with the current sequence.
        
        If the thought context has changed, rebuild the cache from scratch
        by prefilling the augmented sequence. Otherwise, incrementally
        feed any new tokens into the existing cache.
        
        Args:
            full_input_ids: The full base token sequence [1, seq_len]
            
        Returns:
            Logits [vocab_size] for the last token position
        """
        # Build the augmented sequence (thoughts + base tokens)
        augmented_ids = self.get_augmented_input(full_input_ids)
        current_len = augmented_ids.shape[1]
        current_thought_hash = self._get_thought_hash()
        
        # Case 1: Cache doesn't exist or thoughts changed — full rebuild
        if (self._cache is None or 
            self._cached_thought_hash != current_thought_hash):
            
            self._cache = make_prompt_cache(self.model)
            logits = self.model(augmented_ids, cache=self._cache)
            mx.eval(logits)
            mx.eval([c.state for c in self._cache])
            self._cached_seq_len = current_len
            self._cached_thought_hash = current_thought_hash
            self._activation_count += 1
            return logits[0, -1, :]
        
        # Case 2: Cache exists and thoughts haven't changed — incremental update
        # Feed only the new tokens (those beyond what the cache already covers)
        new_tokens_count = current_len - self._cached_seq_len
        
        if new_tokens_count <= 0:
            # Cache is already up to date; just re-run the last token
            # This shouldn't normally happen but is a safe fallback
            last_token = augmented_ids[:, -1:]
            logits = self.model(last_token, cache=self._cache)
            mx.eval(logits)
            self._activation_count += 1
            return logits[0, -1, :]
        
        # Feed new tokens one at a time (or as a batch if only a few)
        new_tokens = augmented_ids[:, self._cached_seq_len:]
        logits = self.model(new_tokens, cache=self._cache)
        mx.eval(logits)
        mx.eval([c.state for c in self._cache])
        self._cached_seq_len = current_len
        self._activation_count += 1
        return logits[0, -1, :]
    
    def get_augmented_input(self, base_input_ids: mx.array) -> mx.array:
        """
        Augment the input with context buffer thoughts.
        
        Prepends the meta-cognitive thoughts to the input so that
        System 2 has awareness of its own uncertainty state.
        
        Args:
            base_input_ids: Original input token IDs [1, seq_len]
            
        Returns:
            Augmented input token IDs [1, augmented_seq_len]
        """
        if not self._context_buffer:
            return base_input_ids
        
        # Format thoughts as a special prefix
        thought_text = " ".join(f"[THOUGHT: {t}]" for t in self._context_buffer[-3:])  # Last 3 thoughts
        thought_tokens = self.tokenizer.encode(thought_text)
        
        # Prepend thought tokens to the input
        thought_tensor = mx.array([thought_tokens])
        augmented = mx.concatenate([thought_tensor, base_input_ids], axis=1)
        
        return augmented
    
    def get_last_token_logits(self, input_ids: mx.array) -> mx.array:
        """
        Get reflective logits for the next-token position.
        
        Uses KV-cached incremental decoding. On the first call (or when
        thoughts change), the full augmented sequence is prefilled into
        the cache. On subsequent calls, only the new token(s) are processed.
        
        Args:
            input_ids: Base token IDs [1, seq_len]
            
        Returns:
            Logits [vocab_size] for the next token from the reflective stream
        """
        return self._ensure_cache(input_ids)
    
    def reset_cache(self):
        """Reset the KV cache (call at start of each new generation)."""
        self._cache = None
        self._cached_seq_len = 0
        self._cached_thought_hash = None
    
    def clear_context_buffer(self):
        """Clear the meta-cognitive thought buffer (also invalidates cache)."""
        self._context_buffer.clear()
        # Thoughts changed, so cache is stale
        self._cached_thought_hash = None
    
    def get_stats(self) -> dict:
        return {
            "activation_count": self._activation_count,
            "thoughts_in_buffer": len(self._context_buffer),
            "recent_thoughts": self._context_buffer[-3:] if self._context_buffer else [],
            "cache_active": self._cache is not None,
            "cached_seq_len": self._cached_seq_len,
        }
