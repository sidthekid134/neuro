"""
Dual-Process Engine - Orchestrator (Section 2)

Orchestrates the dual-process generation loop:
1. For each token: run System 1 forward pass
2. Check entropy via EntropyMonitor to get alpha
3. If alpha is significant, run System 2 (reflective) pass
4. Mix logits via GatingMechanism
5. Sample token from mixed distribution
6. Repeat until done

This replaces the standard single-pass generation with the
biologically-inspired dual-process architecture.
"""

import logging
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

from src.dual_process.entropy_monitor import EntropyMonitor
from src.dual_process.system1 import System1
from src.dual_process.system2 import System2
from src.dual_process.gating import GatingMechanism

logger = logging.getLogger(__name__)


# Minimum alpha to bother running System 2 (saves compute).
# 0.45 means System 2 only fires when the model is genuinely uncertain,
# not just encountering a moderately ambiguous token.
#
# History of this threshold:
# - 0.05: Activated S2 on nearly every token → O(n²) generation
# - 0.30: Still triggered S2 on easy prompts (21/164 tokens on
#   "What color is the sky?") because the EMA kept alpha above 0.3
#   after brief entropy spikes on function words
# - 0.45: With the steeper sigmoid (scale=2.5) and asymmetric decay,
#   easy prompts stay well below this while hard prompts reliably cross it
SYSTEM2_ACTIVATION_THRESHOLD = 0.45


@dataclass
class DualProcessResult:
    """Result of a dual-process generation."""
    text: str = ""
    tokens: List[int] = field(default_factory=list)
    logprobs: List[mx.array] = field(default_factory=list)
    alphas: List[float] = field(default_factory=list)
    entropies: List[float] = field(default_factory=list)
    system2_active: List[bool] = field(default_factory=list)
    tokens_generated: int = 0
    prompt_tokens: int = 0


class DualProcessEngine:
    """
    Orchestrates the dual-process generation loop.
    
    For each generated token:
    1. System 1 produces habitual logits (always)
    2. Entropy Monitor computes alpha from those logits
    3. If alpha > threshold, System 2 produces reflective logits
    4. Gating mechanism mixes the logits
    5. Token is sampled from the mixed distribution
    """
    
    def __init__(
        self,
        model,
        tokenizer,
        entropy_threshold: float = 2.0,
        alpha_smoothing: float = 0.3,
    ):
        """
        Args:
            model: The MLX language model
            tokenizer: The model tokenizer
            entropy_threshold: Entropy level that triggers System 2
            alpha_smoothing: EMA smoothing for alpha gating value
        """
        self.model = model
        self.tokenizer = tokenizer
        
        # Create the dual-process components
        self.system1 = System1(model, tokenizer)
        self.system2 = System2(model, tokenizer)
        self.entropy_monitor = EntropyMonitor(
            threshold=entropy_threshold,
            smoothing=alpha_smoothing,
        )
        self.gating = GatingMechanism()
        
        # EOS token for stopping
        self._eos_token_id = getattr(tokenizer, 'eos_token_id', None)
        if self._eos_token_id is None:
            # Try to find it in special tokens
            eos_token = getattr(tokenizer, 'eos_token', '<|eot_id|>')
            self._eos_token_id = tokenizer.convert_tokens_to_ids(eos_token) if hasattr(tokenizer, 'convert_tokens_to_ids') else 2
        
        logger.info(f"DualProcessEngine initialized (entropy_threshold={entropy_threshold})")
    
    def set_entropy_threshold(self, threshold: float):
        """
        Dynamically update the entropy threshold via the Endocrine System.
        Delegates to the EntropyMonitor.
        """
        self.entropy_monitor.set_threshold(threshold)
    
    def generate(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> DualProcessResult:
        """
        Generate a response using the dual-process architecture with KV caching.
        
        System 1 (habitual) uses a KV cache for efficient incremental decoding:
        the prompt is processed once (prefill), then each new token is a single
        O(1) forward pass instead of reprocessing the entire sequence.
        
        System 2 (reflective) still does a full forward pass when activated,
        since it uses augmented input (thought-injected context) and fires
        infrequently.
        
        Args:
            messages: Chat messages in OpenAI format
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling threshold
            
        Returns:
            DualProcessResult with text, tokens, and dual-process metadata
        """
        result = DualProcessResult()
        
        # Format prompt using chat template
        formatted_prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        
        # Tokenize the prompt
        prompt_tokens = self.tokenizer.encode(formatted_prompt)
        result.prompt_tokens = len(prompt_tokens)
        
        # Build initial input tensor
        input_ids = mx.array([prompt_tokens])
        
        # Reset entropy monitor and System 2 cache for new generation
        self.entropy_monitor.reset()
        self.system2.reset_cache()
        
        # === KV Cache Setup ===
        # Create a fresh cache and prefill it with all prompt tokens.
        # After prefill, s1_logits contains the next-token prediction logits
        # and the cache holds KV pairs for the entire prompt.
        cache = self.system1.create_cache()
        s1_logits = self.system1.prefill(input_ids, cache)
        
        # Maintain the full sequence for System 2 (which uses its own KV
        # cache internally, but needs the base token sequence to build
        # the augmented input when thoughts change).
        full_input_ids = input_ids
        
        # Auto-regressive generation loop
        for step in range(max_tokens):
            # Step 1: S1 logits are already available
            #   - First iteration: from prefill
            #   - Subsequent iterations: from cached_step at the end of the loop
            
            # Step 2: Entropy Monitor computes alpha
            alpha = self.entropy_monitor.update(s1_logits)
            entropy = self.entropy_monitor.current_entropy
            
            # Step 3: Conditionally run System 2 (full recompute, no cache)
            s2_logits = None
            system2_active = False
            
            if alpha >= SYSTEM2_ACTIVATION_THRESHOLD:
                s2_logits = self.system2.get_last_token_logits(full_input_ids)
                system2_active = True
            
            # Step 4: Mix logits
            mixed_logits = self.gating.mix(s1_logits, s2_logits, alpha)
            
            # Step 5: Sample token
            token_id = self._sample_token(mixed_logits, temperature, top_p)
            
            # Record log-probabilities from the mixed distribution
            log_probs = nn.log_softmax(mixed_logits, axis=-1)
            
            # Record results
            result.tokens.append(token_id)
            result.logprobs.append(log_probs)
            result.alphas.append(alpha)
            result.entropies.append(entropy)
            result.system2_active.append(system2_active)
            
            # Check for EOS
            if token_id == self._eos_token_id:
                break
            
            # Step 6: Feed the sampled token to S1 with cache (incremental decode)
            # This is a single O(1) forward pass that updates the cache and
            # produces the s1_logits for the next iteration.
            s1_logits = self.system1.cached_step(token_id, cache)
            
            # Update full input sequence for System 2
            new_token = mx.array([[token_id]])
            full_input_ids = mx.concatenate([full_input_ids, new_token], axis=1)
        
        # Decode tokens to text
        result.text = self.tokenizer.decode(result.tokens).strip()
        result.tokens_generated = len(result.tokens)
        
        # Log summary
        s2_count = sum(1 for a in result.system2_active if a)
        avg_alpha = sum(result.alphas) / len(result.alphas) if result.alphas else 0
        logger.info(
            f"Generated {result.tokens_generated} tokens "
            f"(System 2 active: {s2_count}/{result.tokens_generated}, "
            f"avg alpha: {avg_alpha:.3f})"
        )
        
        return result
    
    def _sample_token(self, logits: mx.array, temperature: float, top_p: float) -> int:
        """
        Sample a token from the logit distribution using temperature and top-p.
        
        Args:
            logits: Raw logits [vocab_size]
            temperature: Sampling temperature (0 = greedy)
            top_p: Nucleus sampling threshold
            
        Returns:
            Selected token ID
        """
        # Safety check for NaNs
        if mx.isnan(logits).any():
            logger.warning("Sampling from NaN logits, falling back to EOS")
            return self._eos_token_id if self._eos_token_id is not None else 2

        if temperature <= 0:
            # Greedy decoding
            return mx.argmax(logits).item()
        
        # Apply temperature
        scaled_logits = logits / temperature
        
        # Top-p (nucleus) sampling
        probs = mx.softmax(scaled_logits, axis=-1)
        
        # Sort probabilities in descending order
        sorted_indices = mx.argsort(-probs)
        sorted_probs = probs[sorted_indices]
        
        # Compute cumulative probabilities
        cumulative_probs = mx.cumsum(sorted_probs, axis=-1)
        
        # Create mask for tokens within top-p
        mask = cumulative_probs - sorted_probs <= top_p
        
        # Zero out probabilities outside top-p
        filtered_probs = sorted_probs * mask
        
        # Renormalize
        filtered_probs = filtered_probs / mx.sum(filtered_probs)
        
        # Sample from the filtered distribution
        sampled_idx = mx.random.categorical(mx.log(filtered_probs + 1e-10))
        token_id = sorted_indices[sampled_idx].item()
        
        return token_id
    
    def get_stats(self) -> dict:
        """Get engine-wide statistics."""
        return {
            "entropy_monitor": self.entropy_monitor.get_stats(),
            "system1": self.system1.get_stats(),
            "system2": self.system2.get_stats(),
            "gating": self.gating.get_stats(),
        }
