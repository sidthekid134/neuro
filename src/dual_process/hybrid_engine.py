"""
Hybrid SSM-Transformer Engine - Mark IV Architecture.

Orchestrates the hybrid generation loop:
1. For each token: run SSM Stream (System 1) forward pass
2. Check entropy and dopamine triggers
3. If triggers active, run Transformer Stream (System 2) pass
4. Mix logits via GatingMechanism
5. Sample token from mixed distribution

Implements Dynamic Gating (tau) for narrative relevance filtering.
"""

import logging
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any

import mlx.core as mx
import mlx.nn as nn

from src.dual_process.entropy_monitor import EntropyMonitor
from src.dual_process.ssm_stream import SSMStream
from src.dual_process.transformer_stream import TransformerStream
from src.dual_process.gating import GatingMechanism
from src.ssm.state_manager import SSMStateManager
from src.config import config

logger = logging.getLogger(__name__)


@dataclass
class HybridEngineResult:
    """Result of a hybrid generation."""
    text: str = ""
    tokens: List[int] = field(default_factory=list)
    logprobs: List[mx.array] = field(default_factory=list)
    alphas: List[float] = field(default_factory=list)
    entropies: List[float] = field(default_factory=list)
    transformer_active: List[bool] = field(default_factory=list)
    tokens_generated: int = 0
    prompt_tokens: int = 0
    tau: float = 0.0
    thought_vectors_used: int = 0


class HybridEngine:
    """
    Orchestrates the Hybrid SSM-Transformer generation loop.
    
    Features:
    - SSM Stream (System 1) for O(1) continuous generation
    - Transformer Stream (System 2) for deep reasoning on demand
    - Dynamic Gating (tau) for narrative relevance
    - Inner Monologue (Thought Vector) re-entry
    """
    
    def __init__(
        self,
        model,
        tokenizer,
        state_manager: SSMStateManager,
        entropy_threshold: float = 1.0,
        alpha_smoothing: float = 0.3,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.state_manager = state_manager
        
        # Create the hybrid components
        self.ssm_stream = SSMStream(model, tokenizer, state_manager)
        self.transformer_stream = TransformerStream(model, tokenizer)
        self.entropy_monitor = EntropyMonitor(
            threshold=entropy_threshold,
            smoothing=alpha_smoothing,
        )
        self.gating = GatingMechanism()
        
        # EOS token for stopping
        self._eos_token_id = getattr(tokenizer, 'eos_token_id', None)
        if self._eos_token_id is None:
            eos_token = getattr(tokenizer, 'eos_token', '<|eot_id|>')
            self._eos_token_id = tokenizer.convert_tokens_to_ids(eos_token) if hasattr(tokenizer, 'convert_tokens_to_ids') else 2
        
        logger.info(f"HybridEngine initialized (entropy_threshold={entropy_threshold})")
    
    def set_entropy_threshold(self, threshold: float):
        """Dynamically update the entropy threshold via the Endocrine System."""
        self.entropy_monitor.set_threshold(threshold)
    
    def calculate_tau(self, metabolic_load: float, curiosity: float, trust: float) -> float:
        """
        Calculate Dynamic Gating (tau) - Narrative Relevance Filter.
        
        tau = metabolic_load / (curiosity * trust)
        
        Low tau: High curiosity/trust, low load -> Open to details
        High tau: High load, low curiosity -> Pass-through engine
        """
        # Avoid division by zero
        denominator = max(0.01, curiosity * trust)
        tau = metabolic_load / denominator
        return min(10.0, max(0.1, tau))
    
    def generate(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        dopamine: float = 0.5,
        metabolic_load: float = 0.0,
        curiosity: float = 0.5,
        trust: float = 0.5,
    ) -> HybridEngineResult:
        """
        Generate a response using the Hybrid SSM-Transformer architecture.
        """
        result = HybridEngineResult()
        
        # Calculate tau
        if config.DYNAMIC_GATING_ENABLED:
            result.tau = self.calculate_tau(metabolic_load, curiosity, trust)
        else:
            result.tau = 1.0
            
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
        
        # Reset monitors and caches
        self.entropy_monitor.reset()
        self.transformer_stream.reset_cache()
        
        # === SSM Stream Setup ===
        # Create a fresh cache and prefill it
        # Also updates SSM state with prompt
        cache = self.ssm_stream.create_cache()
        ssm_logits = self.ssm_stream.prefill(input_ids, cache)
        
        # Maintain full sequence for Transformer Stream
        full_input_ids = input_ids
        
        # Inner Monologue State
        thought_vector_active = False
        
        # Auto-regressive generation loop
        for step in range(max_tokens):
            # Step 1: SSM logits are available (from prefill or previous step)
            
            # Step 2: Entropy Monitor computes alpha
            # Now considers dopamine as a co-trigger
            alpha = self.entropy_monitor.update(ssm_logits, dopamine)
            entropy = self.entropy_monitor.current_entropy
            
            # Step 3: Conditionally run Transformer Stream
            # Triggered by high alpha (entropy/dopamine)
            transformer_logits = None
            transformer_active = False
            
            # Activation logic: alpha >= threshold
            # Note: alpha is already smoothed and integrated with dopamine in update()
            if alpha >= 0.45:  # Hardcoded threshold or use config
                # Project SSM state for handoff
                # Safe attribute access for model args
                model_args = getattr(self.model, 'model', self.model).args
                
                # Try common names for dimension
                model_dim = getattr(model_args, 'model_dim', 
                            getattr(model_args, 'dim', 
                            getattr(model_args, 'hidden_size', 
                            getattr(model_args, 'n_embd', 4096))))
                            
                # Try common names for layers
                n_layers = getattr(model_args, 'n_layers', 
                           getattr(model_args, 'num_hidden_layers', 
                           getattr(model_args, 'n_layer', 32)))

                ssm_projection = self.state_manager.project_to_kv(
                    model_dim,
                    n_layers
                )
                
                # Run Transformer Stream with handoff
                transformer_logits = self.transformer_stream.get_last_token_logits(
                    full_input_ids, 
                    ssm_state_projection=ssm_projection
                )
                transformer_active = True
                
                # Inner Monologue: Generate Thought Vector if highly active
                if alpha > 0.8 and not thought_vector_active:
                    thought_vec = self.ssm_stream.generate_thought_vector(result.tokens)
                    # Feed back into SSM state (Re-Entry)
                    self.state_manager.update(thought_vec, dopamine, salience=1.0)
                    thought_vector_active = True
                    result.thought_vectors_used += 1
            
            # Step 4: Mix logits
            mixed_logits = self.gating.mix(ssm_logits, transformer_logits, alpha)
            
            # Step 5: Sample token
            token_id = self._sample_token(mixed_logits, temperature, top_p)
            
            # Record results
            log_probs = nn.log_softmax(mixed_logits, axis=-1)
            result.tokens.append(token_id)
            result.logprobs.append(log_probs)
            result.alphas.append(alpha)
            result.entropies.append(entropy)
            result.transformer_active.append(transformer_active)
            
            # Check for EOS
            if token_id == self._eos_token_id:
                break
            
            # Step 6: Feed sampled token to SSM Stream (incremental decode)
            # Updates SSM state and cache
            # Use tau to modulate salience of new token
            token_salience = 1.0 / (result.tau + 0.1)  # High tau = low salience
            ssm_logits = self.ssm_stream.cached_step(
                token_id, cache, dopamine, salience=token_salience
            )
            
            # Update full input sequence for Transformer Stream
            new_token = mx.array([[token_id]])
            full_input_ids = mx.concatenate([full_input_ids, new_token], axis=1)
            
            # Reset thought vector flag occasionally
            if step % 10 == 0:
                thought_vector_active = False
        
        # Decode tokens to text
        result.text = self.tokenizer.decode(result.tokens).strip()
        result.tokens_generated = len(result.tokens)
        
        # Materialize all lazy logprob arrays so they are safe to access
        # from any thread (e.g. _post_process on the event loop).
        # Without this, .item() calls later trigger Metal evaluations
        # that race with other threads and cause SIGSEGV.
        if result.logprobs:
            mx.eval(*result.logprobs)
        
        # Log summary
        t_count = sum(1 for a in result.transformer_active if a)
        avg_alpha = sum(result.alphas) / len(result.alphas) if result.alphas else 0
        logger.info(
            f"Generated {result.tokens_generated} tokens "
            f"(Transformer active: {t_count}/{result.tokens_generated}, "
            f"avg alpha: {avg_alpha:.3f}, tau: {result.tau:.2f})"
        )
        
        return result
    
    def _sample_token(self, logits: mx.array, temperature: float, top_p: float) -> int:
        """Sample a token from the logit distribution."""
        if mx.isnan(logits).any():
            logger.warning("Sampling from NaN logits, falling back to EOS")
            return self._eos_token_id if self._eos_token_id is not None else 2

        if temperature <= 0:
            return mx.argmax(logits).item()
        
        scaled_logits = logits / temperature
        probs = mx.softmax(scaled_logits, axis=-1)
        
        sorted_indices = mx.argsort(-probs)
        sorted_probs = probs[sorted_indices]
        cumulative_probs = mx.cumsum(sorted_probs, axis=-1)
        
        mask = cumulative_probs - sorted_probs <= top_p
        filtered_probs = sorted_probs * mask
        filtered_probs = filtered_probs / mx.sum(filtered_probs)
        
        sampled_idx = mx.random.categorical(mx.log(filtered_probs + 1e-10))
        token_id = sorted_indices[sampled_idx].item()
        
        return token_id
    
    def get_stats(self) -> dict:
        """Get engine-wide statistics."""
        return {
            "entropy_monitor": self.entropy_monitor.get_stats(),
            "ssm_stream": self.ssm_stream.get_stats(),
            "transformer_stream": self.transformer_stream.get_stats(),
            "gating": self.gating.get_stats(),
        }
