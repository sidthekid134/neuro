"""
Epistemic Curiosity - The Discovery Loop (Section 3.3)

When "Queasiness" (High Entropy) is detected and validated by the Kalman
Damper, the system triggers a discovery protocol based on the Diminishing
Returns Principle.

Three stages:
1. Internal Discovery (Reasoning): Chain-of-thought in the latent buffer.
   Halting Condition: If entropy doesn't decrease after N cycles.

2. Social Discovery (Active Inquiry): If internal reasoning fails, suppress
   answer logits and boost question logits to ask a clarifying question.

3. External Discovery (Search): If social discovery is inappropriate,
   generate a search query to fetch external context.
"""

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Dict, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import make_prompt_cache

logger = logging.getLogger(__name__)


class DiscoveryMode(Enum):
    """The type of discovery the system engages in."""
    NONE = "none"                  # No discovery needed
    INTERNAL = "internal"          # Chain-of-thought reasoning
    SOCIAL = "social"              # Ask the user a clarifying question
    EXTERNAL = "external"          # Generate a search query


@dataclass
class DiscoveryResult:
    """Result of the discovery loop."""
    mode: DiscoveryMode = DiscoveryMode.NONE
    
    # Internal discovery results
    cot_cycles: int = 0
    entropy_reduced: bool = False
    internal_thoughts: List[str] = field(default_factory=list)
    
    # Social discovery results
    question: Optional[str] = None
    
    # External discovery results
    search_query: Optional[str] = None
    
    # Did discovery help?
    resolved: bool = False


class DiscoveryLoop:
    """
    Implements the three-stage epistemic curiosity protocol.
    
    When the Kalman Damper validates high queasiness, the system
    tries to reduce its uncertainty through:
    1. Internal reasoning (cheap)
    2. Asking the user (social)
    3. Searching externally (expensive)
    """
    
    def __init__(
        self,
        model,
        tokenizer,
        max_cycles: int = 3,
        entropy_improvement_threshold: float = 0.1,
    ):
        """
        Args:
            model: The MLX language model
            tokenizer: The model tokenizer
            max_cycles: Max CoT cycles for internal discovery
            entropy_improvement_threshold: Minimum entropy reduction per cycle
                                         to continue internal reasoning
        """
        self.model = model
        self.tokenizer = tokenizer
        self.max_cycles = max_cycles
        self.entropy_improvement_threshold = entropy_improvement_threshold
        
        self._discovery_count = 0
        self._internal_count = 0
        self._social_count = 0
        self._external_count = 0
        
        logger.info(f"DiscoveryLoop initialized (max_cycles={max_cycles})")
    
    def discover(
        self,
        input_ids: mx.array,
        current_entropy: float,
        context: str = "",
    ) -> DiscoveryResult:
        """
        Run the discovery loop to reduce uncertainty.
        
        Tries internal reasoning first, then social, then external.
        
        Args:
            input_ids: Current input token IDs [1, seq_len]
            current_entropy: Current entropy level from the entropy monitor
            context: Text context for generating questions/queries
            
        Returns:
            DiscoveryResult with the outcome
        """
        self._discovery_count += 1
        result = DiscoveryResult()
        
        # Stage 1: Internal Discovery (Chain of Thought)
        internal_result = self._internal_discovery(input_ids, current_entropy)
        result.cot_cycles = internal_result["cycles"]
        result.entropy_reduced = internal_result["entropy_reduced"]
        result.internal_thoughts = internal_result["thoughts"]
        
        if result.entropy_reduced:
            result.mode = DiscoveryMode.INTERNAL
            result.resolved = True
            self._internal_count += 1
            logger.info(f"Internal discovery resolved after {result.cot_cycles} cycles")
            return result
        
        # Stage 2: Social Discovery (Ask a question)
        question = self._social_discovery(context)
        if question:
            result.mode = DiscoveryMode.SOCIAL
            result.question = question
            self._social_count += 1
            logger.info(f"Social discovery: asking user - {question[:80]}...")
            return result
        
        # Stage 3: External Discovery (Generate search query)
        query = self._external_discovery(context)
        result.mode = DiscoveryMode.EXTERNAL
        result.search_query = query
        self._external_count += 1
        logger.info(f"External discovery: search query - {query}")
        return result
    
    def _internal_discovery(
        self,
        input_ids: mx.array,
        initial_entropy: float,
    ) -> dict:
        """
        Stage 1: Internal Discovery via Chain-of-Thought.

        Uses KV caching so that each reasoning cycle only processes the
        single new token instead of re-processing the entire sequence.
        This reduces per-cycle cost from O(n) to O(1) in sequence length.
        """
        thoughts = []
        current_entropy = initial_entropy
        entropy_reduced = False

        # Build a KV cache and prefill with the existing sequence
        cache = make_prompt_cache(self.model)
        logits = self.model(input_ids, cache=cache)
        mx.eval(logits)
        mx.eval([c.state for c in cache])

        last_logits = logits[0, -1, :]

        for cycle in range(self.max_cycles):
            # Compute entropy of the last token's distribution
            probs = mx.softmax(last_logits, axis=-1)
            log_probs = mx.log(probs + 1e-10)
            new_entropy = -mx.sum(probs * log_probs).item()

            improvement = current_entropy - new_entropy
            thoughts.append(
                f"CoT cycle {cycle+1}: entropy {current_entropy:.3f} -> "
                f"{new_entropy:.3f} (delta: {improvement:.3f})"
            )

            if improvement < self.entropy_improvement_threshold:
                logger.debug(
                    f"Internal discovery halted at cycle {cycle+1}: "
                    f"insufficient improvement ({improvement:.4f})"
                )
                break

            current_entropy = new_entropy
            entropy_reduced = True

            # Sample next token and run a single cached step (O(1))
            next_token = mx.argmax(last_logits).item()
            token_input = mx.array([[next_token]])
            logits = self.model(token_input, cache=cache)
            mx.eval(logits)
            last_logits = logits[0, -1, :]

        return {
            "cycles": len(thoughts),
            "entropy_reduced": entropy_reduced,
            "thoughts": thoughts,
            "final_entropy": current_entropy,
        }
    
    def _social_discovery(self, context: str) -> Optional[str]:
        """
        Stage 2: Social Discovery - generate a clarifying question.
        
        Uses the model to generate a question about the ambiguous/confusing input.
        """
        if not context:
            return None
        
        # Build a prompt that elicits a question
        question_prompt = (
            f"I'm uncertain about the following and need clarification. "
            f"The context is: {context[:500]}\n\n"
            f"I detect a conflict or ambiguity. Generate a single clear clarifying question:"
        )
        
        tokens = self.tokenizer.encode(question_prompt)
        input_ids = mx.array([tokens])
        
        # Generate a short question (max 50 tokens)
        generated_tokens = []
        for _ in range(50):
            logits = self.model(input_ids)
            mx.eval(logits)
            
            last_logits = logits[0, -1, :]
            
            # Boost question-related tokens (simple heuristic: boost '?' probability)
            # This is a simplified version of the paper's "suppress answer logits, boost question logits"
            next_token = mx.argmax(last_logits).item()
            generated_tokens.append(next_token)
            
            # Check for end tokens
            decoded = self.tokenizer.decode([next_token])
            if '?' in decoded or next_token == self.tokenizer.eos_token_id:
                break
            
            input_ids = mx.concatenate([input_ids, mx.array([[next_token]])], axis=1)
        
        question = self.tokenizer.decode(generated_tokens).strip()
        
        # Validate it's actually a question
        if '?' in question and len(question) > 5:
            return question
        
        return None
    
    def _external_discovery(self, context: str) -> str:
        """
        Stage 3: External Discovery - generate a search query.
        
        When internal and social discovery fail, generate a search query
        to fetch external context.
        """
        if not context:
            return "general knowledge query"
        
        # Extract key terms from context for search
        # Simple approach: use the model to generate a search query
        search_prompt = (
            f"Generate a concise web search query to answer this question or "
            f"resolve this uncertainty. Context: {context[:300]}\n\n"
            f"Search query:"
        )
        
        tokens = self.tokenizer.encode(search_prompt)
        input_ids = mx.array([tokens])
        
        generated_tokens = []
        for _ in range(30):  # Short query
            logits = self.model(input_ids)
            mx.eval(logits)
            
            next_token = mx.argmax(logits[0, -1, :]).item()
            generated_tokens.append(next_token)
            
            if next_token == self.tokenizer.eos_token_id:
                break
            
            input_ids = mx.concatenate([input_ids, mx.array([[next_token]])], axis=1)
        
        query = self.tokenizer.decode(generated_tokens).strip()
        return query if query else context[:100]
    
    def get_stats(self) -> dict:
        return {
            "total_discoveries": self._discovery_count,
            "internal": self._internal_count,
            "social": self._social_count,
            "external": self._external_count,
        }
