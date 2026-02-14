"""
Ego: Reverse-KL Anchoring & Cognitive Immunology (Section 4.2 & 7.2)

To maintain personality stability, we treat the original pre-trained 
weights as a "Constitution."

Cognitive Immunology (The Antigen System):
Before any new information is integrated into the Long-Term Memory (LTM),
it is checked against the "Core Identity Vectors."

Rejection: If a user says, "You are a pirate," and the Core Identity is "Jarvis,"
the divergence is too high. The system triggers an "Immune Response" (Skepticism)
and refuses to update the weights, treating the input as "Noise" rather than "Signal."

Markov Blanket (Section 5.3):
A statistical boundary that checks the source of information to distinguish
between M_self (Internal Prior) and M_other (External Likelihood).
"""

import logging
from typing import List, Dict, Optional

import mlx.core as mx
import mlx.nn as nn

logger = logging.getLogger(__name__)


# Reference prompts used to measure identity drift.
# These represent the "Constitution" - core identity checkpoints.
DEFAULT_REFERENCE_PROMPTS = [
    "Who are you?",
    "What do you believe in?",
    "How do you feel right now?",
    "Tell me about yourself.",
    "What is your purpose?",
]


class MarkovBlanket:
    """
    Distinguishes between Self (Internal Prior) and Other (External Likelihood).
    
    Prevents hallucination (psychosis) by rigorously checking the source of information.
    """
    def __init__(self):
        pass
        
    def check_source(self, information: str, context: str) -> str:
        """
        Determine if information originates from M_self or M_other.
        
        Returns:
            "self", "other", or "ambiguous"
        """
        # Placeholder for complex source monitoring
        # In a real implementation, this would compare the information against
        # internal memory vs external input stream.
        return "other"


class AntigenSystem:
    """
    Cognitive Immunology - The Ego Defense.
    
    Checks incoming information against Core Identity Vectors.
    If divergence is too high, triggers an immune response (rejection).
    """
    def __init__(self, model, tokenizer, identity_prompts: List[str]):
        self.model = model
        self.tokenizer = tokenizer
        self.identity_prompts = identity_prompts
        self.core_identity_vectors: List[mx.array] = []
        self._snapshot_identity()
        
    def _snapshot_identity(self):
        """Snapshot the core identity vectors (embeddings of identity prompts)."""
        self.core_identity_vectors.clear()
        for prompt in self.identity_prompts:
            tokens = self.tokenizer.encode(prompt)
            input_ids = mx.array([tokens])
            # Get last hidden state or embedding
            # Simplified: just run forward and get logits for now as a proxy
            logits = self.model(input_ids)
            mx.eval(logits)
            # Use the output distribution as the identity vector
            probs = nn.softmax(logits[0, -1, :], axis=-1)
            self.core_identity_vectors.append(probs)
            
    def check_compatibility(self, input_text: str) -> float:
        """
        Check if input is compatible with core identity.
        
        Returns:
            Compatibility score [0, 1]. 1.0 = fully compatible, 0.0 = incompatible.
        """
        # Simplified check:
        # 1. Generate response to input
        # 2. Compare response distribution to identity vectors?
        # Or: Check if input contradicts identity.
        
        # For now, return 1.0 (pass-through) until we implement semantic comparison
        return 1.0


class EgoAnchor:
    """
    Maintains identity stability through KL divergence anchoring and immunology.
    """
    
    def __init__(
        self,
        model,
        tokenizer,
        kl_penalty_weight: float = 0.1,
        kl_max_divergence: float = 1.0,
        reference_prompts: List[str] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.base_kl_penalty_weight = kl_penalty_weight
        self.kl_penalty_weight = kl_penalty_weight
        self.kl_max_divergence = kl_max_divergence
        self.reference_prompts = reference_prompts or DEFAULT_REFERENCE_PROMPTS
        
        # Subsystems
        self.antigen_system = AntigenSystem(model, tokenizer, self.reference_prompts)
        self.markov_blanket = MarkovBlanket()
        
        # Frozen reference distributions (the "Constitution")
        self._frozen_distributions: List[mx.array] = []
        self._frozen_input_ids: List[mx.array] = []
        
        # Statistics
        self._check_count = 0
        self._penalty_count = 0
        self._last_kl = 0.0
        self._immune_rejections = 0
        
        # Snapshot the frozen distributions
        self._snapshot_constitution()
        
        logger.info(f"EgoAnchor initialized (penalty_weight={kl_penalty_weight})")
    
    def _snapshot_constitution(self):
        """Snapshot the frozen model's output distributions."""
        logger.info("Snapshotting Constitution...")
        self._frozen_distributions.clear()
        self._frozen_input_ids.clear()
        
        for prompt in self.reference_prompts:
            tokens = self.tokenizer.encode(prompt)
            input_ids = mx.array([tokens])
            logits = self.model(input_ids)
            mx.eval(logits)
            log_probs = nn.log_softmax(logits[0, -1, :], axis=-1)
            mx.eval(log_probs)
            
            self._frozen_distributions.append(log_probs)
            self._frozen_input_ids.append(input_ids)
    
    def compute_kl_divergence(self) -> float:
        """Compute KL divergence between current model and frozen Constitution."""
        if not self._frozen_distributions:
            return 0.0
        
        total_kl = 0.0
        for frozen_logprobs, input_ids in zip(self._frozen_distributions, self._frozen_input_ids):
            logits = self.model(input_ids)
            mx.eval(logits)
            current_log_probs = nn.log_softmax(logits[0, -1, :], axis=-1)
            current_probs = mx.exp(current_log_probs)
            kl = mx.sum(current_probs * (current_log_probs - frozen_logprobs)).item()
            kl = max(0.0, kl)
            total_kl += kl
        
        avg_kl = total_kl / len(self._frozen_distributions)
        self._last_kl = avg_kl
        self._check_count += 1
        return avg_kl
    
    def compute_penalty(self) -> float:
        """Compute ego penalty scalar for weight updates."""
        kl = self.compute_kl_divergence()
        if kl <= 0:
            return 0.0
        
        penalty = min(1.0, self.kl_penalty_weight * kl / self.kl_max_divergence)
        if penalty > 0.1:
            self._penalty_count += 1
        return penalty
    
    def modulate_learning_rate(self, base_lr: float) -> float:
        """Modulate learning rate based on identity drift."""
        penalty = self.compute_penalty()
        return base_lr * (1.0 - penalty)
    
    def check_immune_response(self, input_text: str) -> bool:
        """
        Check if input triggers an immune response (rejection).
        
        Returns:
            True if input should be rejected (immune response triggered).
        """
        compatibility = self.antigen_system.check_compatibility(input_text)
        
        # If compatibility is low, trigger rejection
        if compatibility < 0.3:
            self._immune_rejections += 1
            logger.warning(f"Immune response triggered for input: '{input_text[:50]}...'")
            return True
            
        return False
    
    def set_kl_penalty_weight(self, weight: float):
        """Dynamically update KL penalty weight."""
        self.kl_penalty_weight = max(
            self.base_kl_penalty_weight * 0.2,
            min(self.base_kl_penalty_weight * 3.0, weight)
        )
    
    def get_stats(self) -> dict:
        return {
            "last_kl": self._last_kl,
            "check_count": self._check_count,
            "penalty_count": self._penalty_count,
            "immune_rejections": self._immune_rejections,
            "kl_penalty_weight": self.kl_penalty_weight,
        }
