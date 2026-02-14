"""
Amygdala Salience Module - The Biological Salience Tagger

Implements a two-tier salience evaluation system:
1. Fast Amygdala (Subcortical): A lightweight MLP head on hidden states (microseconds)
2. Slow Amygdala (Cortical): Model-as-judge evaluation via logprobs (bootstrap)

This module allows the system to learn what information is "memorable" based on
utility and identity relevance, rather than just novelty (surprise).
"""

import json
import logging
import os
import time
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

logger = logging.getLogger(__name__)


class AmygdalaHead(nn.Module):
    """
    Fast Amygdala: A lightweight MLP head that predicts salience from hidden states.
    
    Biological analog: The fast subcortical pathway from thalamus -> amygdala.
    Evaluates salience before full conscious processing completes.
    """
    def __init__(self, hidden_dim: int):
        super().__init__()
        # Simple 2-layer MLP: Hidden -> 128 -> 1
        self.proj = nn.Linear(hidden_dim, 128)
        self.out = nn.Linear(128, 1)
        
    def __call__(self, pooled_hidden: mx.array) -> mx.array:
        # pooled_hidden: [batch, hidden_dim] or [hidden_dim]
        h = nn.gelu(self.proj(pooled_hidden))
        # Output is a scalar probability [0, 1]
        return mx.sigmoid(self.out(h))


class SalienceEvaluator:
    """
    Orchestrates the two-tier salience evaluation system.
    
    Handles:
    - Bootstrapping (using the model itself to label data)
    - Fast evaluation (using the trained MLP head)
    - Training the head during sleep
    """
    
    def __init__(
        self, 
        model, 
        tokenizer, 
        config,
        amygdala_path: str = "./data/amygdala"
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.amygdala_path = Path(amygdala_path)
        self.amygdala_path.mkdir(parents=True, exist_ok=True)
        
        self.head_path = self.amygdala_path / "head.safetensors"
        self.buffer_path = self.amygdala_path / "training_buffer.jsonl"
        
        # Initialize head (will be properly sized on first use or load)
        self.head: Optional[AmygdalaHead] = None
        self.hidden_dim: Optional[int] = None
        
        # Bootstrap state
        self.bootstrap_samples = 0
        self.bootstrap_threshold = getattr(config, 'AMYGDALA_BOOTSTRAP_SAMPLES', 100)
        self._load_bootstrap_count()
        
        # Try to load existing head
        self._try_load_head()
        
        logger.info(f"SalienceEvaluator initialized (bootstrap={self.bootstrap_samples}/{self.bootstrap_threshold})")

    @property
    def is_bootstrapping(self) -> bool:
        """True if we haven't collected enough samples to rely on the fast head."""
        return self.bootstrap_samples < self.bootstrap_threshold

    def _init_head_if_needed(self, hidden_dim: int):
        """Initialize the MLP head if it doesn't exist."""
        if self.head is None:
            logger.info(f"Initializing Amygdala head with hidden_dim={hidden_dim}")
            self.head = AmygdalaHead(hidden_dim)
            self.hidden_dim = hidden_dim

    def _try_load_head(self):
        """Load trained weights if they exist."""
        if self.head_path.exists():
            try:
                weights = mx.load(str(self.head_path))
                # Infer hidden dim from weights
                # weights['proj.weight'] shape is [128, hidden_dim] (transposed in MLX Linear)
                # Actually MLX Linear weight is [output_dims, input_dims] usually? 
                # Let's check: nn.Linear(in, out) -> weight shape is [out, in] usually, 
                # but MLX might differ. 
                # In MLX nn.Linear: weight is [output_features, input_features]
                # Wait, let's verify standard MLX behavior.
                # Actually, let's just use the saved config or infer from shape.
                # If we assume proj.weight is [128, hidden_dim] or [hidden_dim, 128]
                
                # Let's just load it into a dict first
                if "proj.weight" in weights:
                    w = weights["proj.weight"]
                    # nn.Linear weight is [out, in]
                    # So shape[1] is input dim (hidden_dim)
                    self.hidden_dim = w.shape[1]
                    self.head = AmygdalaHead(self.hidden_dim)
                    self.head.load_weights(list(weights.items()))
                    logger.info(f"Loaded Amygdala head from {self.head_path}")
            except Exception as e:
                logger.error(f"Failed to load Amygdala head: {e}")

    def _load_bootstrap_count(self):
        """Count lines in buffer file to restore bootstrap state."""
        if self.buffer_path.exists():
            try:
                with open(self.buffer_path, 'r') as f:
                    self.bootstrap_samples = sum(1 for _ in f)
            except Exception as e:
                logger.warning(f"Could not read bootstrap buffer: {e}")

    def evaluate_fast(self, pooled_hidden: mx.array) -> float:
        """Run the fast MLP head."""
        if self.head is None:
            # Should not happen if initialized properly, but fallback to neutral
            return 0.5
            
        # Ensure input is [1, hidden_dim] or [hidden_dim]
        score = self.head(pooled_hidden)
        return score.item()

    def evaluate_slow(self, interaction_text: str) -> float:
        """
        Run the slow model-as-judge evaluation.
        
        Constructs a prompt and checks the probability of rating tokens (0-9).
        """
        prompt = (
            "Given this interaction, rate how important it is for the AI to remember for future conversations.\n"
            "Consider: personal facts, names, preferences, corrections, instructions, emotional context, relationships, goals.\n\n"
            f"Interaction:\n{interaction_text}\n\n"
            "Importance (0=routine chatter, 9=critical personal fact): "
        )
        
        # Tokenize prompt
        tokens = self.tokenizer.encode(prompt)
        input_ids = mx.array([tokens])
        
        # Forward pass to get logits for the next token
        # We assume self.model is the wrapped mlx_lm model
        logits = self.model(input_ids)
        mx.eval(logits)
        
        if mx.isnan(logits).any():
            logger.warning("Amygdala detected NaN logits, returning neutral score")
            return 0.5
        
        # Get logits for the last position (next token prediction)
        next_token_logits = logits[0, -1, :]
        
        # Calculate probabilities for digit tokens "0" through "9"
        # We need to find the token IDs for these digits
        digit_probs = []
        total_prob = 0.0
        weighted_sum = 0.0
        
        # Softmax over the whole vocab to get proper probabilities
        probs = mx.softmax(next_token_logits)
        
        for i in range(10):
            digit_str = str(i)
            # Note: Tokenizer might add spaces, so we check " 0" and "0"
            # Ideally we find the single token ID for the digit
            # This depends on the tokenizer. For Llama 3, usually simple digits work.
            digit_id = self.tokenizer.encode(digit_str)[-1] # Get the last token just in case
            
            p = probs[digit_id].item()
            digit_probs.append(p)
            total_prob += p
            weighted_sum += p * i
            
        # Normalize result
        if total_prob > 0:
            avg_score = weighted_sum / total_prob
            # Normalize 0-9 to 0.0-1.0
            return avg_score / 9.0
        else:
            return 0.5 # Fallback

    def evaluate(self, pooled_hidden: mx.array, interaction_text: str) -> float:
        """
        Main entry point. Orchestrates fast vs slow evaluation.
        """
        # Initialize head if this is the first time seeing hidden states
        if self.head is None:
            self._init_head_if_needed(pooled_hidden.shape[-1])
            
        # If we have a trained head and enough samples, prefer fast path
        # But occasionally spot-check (e.g., 5% of time) to prevent drift?
        # For now, strict switch: if bootstrapping, do slow. If done, do fast.
        
        if not self.is_bootstrapping:
            return self.evaluate_fast(pooled_hidden)
            
        # Bootstrapping mode:
        # 1. Run slow evaluation to get ground truth
        label = self.evaluate_slow(interaction_text)
        
        # 2. Store (hidden, label) for training
        self._buffer_sample(pooled_hidden, label)
        
        # 3. Return the slow label (it's the ground truth)
        return label

    def _buffer_sample(self, pooled_hidden: mx.array, label: float):
        """Store a training sample."""
        try:
            # Convert hidden state to list for JSON serialization
            # This might be large, but we only store ~100 samples
            hidden_list = pooled_hidden.tolist()
            if isinstance(hidden_list[0], list):
                hidden_list = hidden_list[0] # Flatten if [1, dim]
                
            entry = {
                "timestamp": time.time(),
                "hidden": hidden_list,
                "label": label
            }
            
            with open(self.buffer_path, 'a') as f:
                f.write(json.dumps(entry) + "\n")
                
            self.bootstrap_samples += 1
            
        except Exception as e:
            logger.error(f"Failed to buffer amygdala sample: {e}")

    def train_head(self) -> float:
        """
        Train the MLP head on buffered data.
        Called during sleep cycles.
        """
        if not self.buffer_path.exists():
            return 0.0
            
        logger.info("Training Amygdala head...")
        
        # Load data
        hidden_states = []
        labels = []
        
        try:
            with open(self.buffer_path, 'r') as f:
                for line in f:
                    data = json.loads(line)
                    hidden_states.append(data['hidden'])
                    labels.append(data['label'])
        except Exception as e:
            logger.error(f"Error reading amygdala buffer: {e}")
            return 0.0
            
        if not hidden_states:
            return 0.0
            
        # Convert to arrays
        X = mx.array(hidden_states) # [N, hidden_dim]
        y = mx.array(labels).reshape(-1, 1) # [N, 1]
        
        # Initialize head if needed
        if self.head is None:
            self._init_head_if_needed(X.shape[1])
            
        # Training setup
        learning_rate = getattr(self.config, 'AMYGDALA_LR', 1e-3)
        optimizer = optim.Adam(learning_rate=learning_rate)
        
        def loss_fn(model, x, target):
            pred = model(x)
            # MSE loss for regression
            return mx.mean((pred - target) ** 2)
            
        loss_and_grad_fn = nn.value_and_grad(self.head, loss_fn)
        
        # Simple training loop (e.g., 50 epochs)
        epochs = 50
        final_loss = 0.0
        
        for _ in range(epochs):
            loss, grads = loss_and_grad_fn(self.head, X, y)
            optimizer.update(self.head, grads)
            mx.eval(self.head.parameters(), optimizer.state)
            final_loss = loss.item()
            
        # Save trained weights
        self.head.save_weights(str(self.head_path))
        logger.info(f"Amygdala training complete. Final MSE: {final_loss:.4f}")
        
        return final_loss
