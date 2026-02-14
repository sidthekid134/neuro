"""
SSM State Manager for Mark IV Architecture.

Maintains the recurrent hidden state (h_t) as a compressed representation of conversation history.
Implements selective gating via dopamine and state projection to Transformer KV cache.
"""

import logging
import numpy as np
import mlx.core as mx
from typing import Optional, Tuple, Dict, Any

logger = logging.getLogger(__name__)

class SSMStateManager:
    """
    Manages the recurrent hidden state (h_t) of the System 1 (SSM) stream.
    
    The state h_t represents the "living memory" of the organism, replacing
    the static context window. It is updated continuously via selective gating.
    """
    
    def __init__(self, state_dim: int = 4096, gate_sensitivity: float = 1.0):
        self.state_dim = state_dim
        self.gate_sensitivity = gate_sensitivity
        
        # Initialize hidden state h_t (zeros initially)
        self.h_t = mx.zeros((state_dim,))
        
        # Core identity vector (baseline state)
        self.core_identity = mx.zeros((state_dim,))
        
        # Stats
        self.last_update_magnitude = 0.0
        self.current_saturation = 0.0
        self.gate_openness = 0.0
        
    def initialize_identity(self, identity_embedding: mx.array):
        """Set the core identity vector (baseline)."""
        if identity_embedding.shape[0] != self.state_dim:
            # Simple projection if dims don't match
            # In a real implementation, this would be a trained projector
            logger.warning(f"Identity dim {identity_embedding.shape[0]} != state dim {self.state_dim}, resizing")
            # For now, just pad or truncate
            if identity_embedding.shape[0] < self.state_dim:
                padding = mx.zeros((self.state_dim - identity_embedding.shape[0],))
                identity_embedding = mx.concatenate([identity_embedding, padding])
            else:
                identity_embedding = identity_embedding[:self.state_dim]
                
        self.core_identity = identity_embedding
        self.h_t = identity_embedding  # Start from identity
        logger.info("SSM State initialized with core identity")
        
    def update(self, 
               input_embedding: mx.array, 
               dopamine: float, 
               salience: float = 0.5) -> mx.array:
        """
        Update state with new input using selective gating.
        
        gate = sigmoid(dopamine * salience * sensitivity)
        h_t = (1 - gate) * h_{t-1} + gate * input
        
        Args:
            input_embedding: New input vector (e.g. token embedding or thought vector)
            dopamine: Current dopamine level [0, 1] (Curiosity)
            salience: Input salience [0, 1] (Importance)
            
        Returns:
            Updated hidden state h_t
        """
        # Ensure input matches state dim
        if input_embedding.shape[0] != self.state_dim:
            # Project/resize if needed (simplified for now)
            if input_embedding.shape[0] < self.state_dim:
                padding = mx.zeros((self.state_dim - input_embedding.shape[0],))
                input_embedding = mx.concatenate([input_embedding, padding])
            else:
                input_embedding = input_embedding[:self.state_dim]
        
        # Calculate gate openness
        # High dopamine + high salience = open gate (high plasticity)
        # Low dopamine = closed gate (rigidity)
        gate_logit = (dopamine * salience * self.gate_sensitivity * 5.0) - 2.5
        gate = 1.0 / (1.0 + mx.exp(-gate_logit))
        
        self.gate_openness = float(gate)
        
        # Update state: h_t = (1 - gate) * h_{t-1} + gate * input
        self.h_t = (1.0 - gate) * self.h_t + gate * input_embedding
        
        # Update stats
        self.last_update_magnitude = float(mx.linalg.norm(input_embedding))
        self.current_saturation = float(mx.linalg.norm(self.h_t))
        
        return self.h_t
        
    def get_state(self) -> mx.array:
        """Return current hidden state."""
        return self.h_t
        
    def project_to_kv(self, model_dim: int, num_layers: int) -> Any:
        """
        Project SSM state into Transformer KV cache format for System 2 handoff.
        
        This allows the Transformer to "read" the SSM state as context.
        In a real implementation, this would use trained projector weights.
        Here we simulate it by repeating the state vector.
        """
        # Placeholder projection: repeat state to match KV structure
        # This is a mock implementation - real one needs learned weights
        # Returns a structure compatible with the specific model's KV cache
        
        # For now, we return a compressed context embedding that can be 
        # prepended to the transformer input
        return self.h_t
        
    def get_saturation(self) -> float:
        """Return state magnitude (saturation)."""
        return self.current_saturation
        
    def reset_to_baseline(self, drift_threshold: float = 0.5) -> bool:
        """
        State Denoising: Check for drift and reset to core identity if needed.
        
        Returns:
            True if reset occurred, False otherwise
        """
        # Calculate drift (distance from core identity)
        diff = self.h_t - self.core_identity
        drift = float(mx.linalg.norm(diff)) / (float(mx.linalg.norm(self.core_identity)) + 1e-6)
        
        if drift > drift_threshold:
            logger.info(f"SSM State drift detected ({drift:.2f} > {drift_threshold}). Resetting to baseline.")
            # Soft reset: blend back towards identity
            # h_t = 0.8 * identity + 0.2 * h_t
            self.h_t = 0.8 * self.core_identity + 0.2 * self.h_t
            self.current_saturation = float(mx.linalg.norm(self.h_t))
            return True
            
        return False
        
    def get_stats(self) -> Dict[str, Any]:
        """Return SSM statistics."""
        return {
            "saturation": self.current_saturation,
            "gate_openness": self.gate_openness,
            "state_dim": self.state_dim
        }
