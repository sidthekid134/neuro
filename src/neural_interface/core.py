import logging
import math
import os
import platform
import psutil
import mlx.core as mx
import mlx.nn as nn
import mlx_lm
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Tuple, Any
from src.neural_interface.config import MLXConfig

logger = logging.getLogger(__name__)

# Try to import mlx_lm.lora for adapter loading
try:
    from mlx_lm import lora as mlx_lora
    HAS_MLX_LORA = True
except ImportError:
    HAS_MLX_LORA = False
    logger.info("mlx_lm.lora not available, LoRA adapter loading disabled")


@dataclass
class PredictionResult:
    """
    Result of a prediction (forward pass) on observed input.
    
    Used for continuous perception - measuring how surprising
    incoming data is without generating new tokens.
    """
    # Core prediction metrics
    prediction_error: float = 0.0  # Cross-entropy loss (mean NLL)
    perplexity: float = 0.0  # exp(prediction_error)
    
    # Token-level data
    target_tokens: List[int] = field(default_factory=list)
    token_logprobs: List[float] = field(default_factory=list)  # Log-prob of each target token
    
    # Sequence statistics
    num_tokens: int = 0
    max_surprise: float = 0.0  # Highest single-token surprise
    min_surprise: float = 0.0  # Lowest single-token surprise
    
    # Optional: full logprob vectors for downstream processing
    full_logprobs: Optional[List[mx.array]] = None


class GenerationResult:
    """
    Holds the full output of a generation pass including real metrics.
    """
    def __init__(self):
        self.text: str = ""
        self.tokens: List[int] = []
        self.logprobs: List[mx.array] = []
        self.tokens_generated: int = 0
        self.prompt_tokens: int = 0
        self.prompt_tps: float = 0.0
        self.generation_tps: float = 0.0
        self.peak_memory: float = 0.0


class NeuralInterface:
    """
    Low-level interface to MLX model.
    Handles chat template formatting and streaming generation with real metrics.
    """
    def __init__(self, config: MLXConfig):
        self.config = config
        self.model = None
        self.tokenizer = None
        self._validate_system()
        self._load_model()

    def _validate_system(self):
        """
        Checks for Apple Silicon and sufficient RAM.
        """
        if platform.machine() != 'arm64':
            logger.warning("Not running on Apple Silicon (arm64). MLX might not work optimized.")
        
        mem = psutil.virtual_memory()
        if mem.total < 16 * 1024 * 1024 * 1024:  # 16GB
            logger.warning(f"System RAM ({mem.total / (1024**3):.1f} GB) is below recommended 16GB.")

    def _load_model(self):
        """
        Loads the model and tokenizer.
        """
        logger.info(f"Loading model: {self.config.model_name}")
        try:
            self.model, self.tokenizer = mlx_lm.load(self.config.model_name)
            logger.info("Model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def load_adapter(self, adapter_path: str) -> bool:
        """
        Load a LoRA adapter into the model using mlx_lm.lora.load_adapters.
        
        Expects the adapter directory to contain:
        - ``adapters.safetensors`` — LoRA weight tensors
        - ``adapter_config.json``  — with ``num_layers``, ``lora_parameters``,
          and optionally ``fine_tune_type``
        
        Args:
            adapter_path: Path to the adapter directory
            
        Returns:
            True if adapter loaded successfully
        """
        if not self.model:
            logger.error("Cannot load adapter: model not loaded")
            return False
        
        # Check if adapter weights exist (mlx_lm convention)
        adapters_file = os.path.join(adapter_path, "adapters.safetensors")
        config_file = os.path.join(adapter_path, "adapter_config.json")
        
        if not os.path.exists(adapters_file):
            logger.debug(f"No adapters.safetensors found at {adapter_path}")
            return False
        
        if not os.path.exists(config_file):
            logger.error(f"Missing adapter_config.json at {adapter_path}")
            return False
        
        try:
            if not HAS_MLX_LORA:
                logger.error("mlx_lm.lora is required to load adapters but is not available")
                return False
            
            if hasattr(mlx_lora, "load_adapters"):
                mlx_lora.load_adapters(self.model, adapter_path)
            elif hasattr(mlx_lora, "load_lora"):
                mlx_lora.load_lora(self.model, adapter_path)
            else:
                logger.error("mlx_lm.lora has neither load_adapters nor load_lora")
                return False
            
            logger.info(f"Loaded LoRA adapter from {adapter_path}")
            return True
                    
        except Exception as e:
            logger.error(f"Failed to load adapter: {e}")
            return False
    
    def try_load_default_adapter(self, adapter_path: str) -> bool:
        """
        Attempt to load the default adapter on startup.
        Non-fatal if no adapter exists.
        
        Args:
            adapter_path: Default adapter path from config
            
        Returns:
            True if adapter was loaded
        """
        if os.path.exists(adapter_path):
            if self.load_adapter(adapter_path):
                logger.info("Loaded existing LoRA adapter on startup")
                return True
        logger.info("No existing adapter to load, starting fresh")
        return False

    def _format_prompt(self, messages: List[Dict[str, str]]) -> str:
        """
        Applies the tokenizer's chat template to a list of messages.
        Messages follow OpenAI format: [{"role": "system"|"user"|"assistant", "content": "..."}]
        """
        try:
            formatted = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            return formatted
        except Exception as e:
            logger.error(f"Failed to apply chat template: {e}")
            raise

    def generate(self, messages: List[Dict[str, str]], max_tokens: Optional[int] = None) -> GenerationResult:
        """
        Generates a response from a list of chat messages using stream_generate.
        Returns a GenerationResult with real logprobs and token data.
        """
        if not self.model or not self.tokenizer:
            result = GenerationResult()
            result.text = "Model not loaded."
            return result

        # Apply chat template to get the properly formatted prompt
        formatted_prompt = self._format_prompt(messages)

        result = GenerationResult()

        for response in mlx_lm.stream_generate(
            self.model,
            self.tokenizer,
            prompt=formatted_prompt,
            max_tokens=max_tokens or self.config.max_tokens,
        ):
            result.text += response.text
            result.tokens.append(response.token)
            result.logprobs.append(response.logprobs)
            result.prompt_tokens = response.prompt_tokens
            result.prompt_tps = response.prompt_tps
            result.generation_tps = response.generation_tps
            result.peak_memory = response.peak_memory

        result.tokens_generated = len(result.tokens)

        # Strip any trailing special tokens / whitespace from the response
        result.text = result.text.strip()

        return result

    def predict(
        self,
        context_tokens: List[int],
        target_tokens: List[int],
        include_full_logprobs: bool = False
    ) -> PredictionResult:
        """
        Run a forward pass and measure how well the model predicts target tokens.
        
        This is the core perception mechanism - the model "observes" incoming
        data and measures surprise (prediction error) without generating anything.
        
        Args:
            context_tokens: Token IDs providing context for prediction
            target_tokens: Token IDs to evaluate predictions for
            include_full_logprobs: If True, include full logprob vectors in result
        
        Returns:
            PredictionResult with prediction error, perplexity, and token-level metrics
        """
        result = PredictionResult()
        
        if not self.model or not self.tokenizer:
            logger.error("Cannot predict: model not loaded")
            return result
        
        if not target_tokens:
            logger.debug("No target tokens to predict")
            return result
        
        try:
            # Concatenate context and target tokens
            # We predict each target token given all previous tokens
            all_tokens = context_tokens + target_tokens
            input_ids = mx.array([all_tokens])  # [1, seq_len]
            
            # Forward pass to get logits
            logits = self.model(input_ids)  # [1, seq_len, vocab_size]
            mx.eval(logits)
            
            # Convert logits to log-probabilities
            log_probs = nn.log_softmax(logits, axis=-1)  # [1, seq_len, vocab_size]
            
            # Extract predictions for target positions
            # Position i predicts token at position i+1
            # So for target tokens, we look at positions [len(context)-1, len(context), ...]
            # to predict tokens at positions [len(context), len(context)+1, ...]
            
            context_len = len(context_tokens)
            token_nlls = []
            token_logprobs_list = []
            full_logprobs_list = []
            
            for i, target_token in enumerate(target_tokens):
                # Position that predicts this target token
                pred_pos = context_len + i - 1
                
                if pred_pos < 0:
                    # First token with no context - skip or use uniform prior
                    continue
                
                # Get log-prob of the actual target token
                target_log_prob = log_probs[0, pred_pos, target_token].item()
                token_logprobs_list.append(target_log_prob)
                
                # Negative log-prob = surprise for this token
                nll = -target_log_prob
                token_nlls.append(nll)
                
                if include_full_logprobs:
                    full_logprobs_list.append(log_probs[0, pred_pos])
            
            if token_nlls:
                # Compute aggregate metrics
                result.prediction_error = sum(token_nlls) / len(token_nlls)
                result.perplexity = math.exp(result.prediction_error) if result.prediction_error < 100 else float('inf')
                result.max_surprise = max(token_nlls)
                result.min_surprise = min(token_nlls)
                result.num_tokens = len(token_nlls)
                result.target_tokens = target_tokens
                result.token_logprobs = token_logprobs_list
                
                if include_full_logprobs:
                    result.full_logprobs = full_logprobs_list
            
            logger.debug(f"Prediction: {result.num_tokens} tokens, "
                        f"error={result.prediction_error:.4f}, "
                        f"perplexity={result.perplexity:.2f}")
            
        except Exception as e:
            logger.error(f"Error during prediction: {e}")
        
        return result
    
    def predict_text(
        self,
        context_text: str,
        target_text: str,
        include_full_logprobs: bool = False
    ) -> PredictionResult:
        """
        Convenience method: predict on text instead of token IDs.
        
        Args:
            context_text: Text providing context
            target_text: Text to evaluate predictions for
            include_full_logprobs: If True, include full logprob vectors
        
        Returns:
            PredictionResult with prediction metrics
        """
        if not self.tokenizer:
            logger.error("Cannot predict text: tokenizer not loaded")
            return PredictionResult()
        
        context_tokens = self.tokenizer.encode(context_text) if context_text else []
        target_tokens = self.tokenizer.encode(target_text) if target_text else []
        
        return self.predict(context_tokens, target_tokens, include_full_logprobs)

    def get_embedding(self, text: str) -> List[float]:
        """
        Generates a sentence-level embedding by mean-pooling the model's
        token embeddings for the given text.
        """
        if not self.model or not self.tokenizer:
            return []

        try:
            tokens = self.tokenizer.encode(text)
            token_ids = mx.array(tokens)

            # Access the model's embedding layer
            # Llama models: model.model.embed_tokens
            embed_layer = self.model.model.embed_tokens
            token_embeddings = embed_layer(token_ids)  # [seq_len, hidden_dim]

            # Mean-pool across the sequence for a single vector
            sentence_embedding = mx.mean(token_embeddings, axis=0)
            mx.eval(sentence_embedding)

            return sentence_embedding.tolist()
        except Exception as e:
            logger.error(f"Error generating embedding: {e}")
            return []
