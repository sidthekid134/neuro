import logging
from typing import Dict, Any, List, Optional, Tuple
import mlx.core as mx

from src.memory.hippocampus import Hippocampus
from src.memory.surprise_calculator import SurpriseCalculator
from src.memory.consolidation import ConsolidationManager
from src.memory.retrieval import MemoryRetriever
from src.memory.context_injector import ContextInjector
from src.memory.sleep_manager import SleepManager
from src.config import ConfigManager

logger = logging.getLogger(__name__)


class HippocampalIntegration:
    """
    Orchestrates all memory components for the neural pipeline.
    """
    def __init__(self, model, tokenizer, config: Optional[ConfigManager] = None):
        self.config = config or ConfigManager.get_config()
        self.model = model
        self.tokenizer = tokenizer

        # Initialize components
        self.hippocampus = Hippocampus(self.config)
        self.surprise_calculator = SurpriseCalculator(self.model)
        self.consolidation_manager = ConsolidationManager(self.hippocampus)
        self.retriever = MemoryRetriever(self.hippocampus)
        self.context_injector = ContextInjector(self.retriever)
        self.sleep_manager = SleepManager(self.hippocampus)

    def get_embedding(self, text: str) -> List[float]:
        """
        Generates a sentence-level embedding by mean-pooling the model's
        token embeddings. Used for ChromaDB storage and retrieval.
        """
        try:
            tokens = self.tokenizer.encode(text)
            token_ids = mx.array(tokens)

            # Access the model's embedding layer (Llama: model.model.embed_tokens)
            embed_layer = self.model.model.embed_tokens
            token_embeddings = embed_layer(token_ids)  # [seq_len, hidden_dim]

            sentence_embedding = mx.mean(token_embeddings, axis=0)
            mx.eval(sentence_embedding)

            return sentence_embedding.tolist()
        except Exception as e:
            logger.error(f"Error generating embedding: {e}")
            return []

    def get_rich_embedding(self, input_ids: mx.array) -> Tuple[Optional[mx.array], List[float]]:
        """
        Generates a rich embedding by mean-pooling the model's final hidden states.
        
        Args:
            input_ids: Token IDs [1, seq_len]
            
        Returns:
            Tuple of (pooled_hidden_array, pooled_hidden_list)
        """
        try:
            # Run the transformer body to get hidden states
            # model.model is the LlamaModel (or similar)
            hidden_states = self.model.model(input_ids)
            
            # Mean pool over sequence length
            # hidden_states shape: [1, seq_len, hidden_dim]
            pooled_hidden = mx.mean(hidden_states, axis=1) # [1, hidden_dim]
            
            # Flatten to [hidden_dim]
            pooled_hidden = pooled_hidden.flatten()
            mx.eval(pooled_hidden)
            
            return pooled_hidden, pooled_hidden.tolist()
        except Exception as e:
            logger.error(f"Error generating rich embedding: {e}")
            return None, []

    def get_memory_context(self, input_text: str) -> str:
        """
        Retrieves relevant episodic memories for the given input.
        Returns a formatted memory context string (or empty string if none).
        """
        query_embedding = self.get_embedding(input_text)
        if not query_embedding:
            return ""

        return self.context_injector.build_memory_context(query_embedding)

    def process_generation(
        self,
        input_text: str,
        generated_text: str,
        token_ids: Optional[List[int]] = None,
        logprobs: Optional[List[mx.array]] = None,
        salience: float = 0.0,
        gradient_deficit_magnitude: float = 0.0,
        kalman_confidence: float = 0.5,
        pooled_hidden_list: Optional[List[float]] = None,
        endocrine_memorability_modifier: float = 1.0,
        dynamic_threshold_tau: float = 1.0,
        dopamine: float = 0.5,
    ) -> tuple:
        """
        Post-processing: calculates surprise from real logprobs,
        consolidates memory, checks sleep.
        
        Returns:
            Tuple of (generated_text, episode_id or None, memorability_score)
            episode_id is returned for the reward signal to track.
        """
        # 1. Calculate Surprise from real data
        surprise = self.surprise_calculator.calculate_surprise(token_ids, logprobs)

        # 2. Check Sleep Interruption
        tokens_gen = len(token_ids) if token_ids else len(generated_text) // 4
        if self.sleep_manager.should_interrupt_generation(tokens_gen):
            sleep_result = self.sleep_manager.trigger_sleep_cycle()
            logger.info(sleep_result['message'])
            generated_text += f"\n[SYSTEM: {sleep_result['message']}]"

        # 3. Consolidate (Store) if high memorability
        interaction_text = f"User: {input_text}\nAssistant: {generated_text}"
        
        # Use rich embedding if provided, otherwise fallback to token embedding
        if pooled_hidden_list:
            embedding = pooled_hidden_list
        else:
            embedding = self.get_embedding(interaction_text)

        episode_id, memorability = self.consolidation_manager.process_interaction(
            interaction_text=interaction_text,
            surprise_score=surprise,
            tokens_generated=tokens_gen,
            embedding=embedding if embedding else None,
            salience=salience,
            gradient_deficit_magnitude=gradient_deficit_magnitude,
            kalman_confidence=kalman_confidence,
            dynamic_threshold_tau=dynamic_threshold_tau,
            dopamine=dopamine,
        )

        return generated_text, episode_id, memorability
