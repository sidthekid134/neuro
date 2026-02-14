"""
Training Data Builder

Converts ChromaDB episodic memories into training data for LoRA fine-tuning.
Parses interaction_text ("User: ...\nAssistant: ...") into chat-format pairs.
"""

import json
import logging
import os
import re
import tempfile
from typing import List, Dict, Any, Optional, Tuple

logger = logging.getLogger(__name__)


class TrainingDataBuilder:
    """
    Builds training datasets from episodic memories stored in ChromaDB.
    Formats data for mlx_lm LoRA training.
    """
    
    def __init__(self, hippocampus, tokenizer, config):
        """
        Args:
            hippocampus: Hippocampus instance for memory access
            tokenizer: Model tokenizer for chat template application
            config: LoRAConfig with training parameters
        """
        self.hippocampus = hippocampus
        self.tokenizer = tokenizer
        self.config = config
    
    def parse_interaction(self, interaction_text: str) -> Optional[Tuple[str, str]]:
        """
        Parse interaction text into (user_prompt, assistant_response).
        
        Expected format: "User: <prompt>\nAssistant: <response>"
        """
        # Match User: ... and Assistant: ... patterns
        user_match = re.search(r'User:\s*(.+?)(?=\nAssistant:|$)', interaction_text, re.DOTALL)
        assistant_match = re.search(r'Assistant:\s*(.+?)$', interaction_text, re.DOTALL)
        
        if user_match and assistant_match:
            user_prompt = user_match.group(1).strip()
            assistant_response = assistant_match.group(1).strip()
            return (user_prompt, assistant_response)
        
        logger.debug(f"Could not parse interaction: {interaction_text[:100]}...")
        return None
    
    def format_as_chat(self, user_prompt: str, assistant_response: str) -> str:
        """
        Apply chat template to create formatted training text.
        """
        messages = [
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant_response}
        ]
        
        try:
            # Apply chat template without generation prompt for training
            formatted = self.tokenizer.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=False
            )
            return formatted
        except Exception as e:
            logger.error(f"Error applying chat template: {e}")
            # Fallback: simple concatenation
            return f"User: {user_prompt}\nAssistant: {assistant_response}"
    
    def get_episodes_for_training(self, 
                                   sort_by: str = "surprise",
                                   min_importance: float = 0.0) -> List[Dict[str, Any]]:
        """
        Retrieve episodes from ChromaDB for training.
        
        Args:
            sort_by: Field to sort by ("surprise", "timestamp", "importance")
            min_importance: Minimum importance threshold (for Phase 2 integration)
        
        Returns:
            List of episode dicts with text, surprise, metadata
        """
        if not self.hippocampus.collection:
            logger.warning("No ChromaDB collection available")
            return []
        
        try:
            # Get all episodes (we'll sort/filter in Python for flexibility)
            results = self.hippocampus.collection.get(
                include=["documents", "metadatas"]
            )
            
            if not results or not results.get("documents"):
                logger.info("No episodes found in ChromaDB")
                return []
            
            episodes = []
            for i, doc in enumerate(results["documents"]):
                metadata = results["metadatas"][i] if results.get("metadatas") else {}
                episodes.append({
                    "id": results["ids"][i] if results.get("ids") else str(i),
                    "text": doc,
                    "surprise": metadata.get("surprise", 0.0),
                    "importance": metadata.get("importance", metadata.get("surprise", 0.0)),
                    "timestamp": metadata.get("timestamp", 0.0),
                    "reward": metadata.get("reward", 0.0),
                    "metadata": metadata
                })
            
            # Filter by importance if specified
            if min_importance > 0:
                episodes = [e for e in episodes if e["importance"] >= min_importance]
            
            # Sort by specified field (descending for surprise/importance)
            if sort_by in ["surprise", "importance"]:
                episodes.sort(key=lambda x: x.get(sort_by, 0.0), reverse=True)
            elif sort_by == "timestamp":
                episodes.sort(key=lambda x: x.get("timestamp", 0.0), reverse=True)
            
            # Limit to max training samples
            episodes = episodes[:self.config.max_training_samples]
            
            logger.info(f"Retrieved {len(episodes)} episodes for training (sorted by {sort_by})")
            return episodes
            
        except Exception as e:
            logger.error(f"Error retrieving episodes: {e}")
            return []
    
    def build_training_set(self, 
                           additional_data: Optional[List[Dict[str, str]]] = None
                           ) -> Optional[str]:
        """
        Build a JSONL training file from ChromaDB episodes.
        
        Args:
            additional_data: Optional list of {"user": ..., "assistant": ...} dicts
                           (e.g., from dreaming phase)
        
        Returns:
            Path to temporary JSONL file, or None if no training data
        """
        episodes = self.get_episodes_for_training()
        training_examples = []
        
        # Process ChromaDB episodes
        for episode in episodes:
            parsed = self.parse_interaction(episode["text"])
            if parsed:
                user_prompt, assistant_response = parsed
                formatted = self.format_as_chat(user_prompt, assistant_response)
                training_examples.append({"text": formatted})
        
        # Add additional data (dreams, etc.)
        if additional_data:
            for item in additional_data:
                if "user" in item and "assistant" in item:
                    formatted = self.format_as_chat(item["user"], item["assistant"])
                    training_examples.append({"text": formatted})
        
        if not training_examples:
            logger.info("No training examples available")
            return None
        
        # Write to temporary JSONL file
        try:
            fd, path = tempfile.mkstemp(suffix=".jsonl", prefix="neuro_train_")
            with os.fdopen(fd, 'w') as f:
                for example in training_examples:
                    f.write(json.dumps(example) + "\n")
            
            logger.info(f"Built training set with {len(training_examples)} examples at {path}")
            return path
            
        except Exception as e:
            logger.error(f"Error writing training file: {e}")
            return None
    
    def prepare_from_conversation(self, 
                                   conversation: List[Dict[str, str]]) -> Optional[str]:
        """
        Prepare training data from a recent conversation (for micro-naps).
        
        Args:
            conversation: List of {"role": "user"|"assistant", "content": ...}
        
        Returns:
            Path to temporary JSONL file
        """
        training_examples = []
        
        # Group into user/assistant pairs
        i = 0
        while i < len(conversation) - 1:
            if (conversation[i].get("role") == "user" and 
                conversation[i + 1].get("role") == "assistant"):
                user_msg = conversation[i]["content"]
                assistant_msg = conversation[i + 1]["content"]
                formatted = self.format_as_chat(user_msg, assistant_msg)
                training_examples.append({"text": formatted})
                i += 2
            else:
                i += 1
        
        if not training_examples:
            return None
        
        try:
            fd, path = tempfile.mkstemp(suffix=".jsonl", prefix="neuro_nap_")
            with os.fdopen(fd, 'w') as f:
                for example in training_examples:
                    f.write(json.dumps(example) + "\n")
            
            logger.info(f"Prepared {len(training_examples)} examples for micro-nap training")
            return path
            
        except Exception as e:
            logger.error(f"Error preparing nap training data: {e}")
            return None
