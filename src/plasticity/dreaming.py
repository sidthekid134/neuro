"""
Generative Replay Engine (Dreaming)

The model "dreams" by:
1. Sampling high-importance memories
2. Extracting user prompts from stored interactions
3. Generating fresh completions (the "dream")
4. Using these synthetic examples for additional training

This mimics how the brain replays and remixes experiences,
helping with generalization and memory consolidation.
"""

import logging
import re
from typing import List, Dict, Any, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from src.neural_interface.core import NeuralInterface
    from src.memory.hippocampus import Hippocampus

logger = logging.getLogger(__name__)


def extract_user_prompt(interaction_text: str) -> Optional[str]:
    """
    Extract the user's prompt from an interaction text.
    
    Expected format: "User: <prompt>\nAssistant: <response>"
    
    Returns:
        The user prompt, or None if not parseable
    """
    # Match "User: ..." up until "Assistant:" or end
    match = re.search(r'User:\s*(.+?)(?=\nAssistant:|$)', interaction_text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return None


class DreamEngine:
    """
    Generative replay engine.
    
    Takes stored memories, extracts prompts, and generates fresh responses.
    This creates synthetic training data that helps the model generalize
    from specific experiences to broader patterns.
    """
    
    def __init__(self, 
                 neural_interface: 'NeuralInterface',
                 hippocampus: 'Hippocampus',
                 config):
        """
        Args:
            neural_interface: The model interface for generation
            hippocampus: Memory storage for retrieving episodes
            config: System configuration with dream parameters
        """
        self.interface = neural_interface
        self.hippocampus = hippocampus
        self.config = config
        
        # Dream parameters
        self.dream_count = getattr(config, 'DREAM_COUNT', 5)
        self.dream_temperature = 0.8  # Slightly higher temp for creativity
        self.dream_max_tokens = 128   # Keep dreams short to save memory
        
        # Statistics
        self.total_dreams = 0
        self.last_dream_count = 0
        
        logger.info(f"DreamEngine initialized (dream_count={self.dream_count})")
    
    def generate_dreams(self, num_dreams: Optional[int] = None) -> List[Dict[str, str]]:
        """
        Generate synthetic training data by replaying memories.
        
        Steps:
        1. Sample high-importance episodes
        2. Extract user prompts
        3. Generate fresh completions
        4. Return as training pairs
        
        Args:
            num_dreams: Number of dreams to generate (defaults to config)
        
        Returns:
            List of {"user": prompt, "assistant": dream_response} dicts
        """
        count = num_dreams or self.dream_count
        
        logger.info(f"Dreaming phase: generating {count} synthetic examples...")
        
        # 1. Get top episodes by importance
        episodes = self.hippocampus.get_top_episodes(
            n=count * 2,  # Get extra in case some fail to parse
            sort_by="importance"
        )
        
        if not episodes:
            logger.info("No episodes available for dreaming")
            return []
        
        # 2. Generate dreams
        dreams = []
        for episode in episodes:
            if len(dreams) >= count:
                break
            
            # Extract user prompt
            user_prompt = extract_user_prompt(episode.interaction_text)
            if not user_prompt:
                logger.debug(f"Could not extract prompt from episode {episode.id}")
                continue
            
            # Generate a fresh completion (the "dream")
            try:
                dream_response = self._generate_dream(user_prompt)
                if dream_response:
                    dreams.append({
                        "user": user_prompt,
                        "assistant": dream_response,
                        "source_episode_id": episode.id,
                        "source_importance": episode.importance
                    })
                    logger.debug(f"Generated dream from episode {episode.id}")
            except Exception as e:
                logger.warning(f"Dream generation failed: {e}")
                continue
        
        self.total_dreams += len(dreams)
        self.last_dream_count = len(dreams)
        
        logger.info(f"Generated {len(dreams)} dreams from {len(episodes)} episodes")
        return dreams
    
    def _generate_dream(self, user_prompt: str) -> Optional[str]:
        """
        Generate a single dream response.
        
        Uses slightly higher temperature for creative variation.
        """
        messages = [
            {"role": "system", "content": self.config.SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ]
        
        try:
            # Generate with the neural interface
            result = self.interface.generate(
                messages=messages,
                max_tokens=self.dream_max_tokens
            )
            
            if result.text:
                return result.text.strip()
            return None
            
        except Exception as e:
            logger.error(f"Error generating dream: {e}")
            return None
    
    def generate_creative_variations(self, 
                                      episode_id: str,
                                      num_variations: int = 3) -> List[Dict[str, str]]:
        """
        Generate multiple variations of a single memory.
        
        This is useful for particularly important memories that should
        be deeply consolidated through repeated variation.
        
        Args:
            episode_id: The episode to generate variations from
            num_variations: Number of variations to generate
        
        Returns:
            List of {"user": prompt, "assistant": variation} dicts
        """
        # Get the specific episode
        episodes = self.hippocampus.get_top_episodes(n=100, sort_by="timestamp")
        target_episode = None
        for ep in episodes:
            if ep.id == episode_id:
                target_episode = ep
                break
        
        if not target_episode:
            return []
        
        user_prompt = extract_user_prompt(target_episode.interaction_text)
        if not user_prompt:
            return []
        
        variations = []
        for i in range(num_variations):
            dream = self._generate_dream(user_prompt)
            if dream:
                variations.append({
                    "user": user_prompt,
                    "assistant": dream,
                    "variation_index": i,
                    "source_episode_id": episode_id
                })
        
        return variations
    
    def get_stats(self) -> Dict[str, Any]:
        """Get dreaming statistics."""
        return {
            "total_dreams": self.total_dreams,
            "last_dream_count": self.last_dream_count,
            "dream_config": {
                "count": self.dream_count,
                "temperature": self.dream_temperature,
                "max_tokens": self.dream_max_tokens
            }
        }
