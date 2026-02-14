from dataclasses import dataclass
import os

@dataclass
class MLXConfig:
    model_name: str = "mlx-community/Llama-3.2-3B-Instruct-4bit"
    max_tokens: int = 512
    temperature: float = 0.7
    device: str = "gpu"  # 'gpu' implies Metal on Apple Silicon
    system_prompt: str = ""  # Populated from ConfigManager at init time
