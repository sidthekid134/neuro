from src.config import ConfigManager

# Memory specific constants, pulling from main config where appropriate
config = ConfigManager.get_config()

MEMORABILITY_THRESHOLD = 0.8  # Lowered: Endocrine system handles importance filtering

# Signal weights for memorability computation.
#
# Previously salience was 5.0 (totally dominant).  Because the amygdala
# evaluator — especially during slow-path bootstrap — returns similar
# salience for both easy and hard prompts (e.g. 0.70 vs 0.80), this
# drowned out signals that genuinely differentiate difficulty:
#   - Kalman uncertainty (inverse of confidence) is near-zero for easy
#     prompts and high for hard ones.
#   - Gradient deficit magnitude spikes on knowledge gaps.
#
# Rebalanced so salience is still the largest single signal, but
# uncertainty and gradient deficit have proportionally more influence.
WEIGHT_SURPRISE = 0.5
WEIGHT_SALIENCE = 3.0         # Still significant, but no longer overwhelming
WEIGHT_GRADIENT_DEFICIT = 2.0  # Increased: gradient pain should matter more
WEIGHT_KALMAN_UNCERTAINTY = 3.0  # Increased: the confidence-gated signal is key

MEMORY_SIZE_THRESHOLD_MB = config.MEMORY_THRESHOLD_MB
CHROMADB_PERSIST_DIR = config.DB_PATH
COLLECTION_NAME = 'episodic_memory'
CONSOLIDATION_INTERVAL_HOURS = 1.0
