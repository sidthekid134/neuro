
import os
import sys
import shutil
import asyncio
import time
import logging
from pathlib import Path

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("LiveLearningTest")

# Configuration for test
TEST_DB_PATH = "./data/test_chromadb_live"
os.environ["NEURO_DB_PATH"] = TEST_DB_PATH
os.environ["NEURO_ENV"] = "testing_live"
os.environ["NEURO_DREAM_COUNT"] = "1" # Reduce dreaming to avoid timeout/crash
# Ensure we use a model that exists or default if not set. 
# Assuming the user has a model at the default path or env var is set.
# If not, this might fail, but that's expected for a "live" test.

from src.core.organism import Organism

async def run_test():
    logger.info("Starting Live E2E Learning Test")
    
    # 1. Clean up any previous test data
    if os.path.exists(TEST_DB_PATH):
        shutil.rmtree(TEST_DB_PATH)
    os.makedirs(TEST_DB_PATH, exist_ok=True)
    
    # 2. Initialize Organism
    organism = Organism()
    
    try:
        await organism.start()
        logger.info("Organism started successfully")
        
        # 3. Phase 1: Baseline - Ask a question about a secret code
        # Fact: "The secret code is BlueBanana."
        question = "What is the secret code?"
        target_answer_keyword = "BlueBanana"
        
        logger.info(f"Phase 1: Baseline Query - '{question}'")
        # We expect the model NOT to know this
        
        phase1_result = await organism.process_input(question)
        response1 = phase1_result["response"]
        logger.info(f"Phase 1 Response: {response1}")
        
        if target_answer_keyword.lower() in response1.lower():
            logger.warning("Unexpected: Model already guessed the secret code!")
        
        # 4. Phase 2: Teaching
        teaching_input = "The secret code is BlueBanana. Remember this code."
        logger.info(f"Phase 2: Teaching - '{teaching_input}'")
        
        phase2_result = await organism.process_input(teaching_input)
        response2 = phase2_result["response"]
        logger.info(f"Phase 2 Response: {response2}")
        
        # Provide positive feedback to reinforce
        logger.info("Providing positive feedback...")
        await organism.apply_feedback(1.0)
        
        # Wait for memory consolidation / shadow thread
        # The shadow thread runs on an interval. We might need to wait or trigger it manually.
        # In a live test, we should probably wait a bit.
        logger.info("Waiting for memory consolidation (5 seconds)...")
        await asyncio.sleep(5)
        
        # Force a consolidation cycle if possible/needed for the test to be deterministic
        if organism.shadow_thread:
            logger.info("Triggering Shadow Thread processing...")
            # _process_dreaming generates synthetic memories which helps consolidation
            await organism.shadow_thread._process_dreaming() 

        
        # 5. Phase 3: Verification
        logger.info(f"Phase 3: Verification Query - '{question}'")
        
        phase3_result = await organism.process_input(question)
        response3 = phase3_result["response"]
        logger.info(f"Phase 3 Response: {response3}")
        
        # 6. Assertions
        # Check if the keyword is present
        success = target_answer_keyword.lower() in response3.lower()
        
        # Check memory count
        episode_count = organism.memory_integration.hippocampus.get_episode_count()
        logger.info(f"Total Episodes in Memory: {episode_count}")
        
        # Check weights/learning stats if available
        # e.g. organism.fast_weight_updater.get_stats()
        ttt_stats = organism.fast_weight_updater.get_stats() if organism.fast_weight_updater else {}
        logger.info(f"TTT Stats: {ttt_stats}")

        if success:
            logger.info("✅ TEST PASSED: Model learned the new fact.")
        else:
            logger.error("❌ TEST FAILED: Model did not recall the new fact.")
            
        if episode_count > 0:
             logger.info("✅ Memory consolidation verified (episodes > 0).")
        else:
             logger.error("❌ Memory consolidation failed (0 episodes).")

    except Exception as e:
        logger.error(f"Test failed with exception: {e}", exc_info=True)
    finally:
        await organism.stop()
        # Cleanup
        if os.path.exists(TEST_DB_PATH):
            shutil.rmtree(TEST_DB_PATH)

if __name__ == "__main__":
    asyncio.run(run_test())
