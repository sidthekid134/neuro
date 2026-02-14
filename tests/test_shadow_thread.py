import pytest
from unittest.mock import MagicMock, AsyncMock
from src.core.shadow_thread import ShadowThread
from src.memory.hippocampus import Hippocampus
from src.plasticity.lora_trainer import LoRATrainer
from src.plasticity.dreaming import DreamEngine
from src.homeostasis.trauma import TraumaHandler
from src.memory.forgetting import ForgettingManager
from src.homeostasis.regulator import HomeostaticRegulator

@pytest.mark.asyncio
async def test_shadow_thread_lifecycle():
    # Mocks
    hippocampus = MagicMock(spec=Hippocampus)
    lora_trainer = MagicMock(spec=LoRATrainer)
    dream_engine = MagicMock(spec=DreamEngine)
    trauma_handler = MagicMock(spec=TraumaHandler)
    forgetting_manager = MagicMock(spec=ForgettingManager)
    regulator = MagicMock(spec=HomeostaticRegulator)
    
    # Setup regulator state
    regulator.get_status.return_value = {"glucose": 1.0}
    regulator.state.glucose = 1.0
    
    # Setup trauma
    trauma_handler.has_unintegrated_traumas = False
    
    thread = ShadowThread(
        hippocampus=hippocampus,
        lora_trainer=lora_trainer,
        dream_engine=dream_engine,
        trauma_handler=trauma_handler,
        forgetting_manager=forgetting_manager,
        regulator=regulator,
        interval_seconds=0.1
    )
    
    # Start
    await thread.start()
    assert thread._running
    
    # Wait for a cycle
    await asyncio.sleep(0.2)
    
    # Stop
    await thread.stop()
    assert not thread._running

@pytest.mark.asyncio
async def test_starvation_protocol():
    regulator = MagicMock(spec=HomeostaticRegulator)
    regulator.get_status.return_value = {"glucose": 0.1} # Starving
    
    thread = ShadowThread(
        hippocampus=MagicMock(),
        lora_trainer=MagicMock(),
        dream_engine=MagicMock(),
        trauma_handler=MagicMock(),
        forgetting_manager=MagicMock(),
        regulator=regulator,
        interval_seconds=0.1
    )
    
    # Run one cycle logic manually to test logic without async loop timing issues
    thread._running = True
    # We can't easily call _run_loop directly as it loops, but we can verify logic
    # by inspecting the code or refactoring.
    # Alternatively, we trust the implementation and test if components are called.
    
    # Let's mock _process_replay and see if it's called
    thread._process_replay = AsyncMock()
    
    # Start loop in background
    task = asyncio.create_task(thread._run_loop())
    await asyncio.sleep(0.2)
    thread._running = False
    await task
    
    # Should NOT have called replay because glucose < 0.3
    thread._process_replay.assert_not_called()
