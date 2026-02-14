"""
Prediction Loop - The Continuous Perception Engine

Processes stream chunks through the model, measuring prediction error
and routing signals to TTT, homeostasis, and memory systems.

This is the core of the "always-on" organism - continuously perceiving
and learning from incoming data.
"""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Callable, Awaitable, TYPE_CHECKING

from src.stream.models import StreamChunk
from src.core.context_window import ContextWindow

if TYPE_CHECKING:
    from src.neural_interface.core import NeuralInterface, PredictionResult
    from src.stream.manager import StreamManager
    from src.plasticity.fast_weights import FastWeightUpdater
    from src.homeostasis.regulator import HomeostaticRegulator
    from src.memory.hippocampus import Hippocampus

logger = logging.getLogger(__name__)


@dataclass
class PerceptionResult:
    """Result of perceiving a single stream chunk."""
    chunk: StreamChunk
    prediction_error: float
    perplexity: float
    tokens_processed: int
    is_surprising: bool  # Above anomaly threshold
    processing_time: float
    
    # Optional: full prediction result
    prediction_result: Optional["PredictionResult"] = None


@dataclass
class PerceptionStats:
    """Statistics for the perception loop."""
    total_chunks: int = 0
    total_tokens: int = 0
    total_processing_time: float = 0.0
    avg_prediction_error: float = 0.0
    surprising_chunks: int = 0
    chunks_by_source: Dict[str, int] = field(default_factory=dict)
    last_chunk_time: Optional[float] = None
    
    def record(self, result: PerceptionResult):
        """Record a perception result."""
        self.total_chunks += 1
        self.total_tokens += result.tokens_processed
        self.total_processing_time += result.processing_time
        self.last_chunk_time = time.time()
        
        # Running average for prediction error
        n = self.total_chunks
        self.avg_prediction_error = (
            (self.avg_prediction_error * (n - 1) + result.prediction_error) / n
        )
        
        if result.is_surprising:
            self.surprising_chunks += 1
        
        source = result.chunk.source
        self.chunks_by_source[source] = self.chunks_by_source.get(source, 0) + 1
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_chunks": self.total_chunks,
            "total_tokens": self.total_tokens,
            "total_processing_time": self.total_processing_time,
            "avg_prediction_error": self.avg_prediction_error,
            "surprising_chunks": self.surprising_chunks,
            "chunks_by_source": self.chunks_by_source,
            "last_chunk_time": self.last_chunk_time,
            "avg_tokens_per_chunk": self.total_tokens / self.total_chunks if self.total_chunks else 0,
            "avg_processing_time": self.total_processing_time / self.total_chunks if self.total_chunks else 0,
        }


class PredictionLoop:
    """
    The continuous perception engine.
    
    Processes every stream chunk through the model:
    1. Tokenize incoming chunk
    2. Run forward pass to get predictions
    3. Compare prediction to actual tokens (prediction error)
    4. Route error signals to subsystems
    5. Update context window
    6. Evaluate salience for potential response
    """
    
    def __init__(
        self,
        neural_interface: "NeuralInterface",
        stream_manager: "StreamManager",
        context_window: ContextWindow,
        fast_weight_updater: Optional["FastWeightUpdater"] = None,
        regulator: Optional["HomeostaticRegulator"] = None,
        hippocampus: Optional["Hippocampus"] = None,
        anomaly_threshold: float = 3.0,
        max_chunk_tokens: int = 256,
    ):
        """
        Args:
            neural_interface: The MLX model interface
            stream_manager: Source of stream chunks
            context_window: Sliding token window
            fast_weight_updater: TTT engine (optional)
            regulator: Homeostatic regulator (optional)
            hippocampus: Memory system (optional)
            anomaly_threshold: Prediction error above this triggers anomaly
            max_chunk_tokens: Max tokens to process per chunk
        """
        self.neural_interface = neural_interface
        self.stream_manager = stream_manager
        self.context_window = context_window
        self.fast_weight_updater = fast_weight_updater
        self.regulator = regulator
        self.hippocampus = hippocampus
        self.anomaly_threshold = anomaly_threshold
        self.max_chunk_tokens = max_chunk_tokens
        
        # Statistics
        self.stats = PerceptionStats()
        
        # Control
        self.running = False
        self._stop_event = asyncio.Event()
        
        # Callbacks for perception events
        self._on_perception_callbacks: List[Callable[[PerceptionResult], Awaitable[None]]] = []
        self._on_anomaly_callbacks: List[Callable[[PerceptionResult], Awaitable[None]]] = []
        self._on_user_chunk_callbacks: List[Callable[[StreamChunk], Awaitable[None]]] = []
    
    def on_perception(self, callback: Callable[[PerceptionResult], Awaitable[None]]):
        """Register callback for every perception event."""
        self._on_perception_callbacks.append(callback)
    
    def on_anomaly(self, callback: Callable[[PerceptionResult], Awaitable[None]]):
        """Register callback for anomaly (high prediction error) events."""
        self._on_anomaly_callbacks.append(callback)
    
    def on_user_chunk(self, callback: Callable[[StreamChunk], Awaitable[None]]):
        """Register callback for user input chunks (triggers response generation)."""
        self._on_user_chunk_callbacks.append(callback)
    
    async def start(self):
        """Start the perception loop."""
        self.running = True
        self._stop_event.clear()
        logger.info("Perception loop started")
    
    async def stop(self):
        """Stop the perception loop."""
        self.running = False
        self._stop_event.set()
        logger.info("Perception loop stopped")
    
    async def run(self):
        """
        Main perception loop.
        
        Continuously processes chunks from the stream manager.
        """
        await self.start()
        
        try:
            async for chunk in self.stream_manager:
                if self._stop_event.is_set():
                    break
                
                try:
                    result = await self.perceive(chunk)
                    await self._handle_perception_result(result)
                except Exception as e:
                    logger.error(f"Error processing chunk: {e}")
                    continue
        
        except asyncio.CancelledError:
            pass
        finally:
            await self.stop()
    
    async def perceive(self, chunk: StreamChunk) -> PerceptionResult:
        """
        Perceive a single stream chunk.
        
        Runs a forward pass and measures prediction error.
        
        Args:
            chunk: The stream chunk to process
        
        Returns:
            PerceptionResult with metrics
        """
        start_time = time.time()
        
        # Get current context
        context_tokens = self.context_window.get_token_ids()
        
        # Tokenize the chunk
        target_tokens = self.neural_interface.tokenizer.encode(chunk.text)
        
        # Truncate if too long
        if len(target_tokens) > self.max_chunk_tokens:
            target_tokens = target_tokens[:self.max_chunk_tokens]
        
        # Run prediction (forward pass)
        prediction = self.neural_interface.predict(
            context_tokens=context_tokens,
            target_tokens=target_tokens,
            include_full_logprobs=False
        )
        
        # Add tokens to context window
        self.context_window.append_tokens(
            token_ids=target_tokens,
            source=chunk.source,
            chunk_id=chunk.chunk_id,
            text=chunk.text
        )
        
        # Determine if this is surprising
        is_surprising = prediction.prediction_error > self.anomaly_threshold
        
        # Mark chunk as processed
        chunk.mark_processed(prediction.prediction_error)
        
        processing_time = time.time() - start_time
        
        result = PerceptionResult(
            chunk=chunk,
            prediction_error=prediction.prediction_error,
            perplexity=prediction.perplexity,
            tokens_processed=len(target_tokens),
            is_surprising=is_surprising,
            processing_time=processing_time,
            prediction_result=prediction,
        )
        
        # Update stats
        self.stats.record(result)
        
        logger.debug(
            f"Perceived [{chunk.source}] {len(target_tokens)} tokens, "
            f"error={prediction.prediction_error:.3f}, "
            f"surprise={is_surprising}"
        )
        
        return result
    
    async def _handle_perception_result(self, result: PerceptionResult):
        """Handle the result of perceiving a chunk."""
        
        # 1. Update TTT (Fast Weights) if available
        if self.fast_weight_updater and result.prediction_result:
            try:
                # TTT learns from prediction error
                if result.prediction_result.full_logprobs:
                    self.fast_weight_updater.update(
                        token_ids=result.prediction_result.target_tokens,
                        logprobs=result.prediction_result.full_logprobs,
                    )
            except Exception as e:
                logger.error(f"TTT update error: {e}")
        
        # 2. Update Homeostasis if available
        if self.regulator:
            try:
                # Accumulate pressure based on prediction error
                self.regulator.update_with_observation(
                    perplexity=result.perplexity,
                    tokens_processed=result.tokens_processed,
                )
            except Exception as e:
                logger.error(f"Homeostasis update error: {e}")
        
        # 3. Store in memory if surprising
        if self.hippocampus and result.is_surprising:
            try:
                # High prediction error = worth remembering
                await self._store_surprising_chunk(result)
            except Exception as e:
                logger.error(f"Memory storage error: {e}")
        
        # 4. Fire perception callbacks
        for callback in self._on_perception_callbacks:
            try:
                await callback(result)
            except Exception as e:
                logger.error(f"Perception callback error: {e}")
        
        # 5. Handle special cases
        if result.chunk.source == "user":
            # User input - trigger response generation
            for callback in self._on_user_chunk_callbacks:
                try:
                    await callback(result.chunk)
                except Exception as e:
                    logger.error(f"User chunk callback error: {e}")
        
        elif result.is_surprising:
            # Anomaly detected - fire anomaly callbacks
            for callback in self._on_anomaly_callbacks:
                try:
                    await callback(result)
                except Exception as e:
                    logger.error(f"Anomaly callback error: {e}")
    
    async def _store_surprising_chunk(self, result: PerceptionResult):
        """Store a surprising chunk in memory."""
        # Create an episode from the chunk
        # This integrates with the existing memory system
        if not self.hippocampus:
            return
        
        from src.memory.schemas import EpisodicMemory
        
        episode = EpisodicMemory(
            id=f"stream_{result.chunk.chunk_id}",
            interaction_text=result.chunk.text,
            surprise_score=result.prediction_error,
            embedding=None,  # Would need to compute embedding
            importance=min(1.0, result.prediction_error / 10.0),  # Scale to 0-1
            tokens_generated=result.tokens_processed,
            metadata={
                "source": result.chunk.source,
                "chunk_id": result.chunk.chunk_id,
                "perplexity": result.perplexity,
            }
        )
        
        # Add to hippocampus
        self.hippocampus.add_episode(episode)
        logger.debug(f"Stored surprising chunk in memory: {result.chunk.chunk_id}")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get perception loop statistics."""
        return {
            "running": self.running,
            "stats": self.stats.to_dict(),
            "context_window": self.context_window.get_stats(),
            "anomaly_threshold": self.anomaly_threshold,
        }
