"""
Neuro Living Model - Real-time Dashboard Server

FastAPI application with WebSocket support for streaming
internal system state to a real-time web dashboard.
"""

import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Dict, Any, Optional, Set

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles

from src.core.organism import Organism

logger = logging.getLogger(__name__)

app = FastAPI(title="Neuro Living Model", version="1.0.0")

# Check if React build exists
FRONTEND_BUILD_DIR = Path(__file__).parent.parent.parent / "frontend" / "dist"

# Mount static files if React build exists
if FRONTEND_BUILD_DIR.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_BUILD_DIR / "assets"), name="assets")


class DashboardState:
    """
    Manages shared state between the organism and connected WebSocket clients.
    Broadcasts system events in real-time.
    """

    def __init__(self):
        self.organism: Optional[Organism] = None
        self.clients: Set[WebSocket] = set()
        self._lock = asyncio.Lock()
        self._last_interaction_result: Optional[Dict[str, Any]] = None

    async def broadcast(self, event_type: str, data: Dict[str, Any]):
        """Send an event to all connected WebSocket clients."""
        message = json.dumps({"type": event_type, "data": data, "timestamp": time.time()})
        disconnected = set()
        for ws in self.clients:
            try:
                await ws.send_text(message)
            except Exception:
                disconnected.add(ws)
        self.clients -= disconnected

    async def broadcast_status(self):
        """Broadcast full system status to all clients."""
        if self.organism:
            status = self.organism.get_status()
            await self.broadcast("status", status)

    async def broadcast_interaction(self, result: Dict[str, Any]):
        """Broadcast a conversation interaction result."""
        self._last_interaction_result = result
        await self.broadcast("interaction", result)

    async def broadcast_sleep(self, result: Dict[str, Any]):
        """Broadcast sleep cycle result."""
        await self.broadcast("sleep", result)

    async def broadcast_event(self, event_type: str, data: Dict[str, Any]):
        """Broadcast a generic event."""
        await self.broadcast(event_type, data)


# Global state
dashboard = DashboardState()


# ─── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def serve_dashboard():
    """Serve the dashboard - React build if available."""
    # Check for React build first
    react_index = FRONTEND_BUILD_DIR / "index.html"
    if react_index.exists():
        return FileResponse(react_index, media_type="text/html")
    
    return HTMLResponse(
        content="""
        <html>
            <body style="font-family: sans-serif; background: #111; color: #eee; display: flex; justify-content: center; align-items: center; height: 100vh;">
                <div style="text-align: center;">
                    <h1>Neuro Mark IV Dashboard</h1>
                    <p>Frontend build not found.</p>
                    <p>Please run <code>cd frontend && npm install && npm run build</code></p>
                </div>
            </body>
        </html>
        """,
        status_code=404
    )


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    """
    WebSocket endpoint for real-time dashboard updates.
    
    Incoming messages (from client):
        {"action": "chat", "message": "..."}
        {"action": "command", "command": "/status"|"/sleep"|"/new"|"/ego"|"/feedback ..."}
    
    Outgoing messages (to client):
        {"type": "status", "data": {...}, "timestamp": ...}
        {"type": "interaction", "data": {...}, "timestamp": ...}
        {"type": "sleep", "data": {...}, "timestamp": ...}
        {"type": "ego", "data": {...}, "timestamp": ...}
        {"type": "error", "data": {"message": "..."}, "timestamp": ...}
    """
    await ws.accept()
    dashboard.clients.add(ws)
    logger.info(f"WebSocket client connected ({len(dashboard.clients)} total)")

    # Send initial status
    if dashboard.organism:
        status = dashboard.organism.get_status()
        await ws.send_text(json.dumps({
            "type": "status",
            "data": status,
            "timestamp": time.time(),
        }))

        # Send conversation history for restoration
        history = dashboard.organism.conversation_history
        await ws.send_text(json.dumps({
            "type": "history",
            "data": history,
            "timestamp": time.time(),
        }))

    try:
        while True:
            raw = await ws.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                await ws.send_text(json.dumps({
                    "type": "error",
                    "data": {"message": "Invalid JSON"},
                    "timestamp": time.time(),
                }))
                continue

            await _handle_client_message(ws, msg)

    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
    finally:
        dashboard.clients.discard(ws)
        logger.info(f"WebSocket client disconnected ({len(dashboard.clients)} total)")


async def _handle_client_message(ws: WebSocket, msg: Dict[str, Any]):
    """Route an incoming WebSocket message to the appropriate handler."""
    action = msg.get("action", "")
    organism = dashboard.organism

    if not organism:
        await ws.send_text(json.dumps({
            "type": "error",
            "data": {"message": "Organism not initialized"},
            "timestamp": time.time(),
        }))
        return

    if action == "chat":
        user_message = msg.get("message", "").strip()
        if not user_message:
            return

        # Log user message to terminal
        logger.info(f"[USER] {user_message}")

        # Broadcast that we're generating
        await dashboard.broadcast("generating", {"message": user_message})

        # Callback invoked when background post-processing finishes
        async def _on_post_process_complete(updated_metadata):
            await dashboard.broadcast("interaction_update", updated_metadata)
            await dashboard.broadcast_status()

        # Process through the Living Model pipeline — returns immediately
        # after generation; post-processing runs in the background.
        chat_start = time.time()
        result = await organism.process_input(
            user_message,
            on_post_process_complete=_on_post_process_complete,
        )
        chat_latency = (time.time() - chat_start) * 1000.0

        # Log response summary
        response_text = result.get("response", "")
        logger.info(f"[ASSISTANT] {response_text}")
        logger.info(
            f"[CHAT SUMMARY] tokens={result.get('tokens_generated', 0)}, "
            f"latency={chat_latency:.0f}ms, "
            f"alpha={result.get('avg_alpha', 0):.3f}, "
            f"entropy={result.get('avg_entropy', 0):.3f}, "
            f"tau={result.get('tau', 0):.3f}, "
            f"transformer_pct={result.get('transformer_activations', 0) / max(1, result.get('tokens_generated', 1)) * 100:.1f}%"
        )

        # Broadcast the response immediately (no waiting for post-processing)
        await dashboard.broadcast_interaction(result)

    elif action == "command":
        command = msg.get("command", "").strip().lower()
        await _handle_command(command)

    elif action == "get_status":
        status = organism.get_status()
        await ws.send_text(json.dumps({
            "type": "status",
            "data": status,
            "timestamp": time.time(),
        }))


async def _handle_command(command: str):
    """Handle a slash command."""
    organism = dashboard.organism
    if not organism:
        return

    if command == "/status":
        await dashboard.broadcast_status()

    elif command == "/sleep":
        await dashboard.broadcast_event("sleep_start", {})
        result = await organism.force_sleep()
        await dashboard.broadcast_sleep(result or {})
        await dashboard.broadcast_status()

    elif command == "/new":
        organism.new_conversation()
        await dashboard.broadcast_event("new_conversation", {})
        await dashboard.broadcast_status()

    elif command == "/ego":
        if organism.ego_anchor:
            report = organism.ego_anchor.check_integrity()
            await dashboard.broadcast_event("ego", report)

    elif command.startswith("/feedback"):
        from src.neuromodulation.reward import parse_feedback_command
        rating = parse_feedback_command(command)
        if rating is not None:
            success = await organism.apply_feedback(rating)
            await dashboard.broadcast_event("feedback", {
                "rating": rating,
                "applied": success,
            })


# ─── Status broadcast loop ────────────────────────────────────────────────────

async def _status_broadcast_loop():
    """Periodically broadcast system status to all clients."""
    while True:
        await asyncio.sleep(2)
        if dashboard.clients and dashboard.organism:
            try:
                await dashboard.broadcast_status()
            except Exception as e:
                logger.error(f"Status broadcast error: {e}")


def start_broadcast_loop():
    """Start the periodic status broadcaster. Call from startup hook."""
    asyncio.create_task(_status_broadcast_loop())
