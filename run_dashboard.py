#!/usr/bin/env python3
"""
Neuro Living Model - Dashboard Entry Point

Starts the FastAPI server with the real-time dashboard and boots
the Organism in the background. All interaction happens through
the web UI at http://localhost:8000.

Usage:
    python run_dashboard.py [--log-level DEBUG|INFO|WARNING|ERROR] [--port 8000]
"""

import argparse
import logging
import os
import sys

# Ensure the project root is in the python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import uvicorn
from src.server.app import app, dashboard
from src.core.organism import Organism


async def boot_organism():
    """Initialize and start the Living Model organism."""
    logger = logging.getLogger(__name__)
    logger.info("Booting Neuro organism for dashboard...")

    organism = Organism()
    await organism.start()

    # Wire it into the dashboard state
    dashboard.organism = organism

    logger.info("Organism online and connected to dashboard.")
    return organism


def main():
    parser = argparse.ArgumentParser(
        description="Neuro Living Model - Real-time Dashboard"
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to run the dashboard server on (default: 8000)",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host to bind the server to (default: 127.0.0.1)",
    )

    args = parser.parse_args()

    from src.utils.logging_config import setup_logging
    setup_logging(args.log_level)

    logger = logging.getLogger(__name__)

    from src.server.app import start_broadcast_loop

    @app.on_event("startup")
    async def startup():
        await boot_organism()
        start_broadcast_loop()

    @app.on_event("shutdown")
    async def shutdown():
        if dashboard.organism:
            logger.info("Shutting down organism...")
            await dashboard.organism.stop()
            logger.info("Organism stopped.")

    print("\n" + "=" * 60)
    print("  NEURO LIVING MODEL - Real-time Dashboard")
    print("=" * 60)
    print(f"  Dashboard: http://{args.host}:{args.port}")
    print(f"  Log level: {args.log_level}")
    print("=" * 60 + "\n")

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level=args.log_level.lower(),
    )


if __name__ == "__main__":
    main()
