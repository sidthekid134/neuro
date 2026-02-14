import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

# ANSI color codes
RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
BLUE = "\033[34m"
MAGENTA = "\033[35m"
CYAN = "\033[36m"
WHITE = "\033[37m"

class ColoredFormatter(logging.Formatter):
    """
    Custom formatter that adds colors to log levels and timestamps.
    """
    
    COLORS = {
        logging.DEBUG: CYAN,
        logging.INFO: GREEN,
        logging.WARNING: YELLOW,
        logging.ERROR: RED,
        logging.CRITICAL: RED + BOLD,
    }

    def format(self, record):
        log_color = self.COLORS.get(record.levelno, WHITE)
        
        # Format the timestamp
        asctime = self.formatTime(record, self.datefmt)
        
        # Format the level name
        levelname = record.levelname
        if levelname:
            levelname = f"{log_color}{levelname}{RESET}"
            
        # Format the name (logger name)
        name = f"{MAGENTA}{record.name}{RESET}"
        
        # Format the message
        message = record.getMessage()
        
        # Construct the final log message
        # Format: TIMESTAMP - LOGGER - LEVEL - MESSAGE
        return f"{asctime} - {name} - {levelname} - {message}"


class PlainFormatter(logging.Formatter):
    """Plain text formatter for file logging (no ANSI codes)."""
    
    def format(self, record):
        asctime = self.formatTime(record, self.datefmt)
        return f"{asctime} - {record.name} - {record.levelname} - {record.getMessage()}"


def setup_logging(log_level="INFO"):
    """
    Configures logging with timestamps, colors for console, and file output.
    
    Log files are written to {project_root}/logs/ with rotation at 10MB.
    Set NEURO_LOG_LEVEL=DEBUG for maximum verbosity including all
    subsystem parameters and weights per interaction.
    """
    level = getattr(logging, log_level.upper(), logging.INFO)
    
    # Define date format
    date_format = "%Y-%m-%d %H:%M:%S"
    
    # Create formatters
    console_formatter = ColoredFormatter(datefmt=date_format)
    file_formatter = PlainFormatter(datefmt=date_format)

    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    
    # Remove existing handlers to avoid duplicates
    if root_logger.handlers:
        root_logger.handlers = []

    # Create console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(console_formatter)
    root_logger.addHandler(console_handler)
    
    # Create file handler (rotating, 10MB max, 5 backups)
    log_dir = Path(__file__).parent.parent.parent / "logs"
    log_dir.mkdir(exist_ok=True)
    
    file_handler = RotatingFileHandler(
        log_dir / "neuro.log",
        maxBytes=10 * 1024 * 1024,  # 10MB
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setFormatter(file_formatter)
    # File always captures DEBUG for post-mortem analysis
    file_handler.setLevel(logging.DEBUG)
    root_logger.addHandler(file_handler)
    
    # Suppress noisy libraries
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("watchdog").setLevel(logging.WARNING)

    return root_logger
