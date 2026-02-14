import logging
import sys

# ANSI color codes
RESET = "\033[0m"
BOLD = "\033[1m"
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

def setup_logging(log_level="INFO"):
    """
    Configures logging with timestamps and colors.
    """
    level = getattr(logging, log_level.upper(), logging.INFO)
    
    # Define date format
    date_format = "%Y-%m-%d %H:%M:%S"
    
    # Create formatter
    formatter = ColoredFormatter(datefmt=date_format)

    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    
    # Remove existing handlers to avoid duplicates
    if root_logger.handlers:
        root_logger.handlers = []

    # Create console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)
    
    # Suppress noisy libraries
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("watchdog").setLevel(logging.WARNING)

    return root_logger
