class NeuroException(Exception):
    """Base exception for Neuro system."""
    pass

class ConfigurationError(NeuroException):
    """Raised when configuration is invalid or missing."""
    pass

class MemoryOverflowError(NeuroException):
    """Raised when memory usage exceeds threshold."""
    pass

class PressureThresholdError(NeuroException):
    """Raised when pressure exceeds critical limits."""
    pass

class ModelLoadError(NeuroException):
    """Raised when model fails to load."""
    pass
