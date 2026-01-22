"""
Configuration Management for Voice Assistant System

This module handles all configuration settings for the NLU engine,
models, API, and deployment environments.
"""

import os
from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings with environment variable support"""
    
    # Application Info
    APP_NAME: str = "Voice Assistant Command Understanding System"
    APP_VERSION: str = "1.0.0"
    APP_DESCRIPTION: str = "Production-grade NLU system for blind-assistant voice commands"
    
    # Environment
    ENVIRONMENT: str = os.getenv("ENVIRONMENT", "development")
    DEBUG: bool = os.getenv("DEBUG", "true").lower() == "true"
    
    # API Settings
    API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
    API_PORT: int = int(os.getenv("API_PORT", "8000"))
    API_RELOAD: bool = os.getenv("API_RELOAD", "true").lower() == "true"
    CORS_ORIGINS: list = ["*"]  # In production, specify exact origins
    
    # Paths
    BASE_DIR: Path = Path(__file__).parent
    MODEL_DIR: Path = BASE_DIR / "models" / "trained"
    DATA_DIR: Path = BASE_DIR.parent / "training" / "data"
    LOG_DIR: Path = BASE_DIR / "logs"
    
    # NLU Engine Settings
    USE_TRANSFORMER_MODEL: bool = os.getenv("USE_TRANSFORMER_MODEL", "false").lower() == "true"
    MODEL_NAME: str = os.getenv("MODEL_NAME", "distilbert-base-uncased")
    CONFIDENCE_THRESHOLD: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.7"))
    DEVICE: Optional[str] = os.getenv("DEVICE", None)  # None for auto-detect
    
    # Preprocessing Settings
    REMOVE_FILLERS: bool = True
    EXPAND_CONTRACTIONS: bool = True
    
    # Logging Settings
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    LOG_FORMAT: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    ENABLE_COMMAND_LOGGING: bool = True
    
    # Performance Settings
    MAX_BATCH_SIZE: int = 32
    MAX_TEXT_LENGTH: int = 512
    REQUEST_TIMEOUT: int = 30  # seconds
    
    # Model Training Settings
    TRAIN_BATCH_SIZE: int = 16
    EVAL_BATCH_SIZE: int = 32
    LEARNING_RATE: float = 2e-5
    NUM_EPOCHS: int = 3
    WARMUP_STEPS: int = 500
    WEIGHT_DECAY: float = 0.01
    
    # Intent and Slot Settings
    SUPPORTED_INTENTS: list = [
        "object_detect",
        "read_text",
        "call_contact",
        "add_face",
        "unknown"
    ]
    
    class Config:
        env_file = ".env"
        case_sensitive = True
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Create directories if they don't exist
        self.MODEL_DIR.mkdir(parents=True, exist_ok=True)
        self.LOG_DIR.mkdir(parents=True, exist_ok=True)


# Global settings instance
settings = Settings()


# ============================================================================
# Helper Functions
# ============================================================================

def get_model_path(model_type: str = "intent_classifier") -> Optional[Path]:
    """
    Get path to trained model.
    
    Args:
        model_type: Type of model ('intent_classifier' or 'slot_extractor')
        
    Returns:
        Path to model or None if not found
    """
    model_path = settings.MODEL_DIR / model_type
    if model_path.exists():
        return model_path
    return None


def is_production() -> bool:
    """Check if running in production environment"""
    return settings.ENVIRONMENT.lower() == "production"


def is_development() -> bool:
    """Check if running in development environment"""
    return settings.ENVIRONMENT.lower() == "development"


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == "__main__":
    print("Application Settings:")
    print("=" * 80)
    print(f"App Name: {settings.APP_NAME}")
    print(f"Version: {settings.APP_VERSION}")
    print(f"Environment: {settings.ENVIRONMENT}")
    print(f"Debug: {settings.DEBUG}")
    print(f"\nAPI Configuration:")
    print(f"Host: {settings.API_HOST}")
    print(f"Port: {settings.API_PORT}")
    print(f"\nNLU Configuration:")
    print(f"Use Transformer: {settings.USE_TRANSFORMER_MODEL}")
    print(f"Model Name: {settings.MODEL_NAME}")
    print(f"Confidence Threshold: {settings.CONFIDENCE_THRESHOLD}")
    print(f"Device: {settings.DEVICE or 'auto-detect'}")
    print(f"\nPaths:")
    print(f"Base Dir: {settings.BASE_DIR}")
    print(f"Model Dir: {settings.MODEL_DIR}")
    print(f"Data Dir: {settings.DATA_DIR}")
    print(f"Log Dir: {settings.LOG_DIR}")
