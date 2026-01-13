"""
This module contains all configuration parameters for the application,
including model settings, API configuration and system parameters.
"""
import os
from pathlib import Path
from typing import List
from pydantic_settings import BaseSettings

class Settings(BaseSettings):    
    BASE_DIR: Path = Path(__file__).parent.parent
    DATA_DIR: Path = BASE_DIR / "data"
    MODEL_DIR: Path = DATA_DIR / "models"
    LOG_DIR: Path = BASE_DIR / "logs"
    
    # Model 
    MODEL_NAME: str = "yolov8n.pt"
    MODEL_PATH: Path = MODEL_DIR / MODEL_NAME
    CONFIDENCE_THRESHOLD: float = 0.25
    IOU_THRESHOLD: float = 0.40
    IMAGE_SIZE: int = 640
    
    # Detection classes (customize for warehouse)
    DETECTION_CLASSES: List[str] = [
        "person", "box", "pallet", "forklift", 
        "package", "obstacle", "vehicle"
    ]
    MAX_FPS: int = 30
    BATCH_SIZE: int = 16
    NUM_WORKERS: int = 4
    DEVICE: str = "cuda" 
    
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    API_TITLE: str = "Warehouse Vision API"
    API_VERSION: str = "1.0.0"
    DEBUG: bool = False
    
    MLFLOW_TRACKING_URI: str = "http://localhost:5000"
    EXPERIMENT_NAME: str = "warehouse_vision"
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    MAX_TRACK_AGE: int = 30  
    MIN_DETECTION_CONFIDENCE: float = 0.4
    
    COLLISION_DISTANCE_THRESHOLD: float = 1.5  # meters
    EMERGENCY_STOP_DISTANCE: float = 0.5  
    
    class Config:
        env_file = ".env"
        case_sensitive = True

settings = Settings()
settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
settings.MODEL_DIR.mkdir(parents=True, exist_ok=True)
settings.LOG_DIR.mkdir(parents=True, exist_ok=True)