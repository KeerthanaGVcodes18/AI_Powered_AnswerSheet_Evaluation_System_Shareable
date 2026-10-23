import os
from pathlib import Path

# Base Directory
BASE_DIR = Path(__file__).resolve().parent

class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY', 'ai-evaluator-dev-secret-key-2026')
    
    # Database Configuration
    DATABASE_PATH = BASE_DIR / 'data' / 'app.db'
    
    # Upload Directories
    UPLOAD_FOLDER = BASE_DIR / 'uploads'
    QUESTION_PAPERS_DIR = UPLOAD_FOLDER / 'question_papers'
    MODEL_PAPERS_DIR = UPLOAD_FOLDER / 'model_papers'
    STUDENT_SCRIPTS_DIR = UPLOAD_FOLDER / 'student_scripts'
    
    # Model Directories
    MODELS_DIR = BASE_DIR / 'models'
    SBERT_MODEL_DIR = MODELS_DIR / 'sbert'
    RANDOM_FOREST_DIR = MODELS_DIR / 'random_forest'
    
    # Data & Log Directories
    DATA_DIR = BASE_DIR / 'data'
    TRAINING_DATA_DIR = DATA_DIR / 'training'
    LOGS_DIR = BASE_DIR / 'logs'
    
    # Allowed Extensions & Upload Limits
    ALLOWED_EXTENSIONS = {'pdf'}
    MAX_CONTENT_LENGTH = 32 * 1024 * 1024  # 32 MB max upload limit
    
    # Server configuration
    HOST = '127.0.0.1'
    PORT = 5000
    DEBUG = True

def ensure_directories():
    """Ensure all required system directories exist upon startup."""
    dirs = [
        Config.UPLOAD_FOLDER,
        Config.QUESTION_PAPERS_DIR,
        Config.MODEL_PAPERS_DIR,
        Config.STUDENT_SCRIPTS_DIR,
        Config.MODELS_DIR,
        Config.SBERT_MODEL_DIR,
        Config.RANDOM_FOREST_DIR,
        Config.DATA_DIR,
        Config.TRAINING_DATA_DIR,
        Config.LOGS_DIR,
    ]
    for directory in dirs:
        directory.mkdir(parents=True, exist_ok=True)
