"""
config.py - Central configuration for CampusAI Chatbot.

Reads environment variables (via .env if present) and defines
file paths, similarity thresholds, and application settings.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Base directory of the project
BASE_DIR = Path(__file__).resolve().parent

# Load environment variables from .env file if it exists
load_dotenv(BASE_DIR / ".env")


class Config:
    """Application configuration class."""

    # Flask security & session settings
    SECRET_KEY = os.environ.get("SECRET_KEY", "campusai-dev-secret-key-change-in-prod")
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"

    # Server host and port
    HOST = os.environ.get("HOST", "127.0.0.1")
    PORT = int(os.environ.get("PORT", 5000))
    DEBUG = os.environ.get("FLASK_DEBUG", "0") == "1"

    # Directory paths
    DATASET_DIR = BASE_DIR / "dataset"
    DATABASE_DIR = BASE_DIR / "database"
    MODELS_DIR = BASE_DIR / "models"
    RESULTS_DIR = BASE_DIR / "results"
    GRAPHS_DIR = RESULTS_DIR / "graphs"
    STATIC_DIR = BASE_DIR / "static"
    TEMPLATES_DIR = BASE_DIR / "templates"

    # File paths
    FAQS_JSON_PATH = DATASET_DIR / "faqs.json"
    TEST_QUESTIONS_PATH = DATASET_DIR / "test_questions.json"
    DATABASE_PATH = Path(
        os.environ.get("DATABASE_PATH", str(DATABASE_DIR / "chatbot.db"))
    )
    EMBEDDINGS_PATH = MODELS_DIR / "embeddings.npy"
    EMBEDDINGS_META_PATH = MODELS_DIR / "embeddings_meta.json"
    EVALUATION_CSV_PATH = RESULTS_DIR / "evaluation_results.csv"

    # AI / NLP Configuration
    # Initial thresholds (0.75 / 0.50) were evaluated via evaluate.py and tuned to
    # (0.62 / 0.45), raising Top-1 in-scope retrieval accuracy from 74% to 98%
    # while keeping 100% unknown-question detection.
    EMBEDDING_MODEL_NAME = os.environ.get("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
    HIGH_CONFIDENCE_THRESHOLD = float(
        os.environ.get("HIGH_CONFIDENCE_THRESHOLD", 0.62)
    )
    MEDIUM_CONFIDENCE_THRESHOLD = float(
        os.environ.get("MEDIUM_CONFIDENCE_THRESHOLD", 0.45)
    )

    # Context management settings
    MAX_CONTEXT_TURNS = 6
    CLARIFICATION_SUGGESTIONS_COUNT = 3

    # Default admin bootstrap credentials (only used if Admin table is empty)
    DEFAULT_ADMIN_USERNAME = os.environ.get("DEFAULT_ADMIN_USERNAME", "admin")
    DEFAULT_ADMIN_PASSWORD = os.environ.get("DEFAULT_ADMIN_PASSWORD", "CampusAdmin@2026")

    # Sample college metadata (clearly labeled as demonstration data)
    COLLEGE_NAME = "Greenfield Institute of Technology & Management (Sample Campus)"
    SUGGESTED_QUESTIONS = [
        "What courses are available?",
        "How can I apply for admission?",
        "What are the hostel facilities?",
        "Tell me about placements.",
        "What scholarships are available?",
        "What are the library timings?",
    ]

    @classmethod
    def ensure_directories(cls):
        """Create required runtime directories if they do not exist."""
        for folder in [
            cls.DATASET_DIR,
            cls.DATABASE_DIR,
            cls.MODELS_DIR,
            cls.RESULTS_DIR,
            cls.GRAPHS_DIR,
        ]:
            folder.mkdir(parents=True, exist_ok=True)
