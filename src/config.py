"""Centralized configuration for the Airport Q&A Bot."""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# ── Paths ────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
KNOWLEDGE_FILE = DATA_DIR / "airport_knowledge.txt"
FAISS_INDEX_DIR = DATA_DIR / "faiss_index"

# ── OpenRouter / LLM ────────────────────────────────────────────────────────
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
LLM_MODEL_NAME = "nvidia/nemotron-3-super-120b-a12b:free"
LLM_TEMPERATURE = 0.3

# ── Embeddings ───────────────────────────────────────────────────────────────
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# ── Text Splitting ───────────────────────────────────────────────────────────
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# ── Retriever ────────────────────────────────────────────────────────────────
RETRIEVER_TOP_K = 3
