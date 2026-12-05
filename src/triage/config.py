"""All settings in one place. Values come from environment variables / .env."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Repo root = two levels up from src/triage/config.py
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CATALOG_PATH = DATA_DIR / "catalog.json"
CHROMA_DIR = DATA_DIR / "chroma"
COLLECTION_NAME = "request_types"

# Multilingual: Phase 1's English-only all-MiniLM-L6-v2 missed most non-English
# complaints. If you change this, rebuild the index (python -m triage.build_index).
EMBED_MODEL = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-small")

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "anthropic").lower()
DEFAULT_MODELS = {
    "anthropic": "claude-haiku-5-5",  # small + fast is plenty for picking 1 of 5
    "openai": "gpt-4o-mini",
    "ollama": "llama3.1:8b",
}
LLM_MODEL = os.getenv("LLM_MODEL") or DEFAULT_MODELS.get(LLM_PROVIDER, "")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# Intake agent behaviour
TOP_K = 5                    # how many candidate types retrieval hands to the LLM
CLARIFY_THRESHOLD = 0.6      # below this confidence the agent must ask a question
