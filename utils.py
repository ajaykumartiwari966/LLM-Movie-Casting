# PURPOSE: Central config and shared helpers used across all modules.
# Change model path and settings here — applies everywhere automatically.

import os

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
FAISS_INDEX_DIR = os.path.join(BASE_DIR, "faiss_index")   # where vector DB is saved
MODEL_PATH      = os.path.join(BASE_DIR, "models", "llama-2-7b-chat.gguf")

# ─── Chunking settings ────────────────────────────────────────────────────────
CHUNK_SIZE    = 500    # characters per chunk
CHUNK_OVERLAP = 50     # overlap between chunks to preserve context

# ─── Retrieval settings ───────────────────────────────────────────────────────
TOP_K = 4              # number of most relevant chunks to retrieve per query

# ─── Embedding model ──────────────────────────────────────────────────────────
EMBEDDING_MODEL = "all-MiniLM-L6-v2"   # fast, lightweight, good quality

# ─── LLM settings ─────────────────────────────────────────────────────────────
MAX_TOKENS  = 512
TEMPERATURE = 0.7      # 0 = focused/deterministic, 1 = creative/varied
TOP_P       = 0.95