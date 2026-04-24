# PURPOSE: Central config and shared helpers used across all modules.

import os

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
FAISS_INDEX_DIR = os.path.join(BASE_DIR, "faiss_index")
MODEL_PATH      = os.path.join(BASE_DIR, "models", "llama-2-7b-chat.gguf")
TEMP_DIR        = os.path.join(BASE_DIR, "temp")

# ─── Chunking settings ────────────────────────────────────────────────────────
CHUNK_SIZE    = 500
CHUNK_OVERLAP = 50

# ─── Retrieval settings ───────────────────────────────────────────────────────
TOP_K = 4

# ─── Embedding model ──────────────────────────────────────────────────────────
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# ─── LLM settings ─────────────────────────────────────────────────────────────
MAX_TOKENS  = 512
TEMPERATURE = 0.7
TOP_P       = 0.95

# ─── Image settings ───────────────────────────────────────────────────────────
SUPPORTED_IMAGES = [".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif"]

# ─── Video settings ───────────────────────────────────────────────────────────
SUPPORTED_VIDEOS  = [".mp4", ".avi", ".mov", ".mkv", ".gif"]
FRAME_INTERVAL    = 30      # extract 1 frame every 30 seconds for long videos
MAX_FRAMES        = 50      # cap at 50 frames to manage memory
FACE_MIN_AREA     = 500     # minimum contour area to count as face

# ─── Ensure temp dir exists ───────────────────────────────────────────────────
os.makedirs(TEMP_DIR, exist_ok=True)