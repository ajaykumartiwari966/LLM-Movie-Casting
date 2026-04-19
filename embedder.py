# PURPOSE: Convert text chunks into vector embeddings and store them
# in a FAISS index for fast similarity search.
#
# Why embeddings?
#   Words like "actor" and "performer" mean similar things but look
#   completely different as text. Embeddings convert text to numbers
#   (vectors) where similar meanings are close together in space.
#   This lets us find relevant chunks even when exact words don't match.
#
# Why FAISS?
#   Facebook AI Similarity Search — extremely fast nearest-neighbor
#   search even with millions of vectors. Free and runs locally.

import os
import faiss
import numpy as np
import pickle
from sentence_transformers import SentenceTransformer
from utils import FAISS_INDEX_DIR, EMBEDDING_MODEL

# File paths for saving the index
INDEX_FILE  = os.path.join(FAISS_INDEX_DIR, "index.faiss")
CHUNKS_FILE = os.path.join(FAISS_INDEX_DIR, "chunks.pkl")


def get_embedding_model():
    """
    PURPOSE: Load the sentence embedding model.
    all-MiniLM-L6-v2 is a great balance of speed and quality:
      - 384-dimensional embeddings
      - Runs on CPU comfortably
      - Pre-trained on 1B+ sentence pairs
    """
    print(f"Loading embedding model: {EMBEDDING_MODEL}")
    return SentenceTransformer(EMBEDDING_MODEL)


def build_faiss_index(chunks):
    """
    PURPOSE: Convert all text chunks to embeddings and build FAISS index.
    Steps:
      1. Embed all chunks using SentenceTransformer
      2. Create FAISS index (IndexFlatL2 = exact search by L2 distance)
      3. Add all embeddings to index
      4. Save index + original chunks to disk
    The index maps each chunk to a position in vector space.
    When a query comes in, FAISS finds the closest chunks instantly.
    """
    os.makedirs(FAISS_INDEX_DIR, exist_ok=True)

    model = get_embedding_model()

    # Step 1: Embed all chunks (batch for speed)
    print(f"Embedding {len(chunks)} chunks...")
    embeddings = model.encode(
        chunks,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    # Step 2: Create FAISS index
    # IndexFlatL2 = brute force exact search — fine for <100k chunks
    dimension = embeddings.shape[1]              # 384 for MiniLM
    index     = faiss.IndexFlatL2(dimension)

    # Step 3: Normalize + add embeddings
    faiss.normalize_L2(embeddings)               # normalize for cosine similarity
    index.add(embeddings.astype(np.float32))

    # Step 4: Save to disk so we don't re-embed on every app restart
    faiss.write_index(index, INDEX_FILE)
    with open(CHUNKS_FILE, "wb") as f:
        pickle.dump(chunks, f)

    print(f"FAISS index saved: {index.ntotal} vectors")
    print(f"Index location   : {FAISS_INDEX_DIR}")
    return index, chunks


def load_faiss_index():
    """
    PURPOSE: Load existing FAISS index from disk.
    Called when the app restarts — avoids re-embedding every time.
    Returns None if no index exists yet (first run).
    """
    if not os.path.exists(INDEX_FILE):
        return None, None

    index = faiss.read_index(INDEX_FILE)
    with open(CHUNKS_FILE, "rb") as f:
        chunks = pickle.load(f)

    print(f"Loaded FAISS index: {index.ntotal} vectors")
    return index, chunks


if __name__ == "__main__":
    from ingestor import ingest_document

    # ── Test with a real file if provided, otherwise skip ────────────────────
    test_file = r"D:\LLM Movie Casting\sample.pdf"

    if not os.path.exists(test_file):
        print(f"No test file found at: {test_file}")
        print("Skipping test — embedder.py is ready to use from the main app.")
        print("To test manually, place a PDF at the path above and re-run.")
    else:
        chunks        = ingest_document(test_file)
        index, chunks = build_faiss_index(chunks)
        print("Index built successfully!")