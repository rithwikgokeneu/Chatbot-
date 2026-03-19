"""
Embed & Index
Reads data/cleaned/chunks.jsonl, embeds each chunk using
sentence-transformers, and stores them in a local ChromaDB.

Run:  python embed.py
Re-run anytime after crawl finishes to refresh the index.
"""

import json
import os
import logging
from datetime import datetime

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

# ─── Config ───────────────────────────────────────────────────────────────────

CHUNKS_FILE    = "data/cleaned/chunks.jsonl"
CHROMA_DIR     = "data/chroma_db"
COLLECTION     = "neu_pages"
EMBED_MODEL    = "all-MiniLM-L6-v2"   # fast, good quality, runs locally
BATCH_SIZE     = 128
LOG_DIR        = "logs"

# ─── Logging ──────────────────────────────────────────────────────────────────

os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(f"{LOG_DIR}/embed_{datetime.now():%Y%m%d_%H%M%S}.log"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)

# ─── Main ─────────────────────────────────────────────────────────────────────

def build_index() -> None:
    # Load chunks
    log.info(f"Loading chunks from {CHUNKS_FILE} ...")
    chunks = []
    with open(CHUNKS_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    log.info(f"Loaded {len(chunks)} chunks")

    # Connect to ChromaDB
    client     = chromadb.PersistentClient(path=CHROMA_DIR)
    embed_fn   = SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)

    # Delete existing collection to allow full re-index
    try:
        client.delete_collection(COLLECTION)
        log.info("Deleted existing collection for re-index")
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION,
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"},
    )

    # Upsert in batches
    total = len(chunks)
    for i in range(0, total, BATCH_SIZE):
        batch  = chunks[i : i + BATCH_SIZE]
        ids    = [c["chunk_id"] for c in batch]
        texts  = [c["text"]     for c in batch]
        metas  = [
            {
                "url":       c.get("url", ""),
                "title":     c.get("title", ""),
                "subdomain": c.get("subdomain", ""),
            }
            for c in batch
        ]
        collection.upsert(ids=ids, documents=texts, metadatas=metas)

        pct = min(i + BATCH_SIZE, total)
        log.info(f"  Indexed {pct}/{total} chunks")

    log.info(f"Done — {total} chunks indexed in {CHROMA_DIR}")


if __name__ == "__main__":
    build_index()
