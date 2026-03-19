"""
NEU Chatbot — RAG powered by ChromaDB + Ollama (local, free, no API key)
Usage:
    python chatbot.py                  # interactive terminal chat
    python chatbot.py --query "..."    # single question mode
    python chatbot.py --model llama3   # choose a different model
"""

import argparse
import logging

import ollama
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

# ─── Config ───────────────────────────────────────────────────────────────────

CHROMA_DIR  = "data/chroma_db"
COLLECTION  = "neu_pages"
EMBED_MODEL = "all-MiniLM-L6-v2"
TOP_K       = 5
MODEL       = "llama3.2"   # fast 2GB model already on your machine

SYSTEM_PROMPT = (
    "You are an official assistant for Northeastern University. "
    "Answer questions using ONLY the provided context excerpts from the NEU website. "
    "Be concise and helpful. Always mention the source URL at the end of your answer. "
    "If the context doesn't have enough information, say so and suggest visiting "
    "northeastern.edu or contacting the relevant office."
)

logging.basicConfig(level=logging.WARNING)

# ─── Vector DB ────────────────────────────────────────────────────────────────

def load_collection():
    embed_fn   = SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)
    client     = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_collection(name=COLLECTION, embedding_function=embed_fn)
    return collection


def retrieve(collection, query: str) -> list[dict]:
    results = collection.query(
        query_texts=[query],
        n_results=TOP_K,
        include=["documents", "metadatas", "distances"],
    )
    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        chunks.append({"text": doc, "meta": meta, "score": round(1 - dist, 3)})
    return chunks


def build_context(chunks: list[dict]) -> str:
    parts = []
    for i, c in enumerate(chunks, 1):
        title = c["meta"].get("title", "")
        url   = c["meta"].get("url", "")
        parts.append(f"[{i}] {title}\nURL: {url}\n{c['text']}")
    return "\n\n---\n\n".join(parts)

# ─── Chat ─────────────────────────────────────────────────────────────────────

def ask(collection, query: str, history: list[dict], model: str) -> tuple[str, list[dict]]:
    chunks  = retrieve(collection, query)
    context = build_context(chunks)

    # Build full message list for Ollama
    messages = (
        [{"role": "system", "content": SYSTEM_PROMPT}]
        + history
        + [{
            "role": "user",
            "content": (
                f"Context from Northeastern University website:\n\n"
                f"{context}\n\n---\n\nQuestion: {query}"
            ),
        }]
    )

    response = ollama.chat(model=model, messages=messages)
    answer   = response["message"]["content"]

    # Store clean question (without context) for history
    updated_history = history + [
        {"role": "user",      "content": query},
        {"role": "assistant", "content": answer},
    ]
    return answer, updated_history

# ─── CLI ──────────────────────────────────────────────────────────────────────

def interactive(collection, model: str) -> None:
    history: list[dict] = []
    print(f"\n╔══════════════════════════════════════════════╗")
    print(f"║   Northeastern University Chatbot            ║")
    print(f"║   Model: {model:<36}║")
    print(f"║   Type 'exit' to quit                        ║")
    print(f"╚══════════════════════════════════════════════╝\n")

    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not query:
            continue
        if query.lower() in ("exit", "quit", "bye"):
            print("Goodbye!")
            break

        print("\nNEU Bot: ", end="", flush=True)
        answer, history = ask(collection, query, history, model)
        print(answer)
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description="NEU RAG Chatbot (Ollama)")
    parser.add_argument("--query", type=str, help="Single question (non-interactive)")
    parser.add_argument("--model", type=str, default=MODEL,
                        help=f"Ollama model to use (default: {MODEL})")
    args = parser.parse_args()

    # Check Ollama is running
    try:
        ollama.list()
    except Exception:
        print("ERROR: Ollama is not running. Start it with:\n  ollama serve")
        raise SystemExit(1)

    print("Loading vector index...", end=" ", flush=True)
    try:
        collection = load_collection()
        print(f"OK ({collection.count()} chunks)")
    except Exception as e:
        print(f"\nERROR: Could not load ChromaDB — did you run embed.py first?\n{e}")
        raise SystemExit(1)

    if args.query:
        answer, _ = ask(collection, args.query, [], args.model)
        print(f"\nAnswer:\n{answer}")
    else:
        interactive(collection, args.model)


if __name__ == "__main__":
    main()
