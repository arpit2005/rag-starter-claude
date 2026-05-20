"""
ingest.py — read a folder of .md/.txt files, chunk them, embed via OpenAI,
upsert into MongoDB Atlas. Run once before query.py.

Usage:
    python ingest.py ./sample_docs/

Replaces all existing chunks. For incremental ingest, see README "production additions".
"""

import os
import sys
from pathlib import Path

import tiktoken
from dotenv import load_dotenv
from openai import OpenAI
from pymongo import MongoClient

load_dotenv()

OPENAI_MODEL = "text-embedding-3-small"
EMBED_DIM = 1536
CHUNK_TOKENS = int(os.getenv("CHUNK_TOKENS", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP_TOKENS", "50"))


def chunk_text(text: str, max_tokens: int, overlap: int) -> list[str]:
    """Split text into ~max_tokens chunks with overlap. Token-aware via tiktoken."""
    enc = tiktoken.get_encoding("cl100k_base")
    tokens = enc.encode(text)
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + max_tokens, len(tokens))
        chunks.append(enc.decode(tokens[start:end]))
        if end == len(tokens):
            break
        start = end - overlap
    return chunks


def embed_batch(texts: list[str], client: OpenAI) -> list[list[float]]:
    """Embed a list of texts in one API call. OpenAI accepts up to 2048 inputs."""
    response = client.embeddings.create(model=OPENAI_MODEL, input=texts)
    return [d.embedding for d in response.data]


def read_folder(folder: Path) -> list[tuple[str, str]]:
    """Return list of (relative_path, content) for every .md/.txt file."""
    docs = []
    for path in folder.rglob("*"):
        if path.suffix.lower() in {".md", ".txt"} and path.is_file():
            docs.append((str(path.relative_to(folder)), path.read_text(encoding="utf-8")))
    return docs


def main(folder_arg: str) -> None:
    folder = Path(folder_arg).resolve()
    if not folder.is_dir():
        sys.exit(f"Not a directory: {folder}")

    openai_client = OpenAI()
    mongo = MongoClient(os.environ["MONGODB_URI"])
    col = mongo[os.environ.get("MONGODB_DB", "rag_starter")][
        os.environ.get("MONGODB_COLLECTION", "chunks")
    ]

    docs = read_folder(folder)
    if not docs:
        sys.exit(f"No .md or .txt files found in {folder}")

    print(f"Reading {len(docs)} docs from {folder}")
    print("Replacing existing collection...")
    col.delete_many({})

    all_chunks = []
    for source, text in docs:
        for i, chunk in enumerate(chunk_text(text, CHUNK_TOKENS, CHUNK_OVERLAP)):
            all_chunks.append({"source": source, "chunk_index": i, "text": chunk})
    print(f"Chunked into {len(all_chunks)} segments")

    # Embed in batches of 100 to stay well under rate limits
    BATCH = 100
    for i in range(0, len(all_chunks), BATCH):
        batch = all_chunks[i : i + BATCH]
        embeddings = embed_batch([c["text"] for c in batch], openai_client)
        for chunk, emb in zip(batch, embeddings):
            chunk["embedding"] = emb
        print(f"  embedded {min(i + BATCH, len(all_chunks))}/{len(all_chunks)}")

    col.insert_many(all_chunks)
    print(f"Inserted {len(all_chunks)} chunks into {col.full_name}")
    print("Done. Ensure your Atlas Vector Search index 'vector_index' is built before querying.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python ingest.py <folder>")
    main(sys.argv[1])
