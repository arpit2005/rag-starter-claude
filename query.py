"""
query.py — hybrid retrieve (vector + BM25), RRF fuse, answer with Claude Sonnet 4.

Usage:
    python query.py "what does this repo do?"

Citations [N] in the answer map to a numbered source list printed below.
"""

import os
import sys
from collections import defaultdict

from anthropic import Anthropic
from dotenv import load_dotenv
from openai import OpenAI
from pymongo import MongoClient
from rank_bm25 import BM25Okapi

load_dotenv()

CLAUDE_MODEL = "claude-sonnet-4-20250514"
TOP_K = int(os.getenv("TOP_K", "8"))
RRF_K = 60  # standard RRF damping constant


def embed_query(text: str, client: OpenAI) -> list[float]:
    response = client.embeddings.create(model="text-embedding-3-small", input=[text])
    return response.data[0].embedding


def vector_search(col, query_embedding: list[float], k: int) -> list[dict]:
    """MongoDB Atlas $vectorSearch. Requires 'vector_index' to exist on the collection."""
    pipeline = [
        {
            "$vectorSearch": {
                "index": "vector_index",
                "path": "embedding",
                "queryVector": query_embedding,
                "numCandidates": k * 10,
                "limit": k,
            }
        },
        {"$project": {"text": 1, "source": 1, "chunk_index": 1, "_id": 1}},
    ]
    return list(col.aggregate(pipeline))


def bm25_search(col, query: str, k: int) -> list[dict]:
    """In-memory BM25 over the full collection. For >10K chunks, switch to Atlas $search."""
    docs = list(col.find({}, {"text": 1, "source": 1, "chunk_index": 1}))
    tokenized = [d["text"].lower().split() for d in docs]
    bm25 = BM25Okapi(tokenized)
    scores = bm25.get_scores(query.lower().split())
    ranked = sorted(zip(docs, scores), key=lambda x: -x[1])[:k]
    return [d for d, _ in ranked]


def rrf_fuse(vector_hits: list[dict], bm25_hits: list[dict], k: int) -> list[dict]:
    """Reciprocal Rank Fusion. Each hit contributes 1/(RRF_K + rank). Higher = better."""
    scores = defaultdict(float)
    by_id = {}
    for rank, doc in enumerate(vector_hits):
        scores[doc["_id"]] += 1 / (RRF_K + rank + 1)
        by_id[doc["_id"]] = doc
    for rank, doc in enumerate(bm25_hits):
        scores[doc["_id"]] += 1 / (RRF_K + rank + 1)
        by_id[doc["_id"]] = doc
    ranked = sorted(scores.items(), key=lambda x: -x[1])[:k]
    return [by_id[_id] for _id, _ in ranked]


def build_prompt(question: str, chunks: list[dict]) -> str:
    """Build the user message. System prompt is separate."""
    sources_block = "\n\n".join(
        f"[{i + 1}] (source: {c['source']})\n{c['text']}" for i, c in enumerate(chunks)
    )
    return (
        f"Sources:\n\n{sources_block}\n\n"
        f"---\n\nQuestion: {question}\n\n"
        "Answer the question using ONLY the sources above. After each factual claim, "
        "cite the source number in brackets like [1] or [2][3]. If the sources do not "
        "contain enough information, say so explicitly."
    )


SYSTEM_PROMPT = """You are a precise technical assistant. Answer questions from the
provided sources only. Never invent facts not in the sources. Cite every claim with
the corresponding source number in brackets.

Be direct. No filler. No 'hope this helps'."""


def answer(question: str, chunks: list[dict], client: Anthropic) -> str:
    response = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": build_prompt(question, chunks)}],
    )
    return response.content[0].text


def main(question: str) -> None:
    openai_client = OpenAI()
    anthropic_client = Anthropic()
    mongo = MongoClient(os.environ["MONGODB_URI"])
    col = mongo[os.environ.get("MONGODB_DB", "rag_starter")][
        os.environ.get("MONGODB_COLLECTION", "chunks")
    ]

    q_embed = embed_query(question, openai_client)
    vec_hits = vector_search(col, q_embed, TOP_K)
    bm25_hits = bm25_search(col, question, TOP_K)
    fused = rrf_fuse(vec_hits, bm25_hits, TOP_K)

    if not fused:
        print("No matching chunks. Did you run ingest.py and create the Atlas index?")
        return

    response_text = answer(question, fused, anthropic_client)
    print(f"\n> {question}\n")
    print(response_text)
    print("\nSources:")
    for i, c in enumerate(fused):
        print(f"  [{i + 1}] {c['source']} (chunk {c['chunk_index']})")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit('Usage: python query.py "your question"')
    main(" ".join(sys.argv[1:]))
