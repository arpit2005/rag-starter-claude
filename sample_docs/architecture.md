# Architecture

The system is a 4-stage pipeline split across two scripts.

## Stage 1 — Ingest (`ingest.py`)

1. Walk a folder, read every `.md` and `.txt` file.
2. Chunk each file into ~500-token segments with 50-token overlap, using
   tiktoken's `cl100k_base` encoding.
3. Batch-embed via OpenAI `text-embedding-3-small` (1536 dimensions).
4. Bulk-insert into MongoDB Atlas with fields: `source`, `chunk_index`,
   `text`, `embedding`.

Existing chunks are deleted first — current behavior is full replace, not
incremental. For incremental ingest, store a `source_hash` and skip
unchanged documents.

## Stage 2 — Vector retrieval

The query is embedded with the same model, then sent through Atlas's
`$vectorSearch` aggregation stage. The index is named `vector_index` and
uses cosine similarity. We request `numCandidates = TOP_K * 10` and take
the top TOP_K.

## Stage 3 — BM25 retrieval

In-memory BM25 over all chunks using the `rank_bm25` library. For
collections beyond ~10K chunks, switch to MongoDB Atlas's `$search` stage
which runs Lucene server-side.

## Stage 4 — Fusion and generation

Reciprocal Rank Fusion combines the two ranked lists. Each document gets
a score of `sum(1 / (60 + rank))` across both retrievers. The fused top-K
is formatted into a numbered prompt and sent to Claude Sonnet 4.

The system prompt enforces citations in brackets like `[1]` after every
factual claim. Claude is instructed to refuse rather than guess if the
sources lack the answer.

## Why this exact stack

- **MongoDB Atlas Vector Search** has a free tier and supports filters
  natively. Pinecone needs a paid plan; Weaviate is heavier to operate.
- **OpenAI embeddings** are the cost leader at this quality (~$0.02 per
  million tokens for `text-embedding-3-small`).
- **Claude Sonnet 4** has the highest instruction-following rate of any
  major model — citation enforcement just works without prompt gymnastics.
- **RRF over rerankers** is a deliberate choice — RRF is zero-cost and
  works well for most queries. Rerankers (Cohere, Voyage) add latency and
  $$ for marginal recall gain at this scale.
