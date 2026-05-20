# Project overview

This repository is a minimal RAG (Retrieval-Augmented Generation) starter stack.
It combines OpenAI embeddings, MongoDB Atlas Vector Search, and Claude Sonnet 4
for question answering with citations.

The codebase is intentionally small — under 200 lines of Python across two files.
There is no framework abstraction. You can read the entire system in 10 minutes
and modify any piece without fighting an inheritance hierarchy.

## Design goals

1. **Read in one sitting** — total LOC under 200, no helper classes.
2. **Production-shaped** — uses real services (Atlas, OpenAI, Anthropic), not toys.
3. **Hybrid retrieval by default** — vector + BM25 with RRF, not just dense retrieval.
4. **Citations enforced** — Claude system prompt requires source numbers in brackets.
5. **One-command demo** — `python query.py "..."` after a 60-second setup.

## What this is NOT

- Not a framework. No plugin system, no chains, no agents.
- Not production-ready out of the box. See README "production additions" section.
- Not a benchmark. Hybrid + RRF is a strong baseline, not state-of-the-art.
