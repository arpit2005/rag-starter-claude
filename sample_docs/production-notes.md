# Production hardening notes

This starter intentionally skips production concerns to stay readable. Here's
what to add before shipping it to real users.

## Incremental ingest

Currently `ingest.py` does a full replace. To skip unchanged files:

1. Compute a hash of each source file (SHA-256 of contents).
2. Store it on each chunk as `source_hash`.
3. On re-ingest, query existing distinct hashes per source. Skip if unchanged.

This turns a 5-minute ingest into a sub-second no-op when nothing changed.

## Tenant isolation

The current schema has no tenant ID, so all chunks live in one bucket. For
multi-tenant deployments:

1. Add `tenant_id` field to every chunk on insert.
2. Add `tenant_id` as a `filter` field in the Atlas vector index definition.
3. Pass `filter: {tenant_id: <id>}` in every `$vectorSearch` query.

## Reranker

After RRF, add a Cohere `rerank-3` or Voyage `voyage-rerank-2` pass on the
top-20, take top-5 final. Typical recall@5 jumps from ~75% to ~90%.

## Prompt caching

Anthropic's prompt caching cuts cost ~90% on stable system prompts. Wrap the
SYSTEM_PROMPT block with a `cache_control: {type: "ephemeral"}` marker.
Cache hits cost ~10% of fresh tokens. Worth it once you cross ~100 queries/day.

## Eval harness

Add RAGAS for offline metrics: faithfulness (does the answer follow from
sources?), answer relevance, context precision, context recall. Build a
golden set of ~50 question-answer pairs per use case and run nightly.

## Observability

Wire Langfuse or Helicone to capture every call's latency, cost, prompt,
and output. Critical for debugging hallucinations or regression after a
prompt change.
