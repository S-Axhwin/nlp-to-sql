# Architecture Deep-Dive

This document covers design decisions and extension points for each layer of the NLP-to-SQL pipeline.

## Why 9 Layers?

Each layer has a **single responsibility** and can be:
- Tested in isolation
- Swapped for a different implementation
- Bypassed for specific use cases (e.g., skip the LLM if you already have SQL)

---

## Layer Design Decisions

### Layer 1: Query Preprocessor
- Intent detection uses regex, not LLM — fast and deterministic
- Entity extraction is left as a placeholder — plug in spaCy, Flair, or an LLM-based extractor
- All downstream layers work on `cleaned` (lowercased, normalized) query

### Layer 2: Schema Registry
- Uses dataclasses for a lightweight, IDE-friendly schema definition
- `foreign_key` is a string reference (e.g., `"orders.customer_id"`) not an ORM relation
- Extend `ColumnMeta` with `sample_values: List[str]` for few-shot prompting

### Layer 3: Context Builder
- Pre-computes embeddings at init — O(1) at query time
- Call `rebuild_index()` on schema change events (webhook, Pub/Sub, etc.)
- `top_k=5` is a good default — increase for complex schemas, decrease for token savings
- The embedding text concatenates table + column names + descriptions for rich semantic matching

### Layer 4: LLM SQL Generator
- `temperature=0.1` for near-deterministic output
- System prompt enforces: no SELECT *, no DML, column aliases, JOINs
- Strips markdown code fences if model disobeys the "raw SQL only" instruction
- Supports any OpenAI-compatible API via `base_url`

### Layer 5: SQL Validator
- Runs BEFORE execution — never trust LLM output
- `EXPLAIN`/`WITH` statements are allowed as safe alternatives to raw SELECT
- Extend with a database-specific EXPLAIN dry-run for deeper validation

### Layer 6: Semantic Query Cache
- `similarity_threshold=0.92` balances precision vs. cache hit rate
- In-memory FIFO eviction — replace with Redis + vector DB for production
- `warm()` method for pre-caching common queries at startup

### Layer 7: Execution Engine
- Uses `fetchmany(max_rows)` to prevent OOM on huge result sets
- `truncated` flag in result tells the formatter to show a warning
- Extend with connection pooling (`pool_size`, `max_overflow`) for high-traffic scenarios

### Layer 8: Result Formatter
- Aggregate single-value results get a clean one-liner response
- Tabular results use pipe-separated markdown (compatible with most chat UIs)
- `format_as_json()` for machine-readable output when consumed by another agent

### Layer 9: Audit Logger
- JSONL format for easy streaming to SIEM tools
- Every entry has a unique `event_id` (UUID4) for deduplication
- Extend with HMAC signing for tamper detection

---

## Production Checklist

- [ ] Set `OPENAI_API_KEY` via secrets manager (not .env file)
- [ ] Use read replicas for `ExecutionEngine` connection string
- [ ] Back `SemanticQueryCache` with Redis + Qdrant
- [ ] Add rate limiting around `SQLGenerator.generate()`
- [ ] Ship `audit_log.jsonl` to a SIEM or data warehouse
- [ ] Set up schema change events → `context_builder.rebuild_index()`
- [ ] Configure `ExecutionEngine(default_timeout=30)` per your SLA
- [ ] Add row-level security in `ExecutionEngine.execute()`
- [ ] Monitor cache hit rate and adjust `similarity_threshold` accordingly

---

## Extension: Multi-Tenant Setup

```python
# One registry per tenant
registries = {
    "tenant_a": SchemaRegistry(),
    "tenant_b": SchemaRegistry(),
}

# Register tenant-specific schemas
registries["tenant_a"].register(tenant_a_db_meta)
registries["tenant_b"].register(tenant_b_db_meta)

# Route by tenant at request time
def get_pipeline(tenant_id: str) -> NLPToSQLPipeline:
    return NLPToSQLPipeline(
        db_id=f"{tenant_id}_db",
        connection_string=get_connection_string(tenant_id),
        schema_registry=registries[tenant_id],
    )
```

---

## Extension: LangChain Tool Wrapping

```python
from langchain.tools import tool

@tool
def query_database(question: str) -> str:
    """Query the sales database using natural language."""
    return pipeline.run(question, user_id="agent")
```
