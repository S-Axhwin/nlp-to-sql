# nlp-to-sql

> **Production-Ready NLP-to-SQL Architecture for AI Agents**

A 9-layer, enterprise-grade pipeline that converts natural language questions into safe, validated, and optimized SQL queries — ready to drop into any AI agent.

Based on the architecture from: [Production-Ready NLP-to-SQL Architecture for Your AI Agents](https://medium.com/ideaboxai/production-ready-nlp-to-sql-architecture-for-your-ai-agents-697d00499f8d)

---

## 🏗️ Architecture

```
[User Query]
     ↓
[1. Query Preprocessor]     ← normalization, intent detection
     ↓
[2. Schema Registry]        ← multi-DB schema + metadata management
     ↓
[3. Context Builder]        ← semantic retrieval of relevant tables (embeddings)
     ↓
[4. LLM SQL Generator]      ← focused prompt + model call
     ↓
[5. SQL Validator]          ← syntax + safety check (blocks DML/DDL)
     ↓
[6. Semantic Query Cache]   ← cosine-similarity based caching
     ↓
[7. Execution Engine]       ← runs SQL with timeout + error handling
     ↓
[8. Result Formatter]       ← formats output for agent/user
     ↓
[9. Audit Logger]           ← JSONL audit trail for compliance
```

Each layer is independently usable and testable.

---

## 🚀 Features

| Feature | Description |
|---|---|
| **Multi-DB support** | Register and query multiple databases from one pipeline |
| **Semantic schema retrieval** | Embeddings-based table selection — only relevant schema sent to LLM |
| **SQL safety validator** | Blocks INSERT, UPDATE, DELETE, DROP, SELECT *, multi-statement injection |
| **Semantic cache** | Cosine-similarity cache — "total revenue" and "sum of revenue" hit the same cache entry |
| **Dialect-aware generation** | PostgreSQL, MySQL, BigQuery, SQLite and any OpenAI-compatible model |
| **Graceful error handling** | Every layer fails gracefully with structured error responses |
| **Audit logging** | JSONL audit trail with event IDs, timestamps, user IDs, SQL, latency |
| **Fully typed** | Python dataclasses throughout — IDE-friendly |

---

## 📦 Installation

```bash
pip install nlp-to-sql
```

Or from source:

```bash
git clone https://github.com/ashwin-sathiya/nlp-to-sql.git
cd nlp-to-sql
pip install -e ".[dev]"
```

### Dependencies

| Package | Purpose |
|---|---|
| `openai` | LLM SQL generation |
| `sentence-transformers` | Embedding model for context builder + cache |
| `scikit-learn` | Cosine similarity computation |
| `sqlalchemy` | Database-agnostic SQL execution |
| `sqlparse` | SQL syntax validation |

---

## ⚡ Quick Start

```python
from nlp_to_sql import NLPToSQLPipeline, SchemaRegistry, DatabaseMeta, TableMeta, ColumnMeta

# 1. Define your schema
registry = SchemaRegistry()
registry.register(DatabaseMeta(
    db_id="sales_db",
    db_type="postgres",
    description="Sales and CRM database",
    tables={
        "customers": TableMeta(
            name="customers",
            description="Customer records",
            columns=[
                ColumnMeta("id", "int", is_primary_key=True),
                ColumnMeta("name", "varchar", description="Full name"),
                ColumnMeta("region", "varchar", description="Sales region"),
            ],
        ),
        "orders": TableMeta(
            name="orders",
            description="Order transactions",
            columns=[
                ColumnMeta("id", "int", is_primary_key=True),
                ColumnMeta("customer_id", "int", foreign_key="customers.id"),
                ColumnMeta("amount", "decimal"),
                ColumnMeta("status", "varchar"),
            ],
        ),
    },
    connection_string="postgresql://user:pass@localhost/sales_db",
))

# 2. Initialize pipeline
pipeline = NLPToSQLPipeline(
    db_id="sales_db",
    connection_string="postgresql://user:pass@localhost/sales_db",
    schema_registry=registry,
)

# 3. Query in natural language
result = pipeline.run("Show me total orders by region", user_id="user_42")
print(result)
```

---

## 🔍 Layer-by-Layer Guide

### Layer 1: Query Preprocessor

Normalizes raw user input before anything else touches it.

```python
from nlp_to_sql.layers.preprocessor import QueryPreprocessor

preprocessor = QueryPreprocessor()
result = preprocessor.preprocess("Show Me TOTAL Orders By Region!!!")
# {
#   'original': 'Show Me TOTAL Orders By Region!!!',
#   'cleaned': 'show me total orders by region',
#   'intent': ['aggregate', 'sort'],
#   'entities': {}
# }
```

Detected intents: `aggregate`, `filter`, `sort`, `join`

---

### Layer 2: Schema Registry

Central metadata store for all databases.

```python
from nlp_to_sql.layers.schema_registry import SchemaRegistry, DatabaseMeta, TableMeta, ColumnMeta

registry = SchemaRegistry()
registry.register(DatabaseMeta(...))

# Search across all registered databases
tables = registry.search_tables("customer")
```

---

### Layer 3: Context Builder

Semantically retrieves the most relevant tables for a query using sentence embeddings. Prevents token waste by not sending all schemas to the LLM.

```python
from nlp_to_sql.layers.context_builder import ContextBuilder

builder = ContextBuilder(registry, top_k=5)
context = builder.build_context("total revenue by country", "sales_db")
# Returns formatted schema string with only relevant tables
```

Call `builder.rebuild_index()` when schemas change dynamically.

---

### Layer 4: LLM SQL Generator

Calls the LLM with a focused schema context. Works with any OpenAI-compatible API.

```python
from nlp_to_sql.layers.sql_generator import SQLGenerator

# OpenAI
generator = SQLGenerator(model="gpt-4o")

# Local Ollama
generator = SQLGenerator(model="llama3", base_url="http://localhost:11434/v1")

# Azure OpenAI
generator = SQLGenerator(model="gpt-4", base_url="https://your-endpoint.openai.azure.com/")

sql = generator.generate(query="total revenue", context=context, dialect="PostgreSQL")
```

---

### Layer 5: SQL Validator

Blocks dangerous SQL before it reaches the database.

```python
from nlp_to_sql.layers.sql_validator import SQLValidator

validator = SQLValidator()
result = validator.validate("DROP TABLE users")
# {'valid': False, 'issues': ['Forbidden keyword detected: DROP']}

result = validator.validate("SELECT name, email FROM users WHERE active = true")
# {'valid': True, 'issues': []}
```

Blocked: `INSERT`, `UPDATE`, `DELETE`, `DROP`, `TRUNCATE`, `ALTER`, `EXEC`, `CREATE`, `MERGE`, `SELECT *`, multi-statement injection.

---

### Layer 6: Semantic Query Cache

Caches results using cosine similarity — semantically equivalent queries hit the cache.

```python
from nlp_to_sql.layers.query_cache import SemanticQueryCache

cache = SemanticQueryCache(similarity_threshold=0.92)
cache.set("total revenue this month", "Revenue: $142,500")

# Hits cache — semantically similar
result = cache.get("what is this month's total revenue")
# "Revenue: $142,500"
```

In production, back with **Redis + Qdrant/Weaviate** for persistence and TTL support.

---

### Layer 7: Execution Engine

Runs SQL with timeout protection and structured error handling.

```python
from nlp_to_sql.layers.execution_engine import ExecutionEngine

engine = ExecutionEngine("postgresql://user:pass@localhost/db", default_timeout=30)
result = engine.execute("SELECT name FROM customers LIMIT 10")
# {
#   'success': True,
#   'columns': ['name'],
#   'rows': [{'name': 'Alice'}, ...],
#   'row_count': 10,
#   'error': None
# }
```

---

### Layer 8: Result Formatter

Converts raw results into user-friendly output.

```python
from nlp_to_sql.layers.result_formatter import ResultFormatter

formatter = ResultFormatter(max_display_rows=20)
output = formatter.format(result, intent=["aggregate"])

# Or get structured JSON for agent consumption
json_result = formatter.format_as_json(result)
```

---

### Layer 9: Audit Logger

Append-only JSONL audit trail for compliance (GDPR, SOC2).

```python
from nlp_to_sql.layers.audit_logger import AuditLogger

auditor = AuditLogger(log_file="logs/audit.jsonl")
auditor.log(
    user_id="user_42",
    query="total orders last month",
    sql="SELECT COUNT(*) FROM orders WHERE ...",
    result=execution_result,
    metadata={"db_id": "sales_db", "latency_ms": 230}
)

# Read recent entries
recent = auditor.read_recent(n=10)
```

---

## 🛡️ Security

- **SQL injection via LLM**: The validator is your last line of defense. Never skip it.
- **Row-level security**: Extend `ExecutionEngine.execute()` to append `AND user_id = :user_id` before execution.
- **Secrets management**: Never hardcode connection strings. Use environment variables or a secrets vault.
- **Rate limiting**: Add a rate limiter around `SQLGenerator.generate()` — per user, per minute.
- **Query timeouts**: Always set `ExecutionEngine(default_timeout=...)` — a runaway query can block your whole service.

---

## 📈 Scaling in Production

- **Cache warming**: Call `cache.warm(common_queries)` at startup
- **Read replicas**: Route all SELECTs to replicas to protect your primary DB
- **Schema versioning**: Call `context_builder.rebuild_index()` on schema change events
- **Model fallbacks**: Catch `openai.APIError` and fall back to a lighter model
- **Multi-tenancy**: Instantiate one `SchemaRegistry` per tenant — never share schemas across customers
- **Vector DB cache**: Replace `SemanticQueryCache` in-memory store with Qdrant/Weaviate + Redis for TTL and persistence

---

## 🧪 Running Tests

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run all tests
pytest

# With coverage
pytest --cov=nlp_to_sql --cov-report=term-missing
```

---

## 📁 Project Structure

```
nlp-to-sql/
├── nlp_to_sql/
│   ├── __init__.py             # Public API
│   ├── pipeline.py             # NLPToSQLPipeline orchestrator
│   └── layers/
│       ├── __init__.py
│       ├── preprocessor.py     # Layer 1: Query Preprocessor
│       ├── schema_registry.py  # Layer 2: Schema Registry
│       ├── context_builder.py  # Layer 3: Context Builder
│       ├── sql_generator.py    # Layer 4: LLM SQL Generator
│       ├── sql_validator.py    # Layer 5: SQL Validator
│       ├── query_cache.py      # Layer 6: Semantic Query Cache
│       ├── execution_engine.py # Layer 7: Execution Engine
│       ├── result_formatter.py # Layer 8: Result Formatter
│       └── audit_logger.py     # Layer 9: Audit Logger
├── tests/
│   ├── test_preprocessor.py
│   ├── test_schema_registry.py
│   ├── test_sql_validator.py
│   └── test_audit_logger.py
├── examples/
│   ├── full_pipeline_demo.py   # End-to-end SQLite demo
│   └── no_llm_example.py       # Validator + Execution only
├── docs/
│   └── architecture.md         # Deep-dive architecture notes
├── pyproject.toml
├── .env.example
├── .gitignore
└── README.md
```

---

## 🗺️ Roadmap

- [ ] Feedback loop: learn from user corrections to improve SQL generation
- [ ] SQL explanation layer: explain generated SQL to non-technical users
- [ ] Multi-step queries: decompose complex questions into sub-queries
- [ ] Redis + vector DB cache backend
- [ ] CLI tool for one-shot queries
- [ ] FastAPI wrapper for REST API deployment
- [ ] Support for LangChain / LlamaIndex agent tool wrapping

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🙏 Credits

Architecture based on the article by [Ideabox / IdeaboxAI](https://medium.com/ideaboxai/production-ready-nlp-to-sql-architecture-for-your-ai-agents-697d00499f8d).
