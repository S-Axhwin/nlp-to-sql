"""
NLP-to-SQL Pipeline

Orchestrates all 9 layers into a single, production-ready pipeline.
"""

import logging
import time
from typing import Any, Dict, Optional

from .layers.preprocessor import QueryPreprocessor
from .layers.schema_registry import SchemaRegistry
from .layers.context_builder import ContextBuilder
from .layers.sql_generator import SQLGenerator
from .layers.sql_validator import SQLValidator
from .layers.query_cache import SemanticQueryCache
from .layers.execution_engine import ExecutionEngine
from .layers.result_formatter import ResultFormatter
from .layers.audit_logger import AuditLogger


logger = logging.getLogger(__name__)


class NLPToSQLPipeline:
    """
    Production-ready NLP-to-SQL pipeline.

    Orchestrates 9 layers:
        1. Query Preprocessor  — normalize, detect intent
        2. Semantic Cache      — check for cached result first
        3. Context Builder     — retrieve relevant schema via embeddings
        4. LLM SQL Generator   — call LLM with focused prompt
        5. SQL Validator       — safety + syntax check
        6. Execution Engine    — run SQL with timeout
        7. Result Formatter    — format for user/agent
        8. Cache Writer        — store result in semantic cache
        9. Audit Logger        — append to audit log

    Args:
        db_id: The database identifier to query against.
        connection_string: SQLAlchemy-compatible DB connection URL.
        schema_registry: Pre-populated SchemaRegistry instance.
        llm_model: LLM model to use for SQL generation.
        sql_dialect: SQL dialect to generate (e.g., "PostgreSQL", "MySQL").
        audit_log_file: Path to the audit JSONL log file.
        cache_threshold: Semantic similarity threshold for cache hits.
        query_timeout: Max seconds for SQL execution.
        openai_api_key: OpenAI API key (defaults to OPENAI_API_KEY env var).
        openai_base_url: Optional custom OpenAI-compatible API base URL.

    Example:
        >>> registry = SchemaRegistry()
        >>> registry.register(DatabaseMeta(...))
        >>> pipeline = NLPToSQLPipeline(
        ...     db_id="sales_db",
        ...     connection_string="postgresql://user:pass@localhost/sales",
        ...     schema_registry=registry,
        ... )
        >>> result = pipeline.run("Show me top 5 customers by revenue", user_id="u_42")
        >>> print(result)
    """

    def __init__(
        self,
        db_id: str,
        connection_string: str,
        schema_registry: SchemaRegistry,
        llm_model: str = "gpt-4o",
        sql_dialect: str = "PostgreSQL",
        audit_log_file: str = "logs/audit_log.jsonl",
        cache_threshold: float = 0.92,
        query_timeout: int = 30,
        openai_api_key: Optional[str] = None,
        openai_base_url: Optional[str] = None,
    ):
        self.db_id = db_id
        self.sql_dialect = sql_dialect

        self.preprocessor = QueryPreprocessor()
        self.context_builder = ContextBuilder(schema_registry)
        self.generator = SQLGenerator(
            model=llm_model,
            api_key=openai_api_key,
            base_url=openai_base_url,
        )
        self.validator = SQLValidator()
        self.cache = SemanticQueryCache(similarity_threshold=cache_threshold)
        self.engine = ExecutionEngine(connection_string, default_timeout=query_timeout)
        self.formatter = ResultFormatter()
        self.auditor = AuditLogger(log_file=audit_log_file)

    def run(
        self,
        user_query: str,
        user_id: str = "anonymous",
        return_sql: bool = False,
    ) -> Any:
        """
        Run the full NLP-to-SQL pipeline for a user query.

        Args:
            user_query: Raw natural language question from the user.
            user_id: Identifier of the requesting user (for audit logging).
            return_sql: If True, returns a dict with both the SQL and formatted result.

        Returns:
            Formatted result string by default.
            If return_sql=True, returns dict with keys: 'result', 'sql', 'intent'.
        """
        start_time = time.time()
        sql = ""

        try:
            # Layer 1: Preprocess
            processed = self.preprocessor.preprocess(user_query)
            logger.debug("Preprocessed query: %s | Intent: %s", processed["cleaned"], processed["intent"])

            # Layer 2: Check cache
            cached = self.cache.get(processed["cleaned"])
            if cached is not None:
                logger.info("Cache hit for query: %s", processed["cleaned"])
                if return_sql:
                    return {"result": cached, "sql": "[CACHED]", "intent": processed["intent"]}
                return cached

            # Layer 3: Build context
            context = self.context_builder.build_context(processed["cleaned"], self.db_id)
            if not context:
                return "❌ No relevant tables found for your query. Please check the database ID or rephrase your question."

            # Layer 4: Generate SQL
            sql = self.generator.generate(processed["cleaned"], context, self.sql_dialect)
            logger.info("Generated SQL: %s", sql)

            # Layer 5: Validate SQL
            validation = self.validator.validate(sql)
            if not validation["valid"]:
                issues = ", ".join(validation["issues"])
                logger.warning("SQL validation failed: %s", issues)
                return f"❌ Generated SQL failed safety check: {issues}"

            sql = self.validator.sanitize(sql)

            # Layer 6: Execute
            result = self.engine.execute(sql)

            # Layer 7: Format
            response = self.formatter.format(result, processed["intent"])

            # Layer 8: Cache
            if result["success"]:
                self.cache.set(processed["cleaned"], response)

            # Layer 9: Audit
            latency_ms = int((time.time() - start_time) * 1000)
            self.auditor.log(
                user_id=user_id,
                query=user_query,
                sql=sql,
                result=result,
                metadata={
                    "db_id": self.db_id,
                    "intent": processed["intent"],
                    "latency_ms": latency_ms,
                    "cache_hit": False,
                },
            )

            if return_sql:
                return {"result": response, "sql": sql, "intent": processed["intent"]}
            return response

        except Exception as e:
            logger.error("Pipeline error: %s", e, exc_info=True)
            # Still audit on failure
            self.auditor.log(
                user_id=user_id,
                query=user_query,
                sql=sql,
                result={"success": False, "row_count": 0, "error": str(e)},
                metadata={"db_id": self.db_id},
            )
            return f"❌ Pipeline error: {str(e)}"
