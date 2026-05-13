"""
Layer 9: Audit Logger

Logs every query, generated SQL, and result for compliance and debugging.
JSONL format makes it easy to stream into SIEM tools, data warehouses, or audit databases.
"""

import datetime
import json
import logging
import uuid
from pathlib import Path
from typing import Any, Dict, Optional


logger = logging.getLogger(__name__)


class AuditLogger:
    """
    Append-only audit log for all NLP-to-SQL pipeline operations.

    Each log entry captures:
    - A unique event ID (UUID4)
    - Timestamp (UTC ISO 8601)
    - User identity
    - Original natural language query
    - Generated SQL
    - Execution outcome (success/failure, row count, error)
    - Arbitrary metadata (db_id, model used, latency, etc.)

    Output format: JSONL (one JSON object per line) for easy streaming/parsing.

    Production extension points:
    - Replace file write with async DB insert for high throughput
    - Add tamper detection (HMAC signatures) for SOC2/GDPR compliance
    - Ship logs to a SIEM (Splunk, Datadog, CloudWatch) via log forwarding

    Args:
        log_file: Path to the JSONL audit log file.
                  Defaults to "audit_log.jsonl" in the current directory.

    Example:
        >>> auditor = AuditLogger("logs/audit.jsonl")
        >>> auditor.log(
        ...     user_id="user_42",
        ...     query="total orders last month",
        ...     sql="SELECT COUNT(*) FROM orders WHERE ...",
        ...     result={"success": True, "row_count": 1}
        ... )
    """

    def __init__(self, log_file: str = "audit_log.jsonl"):
        self.log_file = Path(log_file)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)

    def log(
        self,
        user_id: str,
        query: str,
        sql: str,
        result: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Append an audit entry to the log file.

        Args:
            user_id: Identifier of the user who issued the query.
            query: Original natural language query.
            sql: Generated SQL that was executed (or attempted).
            result: Result dict from ExecutionEngine.execute().
            metadata: Optional extra fields (db_id, model, latency_ms, etc.).

        Returns:
            The event_id (UUID string) of the logged entry.
        """
        event_id = str(uuid.uuid4())
        entry = {
            "event_id": event_id,
            "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
            "user_id": user_id,
            "natural_language_query": query,
            "generated_sql": sql,
            "success": result.get("success", False),
            "row_count": result.get("row_count", 0),
            "error": result.get("error"),
            "metadata": metadata or {},
        }

        try:
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        except IOError as e:
            logger.error("Failed to write audit log entry: %s", e)

        return event_id

    def read_recent(self, n: int = 10) -> list:
        """
        Read the N most recent audit log entries.

        Args:
            n: Number of entries to return.

        Returns:
            List of parsed log entry dicts (most recent last).
        """
        if not self.log_file.exists():
            return []

        lines = self.log_file.read_text(encoding="utf-8").strip().splitlines()
        recent = lines[-n:] if len(lines) > n else lines
        entries = []
        for line in recent:
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return entries
