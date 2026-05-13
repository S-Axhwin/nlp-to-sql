"""
Layer 7: Execution Engine

Executes validated SQL against the target database with timeout support
and graceful error handling.

Uses SQLAlchemy for broad database compatibility (PostgreSQL, MySQL, SQLite, etc.)
"""

import logging
from typing import Any, Dict, List, Optional

try:
    import sqlalchemy
    from sqlalchemy import text
    SQLALCHEMY_AVAILABLE = True
except ImportError:
    SQLALCHEMY_AVAILABLE = False


logger = logging.getLogger(__name__)


class ExecutionEngine:
    """
    Executes SQL queries against a database via SQLAlchemy.

    Features:
    - Timeout support to prevent runaway queries
    - Structured result format (columns + rows as dicts)
    - Graceful error handling — never raises, always returns a result dict

    Args:
        connection_string: SQLAlchemy-compatible database URL.
                           Examples:
                           - "postgresql://user:pass@localhost/mydb"
                           - "mysql+pymysql://user:pass@host/db"
                           - "sqlite:///local.db"
        default_timeout: Default query timeout in seconds.
        max_rows: Maximum number of rows to return per query.

    Example:
        >>> engine = ExecutionEngine("sqlite:///sales.db")
        >>> result = engine.execute("SELECT name FROM customers LIMIT 5")
        >>> result['success']
        True
        >>> result['rows']
        [{'name': 'Alice'}, {'name': 'Bob'}, ...]
    """

    def __init__(
        self,
        connection_string: str,
        default_timeout: int = 30,
        max_rows: int = 1000,
    ):
        if not SQLALCHEMY_AVAILABLE:
            raise ImportError(
                "sqlalchemy is required. Install with: pip install sqlalchemy"
            )
        self.connection_string = connection_string
        self.default_timeout = default_timeout
        self.max_rows = max_rows
        self._engine = sqlalchemy.create_engine(connection_string)

    def execute(self, sql: str, timeout: Optional[int] = None) -> Dict[str, Any]:
        """
        Execute a SQL query and return structured results.

        Args:
            sql: Validated SQL query string.
            timeout: Query timeout in seconds. Uses default_timeout if not provided.

        Returns:
            dict with:
                - success (bool): Whether the query succeeded.
                - columns (list[str]): Column names.
                - rows (list[dict]): Result rows as dicts.
                - row_count (int): Total rows returned.
                - error (str|None): Error message if success=False.
        """
        timeout = timeout or self.default_timeout

        try:
            with self._engine.connect() as conn:
                result = conn.execute(
                    text(sql).execution_options(timeout=timeout)
                )
                rows = result.fetchmany(self.max_rows)
                columns = list(result.keys())

                return {
                    "success": True,
                    "columns": columns,
                    "rows": [dict(zip(columns, row)) for row in rows],
                    "row_count": len(rows),
                    "error": None,
                    "truncated": result.rowcount > self.max_rows
                    if result.rowcount >= 0
                    else False,
                }

        except sqlalchemy.exc.TimeoutError:
            logger.error("Query timed out after %ds: %s", timeout, sql[:200])
            return self._error_result("Query timed out — try a more specific query")

        except sqlalchemy.exc.OperationalError as e:
            logger.error("Operational error: %s", e)
            return self._error_result(f"Database error: {str(e)}")

        except Exception as e:
            logger.error("Unexpected error executing SQL: %s", e)
            return self._error_result(str(e))

    def test_connection(self) -> bool:
        """
        Test if the database connection is healthy.

        Returns:
            True if connected, False otherwise.
        """
        try:
            with self._engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

    @staticmethod
    def _error_result(message: str) -> Dict[str, Any]:
        return {
            "success": False,
            "columns": [],
            "rows": [],
            "row_count": 0,
            "error": message,
            "truncated": False,
        }
