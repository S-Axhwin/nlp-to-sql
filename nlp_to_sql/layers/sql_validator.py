"""
Layer 5: SQL Validator

Validates generated SQL for safety and correctness before execution.
Acts as the last line of defense against SQL injection via LLM hallucination.
"""

import re
from typing import Optional

try:
    import sqlparse
    SQLPARSE_AVAILABLE = True
except ImportError:
    SQLPARSE_AVAILABLE = False


class SQLValidator:
    """
    Validates SQL queries for safety and syntactic correctness.

    Checks performed:
    1. **Forbidden keywords**: Blocks DML/DDL (INSERT, UPDATE, DELETE, DROP, etc.)
    2. **SELECT * detection**: Flags queries using wildcard selects
    3. **Syntax validation**: Uses sqlparse to ensure the SQL is parseable
    4. **Semicolon injection**: Blocks multiple statements in one query

    Example:
        >>> validator = SQLValidator()
        >>> result = validator.validate("SELECT name FROM users WHERE id = 1")
        >>> result['valid']
        True

        >>> result = validator.validate("DROP TABLE users")
        >>> result['valid']
        False
        >>> result['issues']
        ['Forbidden keyword detected: DROP']
    """

    FORBIDDEN_KEYWORDS = [
        "INSERT",
        "UPDATE",
        "DELETE",
        "DROP",
        "TRUNCATE",
        "ALTER",
        "EXEC",
        "EXECUTE",
        "CREATE",
        "REPLACE",
        "MERGE",
        "CALL",
    ]

    def __init__(self, allow_select_star: bool = False):
        """
        Args:
            allow_select_star: If True, SELECT * is allowed. Default False.
        """
        self.allow_select_star = allow_select_star

    def validate(self, sql: str) -> dict:
        """
        Validate a SQL query.

        Args:
            sql: The SQL string to validate.

        Returns:
            dict with:
                - valid (bool): True if no issues found.
                - issues (list[str]): List of validation failure messages.
        """
        issues = []
        sql_upper = sql.upper()

        # 1. Forbidden keyword check
        for keyword in self.FORBIDDEN_KEYWORDS:
            if re.search(rf"\b{keyword}\b", sql_upper):
                issues.append(f"Forbidden keyword detected: {keyword}")

        # 2. SELECT * check
        if not self.allow_select_star and re.search(r"SELECT\s+\*", sql_upper):
            issues.append("SELECT * is not allowed — specify columns explicitly")

        # 3. Multi-statement injection check (semicolon in middle of query)
        stripped = sql.strip().rstrip(";")
        if ";" in stripped:
            issues.append("Multiple statements detected — only single queries are allowed")

        # 4. Syntax check via sqlparse (if available)
        if SQLPARSE_AVAILABLE:
            try:
                parsed = sqlparse.parse(sql)
                if not parsed or not parsed[0].tokens:
                    issues.append("SQL could not be parsed — invalid syntax")
            except Exception as e:
                issues.append(f"Parse error: {str(e)}")
        
        # 5. Ensure query starts with SELECT
        first_word = sql_upper.strip().split()[0] if sql_upper.strip() else ""
        if first_word not in ("SELECT", "WITH", "EXPLAIN"):
            issues.append(f"Query must start with SELECT, WITH, or EXPLAIN — got: {first_word}")

        return {
            "valid": len(issues) == 0,
            "issues": issues,
        }

    def sanitize(self, sql: str) -> str:
        """
        Remove trailing semicolons and normalize whitespace.

        Args:
            sql: Raw SQL string.

        Returns:
            Sanitized SQL string.
        """
        return sql.strip().rstrip(";").strip()
