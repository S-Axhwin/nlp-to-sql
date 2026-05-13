"""
Layer 8: Result Formatter

Converts raw SQL execution results into user-friendly output.
Adapts formatting based on detected query intent.
"""

from typing import Any, Dict, List


class ResultFormatter:
    """
    Formats SQL execution results for display to users or AI agents.

    Formatting strategies:
    - Single aggregate value → clean "The result is: X" response
    - Tabular data → markdown-style table (with row limit notice)
    - Empty result → friendly "No results found" message
    - Error → formatted error message

    Args:
        max_display_rows: Maximum rows to include in output. Surplus gets a notice.

    Example:
        >>> formatter = ResultFormatter()
        >>> result = {
        ...     'success': True,
        ...     'columns': ['region', 'total'],
        ...     'rows': [{'region': 'North', 'total': 5000}],
        ...     'row_count': 1
        ... }
        >>> formatter.format(result, intent=['aggregate'])
        'region | total\\n--- | ---\\nNorth | 5000'
    """

    def __init__(self, max_display_rows: int = 20):
        self.max_display_rows = max_display_rows

    def format(self, result: Dict[str, Any], intent: List[str] = None) -> str:
        """
        Format a query result for human or agent consumption.

        Args:
            result: Dict from ExecutionEngine.execute().
            intent: List of detected intents from QueryPreprocessor.

        Returns:
            Formatted string representation of the result.
        """
        intent = intent or []

        if not result.get("success"):
            return f"❌ Query failed: {result.get('error', 'Unknown error')}"

        rows = result.get("rows", [])
        columns = result.get("columns", [])
        row_count = result.get("row_count", 0)

        if not rows:
            return "ℹ️ No results found for your query."

        # Single aggregate value shortcut
        if "aggregate" in intent and len(rows) == 1 and len(rows[0]) == 1:
            key, value = list(rows[0].items())[0]
            return f"**{key}**: {value}"

        # Markdown table format
        header = " | ".join(str(col) for col in columns)
        separator = " | ".join(["---"] * len(columns))
        data_rows = [
            " | ".join(str(row.get(col, "")) for col in columns)
            for row in rows[: self.max_display_rows]
        ]
        table = "\n".join([header, separator] + data_rows)

        if row_count > self.max_display_rows:
            table += f"\n\n_Showing {self.max_display_rows} of {row_count} results._"

        if result.get("truncated"):
            table += f"\n\n⚠️ _Result set was truncated. Refine your query for complete data._"

        return table

    def format_as_json(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Return the result in a structured JSON-compatible format.

        Useful when the output is consumed by another agent or API.

        Args:
            result: Dict from ExecutionEngine.execute().

        Returns:
            Clean dict with success, columns, rows, row_count, error fields.
        """
        return {
            "success": result.get("success", False),
            "columns": result.get("columns", []),
            "rows": result.get("rows", []),
            "row_count": result.get("row_count", 0),
            "error": result.get("error"),
        }
