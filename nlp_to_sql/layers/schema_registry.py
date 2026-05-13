"""
Layer 2: Schema Registry

Centralized metadata store for all databases, tables, and columns.
Supports multi-database environments and keyword-based table search.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class ColumnMeta:
    """
    Metadata for a single database column.

    Attributes:
        name: Column name (e.g., "customer_id").
        data_type: SQL data type (e.g., "int", "varchar", "timestamp").
        description: Human-readable description for context building.
        is_nullable: Whether the column can contain NULL values.
        is_primary_key: Whether this column is a primary key.
        foreign_key: Foreign key reference in "table.column" format,
                     e.g. "orders.customer_id".
    """

    name: str
    data_type: str
    description: str = ""
    is_nullable: bool = True
    is_primary_key: bool = False
    foreign_key: Optional[str] = None


@dataclass
class TableMeta:
    """
    Metadata for a single database table.

    Attributes:
        name: Table name.
        description: Human-readable description for context building and semantic search.
        columns: List of ColumnMeta for every column in this table.
        row_count_estimate: Approximate row count (used for cost-based decisions).
        tags: Arbitrary tags for categorizing tables (e.g., ["finance", "reporting"]).
    """

    name: str
    description: str
    columns: List[ColumnMeta]
    row_count_estimate: Optional[int] = None
    tags: List[str] = field(default_factory=list)


@dataclass
class DatabaseMeta:
    """
    Metadata for a complete database.

    Attributes:
        db_id: Unique identifier for this database (e.g., "sales_db").
        db_type: Database engine (e.g., "postgres", "mysql", "bigquery").
        description: Human-readable description of what this database contains.
        tables: Mapping of table name → TableMeta.
        connection_string: SQLAlchemy-compatible connection URI.
                           Use environment variables for secrets in production.
    """

    db_id: str
    db_type: str
    description: str
    tables: Dict[str, TableMeta]
    connection_string: str


class SchemaRegistry:
    """
    Central registry for all database schemas in the system.

    The schema registry is the backbone of context building. It allows the
    pipeline to look up which databases and tables exist, without passing
    all schemas blindly to the LLM.

    Usage:
        >>> registry = SchemaRegistry()
        >>> registry.register(DatabaseMeta(...))
        >>> db = registry.get_db("sales_db")
        >>> tables = registry.search_tables("customer")
    """

    def __init__(self):
        self._registry: Dict[str, DatabaseMeta] = {}

    def register(self, db_meta: DatabaseMeta) -> None:
        """
        Register a database's metadata.

        Args:
            db_meta: DatabaseMeta object describing the database.
        """
        self._registry[db_meta.db_id] = db_meta

    def get_db(self, db_id: str) -> Optional[DatabaseMeta]:
        """
        Retrieve metadata for a specific database.

        Args:
            db_id: The unique identifier of the database.

        Returns:
            DatabaseMeta if found, None otherwise.
        """
        return self._registry.get(db_id)

    def list_databases(self) -> List[str]:
        """Return a list of all registered database IDs."""
        return list(self._registry.keys())

    def search_tables(self, keyword: str) -> List[TableMeta]:
        """
        Search for tables matching a keyword across all registered databases.

        Matches against both table name and description (case-insensitive).

        Args:
            keyword: Search term to match.

        Returns:
            List of matching TableMeta objects.
        """
        results = []
        for db in self._registry.values():
            for table in db.tables.values():
                if keyword.lower() in table.name.lower() or keyword.lower() in table.description.lower():
                    results.append(table)
        return results
