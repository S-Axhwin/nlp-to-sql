"""
nlp-to-sql: Production-Ready NLP to SQL Pipeline

A 9-layer architecture for converting natural language queries to SQL
in enterprise-grade AI agent systems.
"""

from .pipeline import NLPToSQLPipeline
from .layers.schema_registry import SchemaRegistry, DatabaseMeta, TableMeta, ColumnMeta

__version__ = "0.1.0"
__all__ = [
    "NLPToSQLPipeline",
    "SchemaRegistry",
    "DatabaseMeta",
    "TableMeta",
    "ColumnMeta",
]
