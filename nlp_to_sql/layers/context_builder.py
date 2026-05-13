"""
Layer 3: Context Builder

Semantically retrieves the most relevant tables for a given query
using sentence embeddings and cosine similarity.

This prevents flooding the LLM with irrelevant schema information,
which wastes tokens and degrades SQL quality.
"""

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from .schema_registry import SchemaRegistry


class ContextBuilder:
    """
    Builds a focused schema context for the LLM SQL generator.

    Uses a sentence embedding model to index all table metadata and
    retrieve the top-k most relevant tables for any incoming query.

    Architecture:
        - At init, embeds all table names + descriptions + column descriptions
        - At query time, embeds the user query and finds closest tables
        - Returns a formatted schema context string for the LLM prompt

    Args:
        schema_registry: The SchemaRegistry instance to index.
        top_k: Number of most-relevant tables to include in context.
        model_name: Sentence transformer model to use for embeddings.

    Example:
        >>> builder = ContextBuilder(registry, top_k=3)
        >>> context = builder.build_context("total revenue by country", "sales_db")
        >>> print(context)
        Table: orders
        Description: Order transactions
        Columns: id (int), amount (decimal), ...
    """

    def __init__(
        self,
        schema_registry: SchemaRegistry,
        top_k: int = 5,
        model_name: str = "all-MiniLM-L6-v2",
    ):
        self.registry = schema_registry
        self.top_k = top_k
        self.embedder = SentenceTransformer(model_name)
        self._table_index: dict = {}
        self._build_index()

    def _build_index(self) -> None:
        """
        Pre-embed all table metadata for fast retrieval.

        Each table is represented as a combined text of its name,
        description, and all column names + descriptions.
        """
        for db_id, db in self.registry._registry.items():
            for table_name, table in db.tables.items():
                key = f"{db_id}.{table_name}"
                text = f"{table.name} {table.description} " + " ".join(
                    [f"{c.name} {c.description}" for c in table.columns]
                )
                self._table_index[key] = {
                    "text": text,
                    "embedding": self.embedder.encode(text),
                    "meta": table,
                }

    def rebuild_index(self) -> None:
        """
        Rebuild the embedding index.

        Call this when schemas are updated (e.g., new tables added,
        columns changed) to keep the context builder in sync.
        """
        self._table_index = {}
        self._build_index()

    def build_context(self, query: str, db_id: str) -> str:
        """
        Build a schema context string for the given query.

        Args:
            query: The cleaned/normalized user query.
            db_id: The database to search within.

        Returns:
            Formatted schema context string ready to embed in a prompt.
            Returns empty string if no tables are found for this db_id.
        """
        query_embedding = self.embedder.encode(query)
        scores = {}

        for key, val in self._table_index.items():
            if key.startswith(db_id):
                sim = cosine_similarity([query_embedding], [val["embedding"]])[0][0]
                scores[key] = sim

        if not scores:
            return ""

        top_tables = sorted(scores, key=scores.get, reverse=True)[: self.top_k]
        context_parts = []

        for key in top_tables:
            meta = self._table_index[key]["meta"]
            col_defs = ", ".join(
                [
                    f"{c.name} ({c.data_type})"
                    + (f" [PK]" if c.is_primary_key else "")
                    + (f" → {c.foreign_key}" if c.foreign_key else "")
                    for c in meta.columns
                ]
            )
            context_parts.append(
                f"Table: {meta.name}\n"
                f"Description: {meta.description}\n"
                f"Columns: {col_defs}"
            )

        return "\n\n".join(context_parts)
