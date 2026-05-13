"""
Layer 6: Semantic Query Cache

Caches query results using semantic similarity rather than exact string matching.
"Show me total revenue" and "What is the total revenue?" will return the same cached result.

In production: back this with Redis + a vector DB (Qdrant, Weaviate, Pinecone).
"""

from typing import Any, List, Optional, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


class SemanticQueryCache:
    """
    An in-memory semantic cache for NLP-to-SQL query results.

    Instead of exact string matching, uses cosine similarity on sentence
    embeddings to find semantically equivalent cached queries.

    Args:
        similarity_threshold: Minimum cosine similarity to consider a cache hit.
                              0.92 is a good starting point — lower = more aggressive caching.
        model_name: Sentence transformer model to use.
        max_size: Maximum number of entries to store (LRU eviction when exceeded).

    Example:
        >>> cache = SemanticQueryCache(similarity_threshold=0.92)
        >>> cache.set("total orders by region", "Region A: 100, Region B: 200")
        >>> result = cache.get("how many orders per region")
        >>> result  # Returns cached result if similarity >= 0.92
        'Region A: 100, Region B: 200'
    """

    def __init__(
        self,
        similarity_threshold: float = 0.92,
        model_name: str = "all-MiniLM-L6-v2",
        max_size: int = 1000,
    ):
        self.embedder = SentenceTransformer(model_name)
        self.threshold = similarity_threshold
        self.max_size = max_size
        # List of (embedding, query_str, result)
        self._cache: List[Tuple[np.ndarray, str, Any]] = []

    def get(self, query: str) -> Optional[Any]:
        """
        Look up a query in the cache by semantic similarity.

        Args:
            query: The cleaned user query to look up.

        Returns:
            Cached result if a similar-enough query was found, else None.
        """
        if not self._cache:
            return None

        query_emb = self.embedder.encode(query)
        best_sim = 0.0
        best_result = None

        for cached_emb, cached_query, cached_result in self._cache:
            sim = cosine_similarity([query_emb], [cached_emb])[0][0]
            if sim > best_sim:
                best_sim = sim
                best_result = cached_result

        if best_sim >= self.threshold:
            return best_result

        return None

    def set(self, query: str, result: Any) -> None:
        """
        Store a query result in the cache.

        If the cache is full, the oldest entry is evicted (FIFO).

        Args:
            query: The cleaned user query.
            result: The formatted result to cache.
        """
        if len(self._cache) >= self.max_size:
            self._cache.pop(0)  # Evict oldest

        emb = self.embedder.encode(query)
        self._cache.append((emb, query, result))

    def invalidate(self) -> None:
        """Clear the entire cache. Call when underlying data changes."""
        self._cache = []

    def size(self) -> int:
        """Return the current number of cached entries."""
        return len(self._cache)

    def warm(self, queries_and_results: List[Tuple[str, Any]]) -> None:
        """
        Pre-warm the cache with known query-result pairs.

        Useful at startup to avoid cold-start latency for common queries.

        Args:
            queries_and_results: List of (query, result) tuples.
        """
        for query, result in queries_and_results:
            self.set(query, result)
