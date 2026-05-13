"""
Layer 1: Query Preprocessor

Normalizes raw user input before it reaches the LLM.
Handles cleaning, intent detection, and basic entity extraction.
"""

import re
from typing import Optional


class QueryPreprocessor:
    """
    Preprocesses raw user queries before they enter the NLP-to-SQL pipeline.

    Responsibilities:
    - Text normalization (whitespace, special characters)
    - Intent detection (aggregate, filter, sort, join)
    - Basic entity extraction (placeholder for NER integration)

    Example:
        >>> preprocessor = QueryPreprocessor()
        >>> result = preprocessor.preprocess("Show me total orders by region")
        >>> result['intent']
        ['aggregate']
    """

    def __init__(self):
        self.intent_patterns = {
            "aggregate": r"\b(total|sum|average|avg|count|max|min|how many)\b",
            "filter": r"\b(where|filter|only|exclude|between|greater|less)\b",
            "sort": r"\b(sort|order|rank|top|bottom|highest|lowest)\b",
            "join": r"\b(with|related|linked|associated|joined)\b",
        }

    def preprocess(self, query: str) -> dict:
        """
        Preprocess a raw user query.

        Args:
            query: Raw natural language query from the user.

        Returns:
            dict with keys:
                - original: the raw input
                - cleaned: normalized query string
                - intent: list of detected intent types
                - entities: dict of extracted entities (extensible)
        """
        cleaned = self._clean(query)
        intent = self._detect_intent(cleaned)
        entities = self._extract_entities(cleaned)
        return {
            "original": query,
            "cleaned": cleaned,
            "intent": intent,
            "entities": entities,
        }

    def _clean(self, query: str) -> str:
        """Normalize whitespace and remove disallowed characters."""
        query = query.strip()
        query = re.sub(r"\s+", " ", query)
        query = re.sub(r"[^\w\s\?\.\,\-]", "", query)
        return query.lower()

    def _detect_intent(self, query: str) -> list:
        """Match query against known intent patterns."""
        intents = []
        for intent, pattern in self.intent_patterns.items():
            if re.search(pattern, query):
                intents.append(intent)
        return intents

    def _extract_entities(self, query: str) -> dict:
        """
        Extract named entities from the query.

        This is a placeholder implementation. In production, replace with:
        - spaCy NER pipeline
        - a fine-tuned entity extractor
        - LLM-based entity extraction

        Returns:
            Empty dict by default; override this method for custom NER.
        """
        return {}
