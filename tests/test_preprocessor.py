"""
Tests for Layer 1: Query Preprocessor
"""

import pytest
from nlp_to_sql.layers.preprocessor import QueryPreprocessor


@pytest.fixture
def preprocessor():
    return QueryPreprocessor()


def test_clean_strips_whitespace(preprocessor):
    result = preprocessor.preprocess("   hello world   ")
    assert result["cleaned"] == "hello world"


def test_clean_lowercases(preprocessor):
    result = preprocessor.preprocess("Show Me ORDERS")
    assert result["cleaned"] == "show me orders"


def test_clean_normalizes_spaces(preprocessor):
    result = preprocessor.preprocess("show  me   orders")
    assert result["cleaned"] == "show me orders"


def test_original_preserved(preprocessor):
    raw = "Show Me ORDERS"
    result = preprocessor.preprocess(raw)
    assert result["original"] == raw


def test_intent_aggregate(preprocessor):
    result = preprocessor.preprocess("what is the total revenue this month")
    assert "aggregate" in result["intent"]


def test_intent_filter(preprocessor):
    result = preprocessor.preprocess("show orders where status is pending")
    assert "filter" in result["intent"]


def test_intent_sort(preprocessor):
    result = preprocessor.preprocess("show top 10 customers by revenue")
    assert "sort" in result["intent"]


def test_intent_join(preprocessor):
    result = preprocessor.preprocess("show customers with their orders")
    assert "join" in result["intent"]


def test_multiple_intents(preprocessor):
    result = preprocessor.preprocess("total orders sorted by region where status is complete")
    assert "aggregate" in result["intent"]
    assert "sort" in result["intent"]
    assert "filter" in result["intent"]


def test_empty_query(preprocessor):
    result = preprocessor.preprocess("")
    assert result["cleaned"] == ""
    assert result["intent"] == []
