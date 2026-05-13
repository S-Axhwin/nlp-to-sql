"""
Tests for Layer 5: SQL Validator
"""

import pytest
from nlp_to_sql.layers.sql_validator import SQLValidator


@pytest.fixture
def validator():
    return SQLValidator()


def test_valid_select(validator):
    result = validator.validate("SELECT id, name FROM customers WHERE region = 'North'")
    assert result["valid"] is True
    assert result["issues"] == []


def test_blocks_drop(validator):
    result = validator.validate("DROP TABLE customers")
    assert result["valid"] is False
    assert any("DROP" in issue for issue in result["issues"])


def test_blocks_delete(validator):
    result = validator.validate("DELETE FROM customers WHERE id = 1")
    assert result["valid"] is False


def test_blocks_insert(validator):
    result = validator.validate("INSERT INTO customers VALUES (1, 'Alice')")
    assert result["valid"] is False


def test_blocks_update(validator):
    result = validator.validate("UPDATE customers SET name = 'Bob' WHERE id = 1")
    assert result["valid"] is False


def test_blocks_select_star(validator):
    result = validator.validate("SELECT * FROM customers")
    assert result["valid"] is False
    assert any("SELECT *" in issue for issue in result["issues"])


def test_allows_select_star_when_configured():
    v = SQLValidator(allow_select_star=True)
    result = v.validate("SELECT * FROM customers")
    # Should not flag SELECT * specifically
    assert not any("SELECT *" in issue for issue in result["issues"])


def test_blocks_multiple_statements(validator):
    result = validator.validate("SELECT id FROM customers; DROP TABLE customers")
    assert result["valid"] is False


def test_valid_with_clause(validator):
    sql = """
    WITH monthly AS (
        SELECT region, SUM(amount) as total
        FROM orders
        GROUP BY region
    )
    SELECT region, total FROM monthly ORDER BY total DESC
    """
    result = validator.validate(sql)
    assert result["valid"] is True


def test_sanitize_removes_trailing_semicolon(validator):
    cleaned = validator.sanitize("SELECT id FROM customers;")
    assert cleaned == "SELECT id FROM customers"
