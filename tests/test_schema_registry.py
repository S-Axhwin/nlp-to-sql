"""
Tests for Layer 2: Schema Registry
"""

import pytest
from nlp_to_sql.layers.schema_registry import (
    ColumnMeta,
    DatabaseMeta,
    SchemaRegistry,
    TableMeta,
)


@pytest.fixture
def sample_db():
    return DatabaseMeta(
        db_id="test_db",
        db_type="postgres",
        description="Test database",
        tables={
            "customers": TableMeta(
                name="customers",
                description="Customer records",
                columns=[
                    ColumnMeta("id", "int", is_primary_key=True),
                    ColumnMeta("name", "varchar", description="Full name"),
                    ColumnMeta("email", "varchar"),
                ],
            ),
            "orders": TableMeta(
                name="orders",
                description="Order transactions",
                columns=[
                    ColumnMeta("id", "int", is_primary_key=True),
                    ColumnMeta("customer_id", "int", foreign_key="customers.id"),
                    ColumnMeta("amount", "decimal"),
                ],
            ),
        },
        connection_string="sqlite:///test.db",
    )


@pytest.fixture
def registry(sample_db):
    r = SchemaRegistry()
    r.register(sample_db)
    return r


def test_register_and_get(registry):
    db = registry.get_db("test_db")
    assert db is not None
    assert db.db_id == "test_db"


def test_get_nonexistent_db(registry):
    assert registry.get_db("nonexistent") is None


def test_list_databases(registry):
    dbs = registry.list_databases()
    assert "test_db" in dbs


def test_search_tables_by_name(registry):
    results = registry.search_tables("orders")
    assert any(t.name == "orders" for t in results)


def test_search_tables_by_description(registry):
    results = registry.search_tables("customer records")
    assert any(t.name == "customers" for t in results)


def test_search_case_insensitive(registry):
    results = registry.search_tables("ORDERS")
    assert any(t.name == "orders" for t in results)


def test_column_meta_primary_key():
    col = ColumnMeta("id", "int", is_primary_key=True)
    assert col.is_primary_key is True


def test_column_meta_foreign_key():
    col = ColumnMeta("customer_id", "int", foreign_key="customers.id")
    assert col.foreign_key == "customers.id"
