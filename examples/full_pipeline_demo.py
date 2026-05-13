"""
Example: Full end-to-end pipeline with a local SQLite database.

This example:
1. Creates a sample SQLite database with customers + orders tables
2. Registers the schema in the SchemaRegistry
3. Runs a live query through the full NLP-to-SQL pipeline

Requirements:
    pip install nlp-to-sql sentence-transformers scikit-learn sqlalchemy sqlparse openai

Set your OpenAI API key:
    export OPENAI_API_KEY=sk-...

Then run:
    python examples/full_pipeline_demo.py
"""

import os
import sqlite3
import tempfile

import sqlalchemy

from nlp_to_sql import NLPToSQLPipeline, SchemaRegistry, DatabaseMeta, TableMeta, ColumnMeta


def create_sample_database(db_path: str) -> str:
    """Create a SQLite database with sample data."""
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.executescript("""
        CREATE TABLE IF NOT EXISTS customers (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            email TEXT,
            region TEXT,
            created_at TEXT
        );

        CREATE TABLE IF NOT EXISTS orders (
            id INTEGER PRIMARY KEY,
            customer_id INTEGER REFERENCES customers(id),
            amount REAL,
            status TEXT,
            order_date TEXT
        );

        INSERT INTO customers VALUES
            (1, 'Alice Johnson', 'alice@example.com', 'North', '2024-01-10'),
            (2, 'Bob Smith', 'bob@example.com', 'South', '2024-02-15'),
            (3, 'Carol White', 'carol@example.com', 'North', '2024-03-20'),
            (4, 'David Brown', 'david@example.com', 'East', '2024-04-05'),
            (5, 'Eve Davis', 'eve@example.com', 'West', '2024-05-01');

        INSERT INTO orders VALUES
            (1, 1, 1500.00, 'completed', '2024-06-01'),
            (2, 1, 2300.00, 'completed', '2024-06-15'),
            (3, 2, 800.00, 'pending', '2024-07-01'),
            (4, 3, 4200.00, 'completed', '2024-07-10'),
            (5, 4, 950.00, 'cancelled', '2024-08-01'),
            (6, 5, 3100.00, 'completed', '2024-08-20'),
            (7, 2, 1750.00, 'completed', '2024-09-01');
    """)

    conn.commit()
    conn.close()
    return db_path


def build_registry(db_path: str) -> SchemaRegistry:
    """Register the database schema."""
    registry = SchemaRegistry()
    registry.register(DatabaseMeta(
        db_id="sales_db",
        db_type="sqlite",
        description="Sales and CRM database with customer and order data",
        tables={
            "customers": TableMeta(
                name="customers",
                description="Customer records with region and contact info",
                columns=[
                    ColumnMeta("id", "int", is_primary_key=True, description="Unique customer ID"),
                    ColumnMeta("name", "varchar", description="Full name of the customer"),
                    ColumnMeta("email", "varchar", description="Email address"),
                    ColumnMeta("region", "varchar", description="Sales region: North, South, East, West"),
                    ColumnMeta("created_at", "text", description="Account creation date"),
                ],
                row_count_estimate=1000,
                tags=["crm", "customers"],
            ),
            "orders": TableMeta(
                name="orders",
                description="Order transactions linked to customers",
                columns=[
                    ColumnMeta("id", "int", is_primary_key=True, description="Unique order ID"),
                    ColumnMeta("customer_id", "int", foreign_key="customers.id", description="Reference to customer"),
                    ColumnMeta("amount", "decimal", description="Order value in USD"),
                    ColumnMeta("status", "varchar", description="Order status: completed, pending, cancelled"),
                    ColumnMeta("order_date", "text", description="Date the order was placed"),
                ],
                row_count_estimate=50000,
                tags=["orders", "transactions"],
            ),
        },
        connection_string=f"sqlite:///{db_path}",
    ))
    return registry


def main():
    # 1. Set up sample SQLite database
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    create_sample_database(db_path)
    print(f"✅ Created sample database: {db_path}")

    # 2. Build schema registry
    registry = build_registry(db_path)

    # 3. Initialize pipeline
    # Note: Uses gpt-4o by default. Set OPENAI_API_KEY env var.
    pipeline = NLPToSQLPipeline(
        db_id="sales_db",
        connection_string=f"sqlite:///{db_path}",
        schema_registry=registry,
        llm_model="gpt-4o",
        audit_log_file="logs/demo_audit.jsonl",
    )

    # 4. Run some example queries
    queries = [
        "Show me all customers in the North region",
        "What is the total revenue from completed orders",
        "List the top 3 customers by total order amount",
        "How many orders are pending",
    ]

    print("\n" + "=" * 60)
    for query in queries:
        print(f"\n🔍 Query: {query}")
        print("-" * 40)
        result = pipeline.run(query, user_id="demo_user", return_sql=True)
        if isinstance(result, dict):
            print(f"📝 SQL: {result['sql']}")
            print(f"📊 Result:\n{result['result']}")
        else:
            print(result)
        print()

    # Cleanup
    os.unlink(db_path)
    print("✅ Demo complete!")


if __name__ == "__main__":
    main()
