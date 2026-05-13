"""
Example: Using the pipeline without an LLM (validator + execution only).

Useful for testing the non-LLM layers in isolation,
or for environments where you already have SQL and just want
safe execution with formatting.
"""

import sqlite3
import tempfile
import os

from nlp_to_sql.layers.sql_validator import SQLValidator
from nlp_to_sql.layers.execution_engine import ExecutionEngine
from nlp_to_sql.layers.result_formatter import ResultFormatter
from nlp_to_sql.layers.audit_logger import AuditLogger


def create_db():
    f = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    conn = sqlite3.connect(f.name)
    conn.executescript("""
        CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT, price REAL, category TEXT);
        INSERT INTO products VALUES (1, 'Widget A', 9.99, 'hardware');
        INSERT INTO products VALUES (2, 'Widget B', 14.99, 'hardware');
        INSERT INTO products VALUES (3, 'Service X', 99.00, 'software');
        INSERT INTO products VALUES (4, 'Service Y', 199.00, 'software');
    """)
    conn.commit()
    conn.close()
    return f.name


def main():
    db_path = create_db()

    validator = SQLValidator()
    engine = ExecutionEngine(f"sqlite:///{db_path}")
    formatter = ResultFormatter()
    auditor = AuditLogger("logs/no_llm_audit.jsonl")

    test_queries = [
        ("SELECT name, price FROM products WHERE category = 'hardware'", ["filter"]),
        ("SELECT category, AVG(price) FROM products GROUP BY category", ["aggregate"]),
        ("DROP TABLE products", []),  # Should be blocked
        ("SELECT * FROM products", []),  # Should be blocked
    ]

    for sql, intent in test_queries:
        print(f"\nSQL: {sql}")
        validation = validator.validate(sql)
        if not validation["valid"]:
            print(f"❌ Blocked: {', '.join(validation['issues'])}")
            continue

        result = engine.execute(validator.sanitize(sql))
        output = formatter.format(result, intent)
        print(output)
        auditor.log("test_user", sql, sql, result)

    os.unlink(db_path)


if __name__ == "__main__":
    main()
