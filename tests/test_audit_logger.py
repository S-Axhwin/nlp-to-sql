"""
Tests for Layer 9: Audit Logger
"""

import json
import os
import pytest
from pathlib import Path
from nlp_to_sql.layers.audit_logger import AuditLogger


@pytest.fixture
def log_file(tmp_path):
    return str(tmp_path / "test_audit.jsonl")


@pytest.fixture
def auditor(log_file):
    return AuditLogger(log_file=log_file)


def test_log_creates_file(auditor, log_file):
    auditor.log("user1", "test query", "SELECT 1", {"success": True, "row_count": 1})
    assert os.path.exists(log_file)


def test_log_entry_fields(auditor, log_file):
    auditor.log(
        user_id="user42",
        query="show me top customers",
        sql="SELECT name FROM customers LIMIT 10",
        result={"success": True, "row_count": 10},
        metadata={"db_id": "sales_db"},
    )
    with open(log_file) as f:
        entry = json.loads(f.readline())

    assert entry["user_id"] == "user42"
    assert entry["natural_language_query"] == "show me top customers"
    assert entry["generated_sql"] == "SELECT name FROM customers LIMIT 10"
    assert entry["success"] is True
    assert entry["row_count"] == 10
    assert entry["metadata"]["db_id"] == "sales_db"
    assert "event_id" in entry
    assert "timestamp" in entry


def test_multiple_entries(auditor, log_file):
    auditor.log("u1", "q1", "SELECT 1", {"success": True, "row_count": 0})
    auditor.log("u2", "q2", "SELECT 2", {"success": True, "row_count": 0})

    with open(log_file) as f:
        lines = f.readlines()
    assert len(lines) == 2


def test_read_recent(auditor):
    for i in range(5):
        auditor.log(f"u{i}", f"query {i}", f"SELECT {i}", {"success": True, "row_count": i})

    recent = auditor.read_recent(n=3)
    assert len(recent) == 3


def test_log_returns_event_id(auditor):
    event_id = auditor.log("u1", "q", "SELECT 1", {"success": True, "row_count": 0})
    assert isinstance(event_id, str)
    assert len(event_id) == 36  # UUID4 format
