import datetime as dt
import sqlite3

import pytest

from toolagent.db import create_sample_db
from toolagent.tools import ToolError, ToolRegistry, calculator, default_tools, make_sql_tool, today


@pytest.fixture
def db(tmp_path):
    return create_sample_db(tmp_path / "sales.db")


@pytest.mark.parametrize(
    ("expr", "expected"),
    [("2 + 3 * 4", "14"), ("(55,000 * 2) * 0.18", "19800"), ("2^10", "1024"),
     ("sqrt(144)", "12"), ("10 / 4", "2.5"), ("-3 + 1", "-2")],
)
def test_calculator(expr, expected):
    assert calculator(expr) == expected


@pytest.mark.parametrize(
    "expr",
    ["__import__('os').system('ls')", "open('x')", "(1).__class__", "9**9**9", "1/0", "a + 1"],
)
def test_calculator_rejects_unsafe_or_invalid(expr):
    with pytest.raises(ToolError):
        calculator(expr)


def test_sql_select(db):
    tool = make_sql_tool(db)
    out = tool.fn("SELECT COUNT(*) AS n FROM orders")
    assert out.splitlines() == ["n", "10"]


@pytest.mark.parametrize(
    "query",
    ["DELETE FROM orders", "SELECT 1; DROP TABLE orders", "UPDATE orders SET quantity = 0",
     "PRAGMA table_info(orders)", "ATTACH DATABASE 'x.db' AS x"],
)
def test_sql_refuses_writes(db, query):
    with pytest.raises(ToolError):
        make_sql_tool(db).fn(query)
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 10


def test_sql_error_is_reported(db):
    with pytest.raises(ToolError, match="SQL error"):
        make_sql_tool(db).fn("SELECT nope FROM orders")


def test_sql_truncates_rows(db):
    out = make_sql_tool(db, max_rows=3).fn("SELECT * FROM orders")
    assert "truncated to 3 rows" in out


def test_today_formats_date():
    assert today(lambda: dt.date(2026, 12, 2)) == "2026-12-02 (Wednesday)"


def test_registry_unknown_tool_and_bad_args(db):
    registry = ToolRegistry(default_tools(db))
    with pytest.raises(ToolError, match="Unknown tool"):
        registry.call("send_email", {})
    with pytest.raises(ToolError, match="Bad arguments"):
        registry.call("calculator", {"expr": "1+1"})
