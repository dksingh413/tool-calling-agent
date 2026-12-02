"""A small sample sales database the agent can query."""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE customers (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    city TEXT NOT NULL
);
CREATE TABLE orders (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(id),
    product TEXT NOT NULL,
    quantity INTEGER NOT NULL,
    unit_price REAL NOT NULL,
    order_date TEXT NOT NULL
);
"""

CUSTOMERS = [
    (1, "Asha Traders", "Delhi"),
    (2, "Blue Pine Cafe", "Bengaluru"),
    (3, "Coastal Foods", "Mumbai"),
    (4, "Delta Stationers", "Delhi"),
    (5, "Evergreen Labs", "Pune"),
]

ORDERS = [
    (1, 1, "Laptop", 2, 55000, "2026-09-03"),
    (2, 2, "Coffee Machine", 1, 32000, "2026-09-11"),
    (3, 3, "Cold Storage Unit", 1, 120000, "2026-09-20"),
    (4, 1, "Monitor", 4, 12000, "2026-10-02"),
    (5, 4, "Printer", 3, 15000, "2026-10-09"),
    (6, 5, "Laptop", 5, 55000, "2026-10-15"),
    (7, 2, "Monitor", 2, 12000, "2026-10-28"),
    (8, 3, "Laptop", 1, 55000, "2026-11-04"),
    (9, 5, "Printer", 2, 15000, "2026-11-12"),
    (10, 4, "Monitor", 6, 12000, "2026-11-25"),
]


def create_sample_db(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    with sqlite3.connect(path) as conn:
        conn.executescript(SCHEMA)
        conn.executemany("INSERT INTO customers VALUES (?, ?, ?)", CUSTOMERS)
        conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?)", ORDERS)
    return path


def describe_schema(path: str | Path) -> str:
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as conn:
        rows = conn.execute("SELECT sql FROM sqlite_master WHERE type = 'table'").fetchall()
    return "\n".join(r[0] for r in rows)
