"""Tools the agent can call.

Each tool has a JSON schema (sent to the model so it knows how to call it) and a Python
function. Tools are defensive: the model's arguments are untrusted input.
"""

from __future__ import annotations

import ast
import datetime as dt
import math
import operator
import re
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from toolagent.db import describe_schema


class ToolError(Exception):
    """Raised for bad tool input. The message is shown to the model so it can retry."""


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[..., str]

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


# --- calculator -----------------------------------------------------------------------

_BIN_OPS: dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type, Callable[[Any], Any]] = {ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS: dict[str, Callable[..., Any]] = {
    "sqrt": math.sqrt, "round": round, "abs": abs, "min": min, "max": max, "log": math.log,
}


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ToolError("Exponent too large.")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval(node.operand))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _FUNCS
        and not node.keywords
    ):
        return _FUNCS[node.func.id](*(_eval(a) for a in node.args))
    raise ToolError(f"Unsupported expression: {ast.dump(node)[:60]}")


def calculator(expression: str) -> str:
    """Evaluate arithmetic safely (no eval, no names, no attribute access)."""
    expression = expression.replace(",", "").replace("^", "**").strip()
    if len(expression) > 200:
        raise ToolError("Expression too long.")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ToolError(f"Invalid expression: {expression}") from exc
    try:
        result = _eval(tree.body)
    except ZeroDivisionError as exc:
        raise ToolError("Division by zero.") from exc
    if isinstance(result, float) and result.is_integer():
        result = int(result)
    return str(round(result, 6) if isinstance(result, float) else result)


# --- read-only SQL --------------------------------------------------------------------

_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum)\b", re.I
)


def make_sql_tool(db_path: str | Path, max_rows: int = 50) -> Tool:
    db_path = Path(db_path)

    def sql_query(query: str) -> str:
        query = query.strip().rstrip(";")
        if ";" in query:
            raise ToolError("Only one statement is allowed.")
        if not re.match(r"^(select|with)\b", query, re.I) or _FORBIDDEN.search(query):
            raise ToolError("Only read-only SELECT queries are allowed.")
        # mode=ro makes SQLite itself refuse writes, even if the checks above were bypassed.
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
            try:
                cur = conn.execute(query)
            except sqlite3.Error as exc:
                raise ToolError(f"SQL error: {exc}") from exc
            cols = [d[0] for d in cur.description or []]
            rows = cur.fetchmany(max_rows + 1)
        if not rows:
            return "(no rows)"
        lines = [" | ".join(cols)] + [" | ".join(str(v) for v in r) for r in rows[:max_rows]]
        if len(rows) > max_rows:
            lines.append(f"... truncated to {max_rows} rows")
        return "\n".join(lines)

    return Tool(
        name="sql_query",
        description=(
            "Run one read-only SQLite SELECT query on the sales database and return the rows. "
            "Revenue of an order is quantity * unit_price. Schema:\n" + describe_schema(db_path)
        ),
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string", "description": "A SQLite SELECT query"}},
            "required": ["query"],
        },
        fn=sql_query,
    )


# --- date -----------------------------------------------------------------------------


def today(_clock: Callable[[], dt.date] = dt.date.today) -> str:
    d = _clock()
    return f"{d.isoformat()} ({d.strftime('%A')})"


def default_tools(db_path: str | Path) -> list[Tool]:
    return [
        Tool(
            name="calculator",
            description="Evaluate an arithmetic expression, e.g. '(55000 * 2) * 0.18'.",
            parameters={
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
            },
            fn=calculator,
        ),
        make_sql_tool(db_path),
        Tool(
            name="today",
            description="Get today's date and weekday.",
            parameters={"type": "object", "properties": {}},
            fn=lambda: today(),
        ),
    ]


@dataclass
class ToolRegistry:
    tools: list[Tool] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._by_name = {t.name: t for t in self.tools}

    def schemas(self) -> list[dict[str, Any]]:
        return [t.schema() for t in self.tools]

    def call(self, name: str, arguments: dict[str, Any]) -> str:
        tool = self._by_name.get(name)
        if tool is None:
            raise ToolError(f"Unknown tool '{name}'. Available: {', '.join(self._by_name)}")
        try:
            return tool.fn(**arguments)
        except TypeError as exc:
            raise ToolError(f"Bad arguments for {name}: {exc}") from exc
