"""Chat models the agent can plan with.

Both models take the conversation and the tool schemas and return one assistant message:
either a final answer (`content`) or tool calls (`tool_calls`). That shared shape is what
lets the agent loop run unchanged against a real LLM or the offline planner.
"""

from __future__ import annotations

import os
import re
from typing import Any, Protocol

import httpx

Message = dict[str, Any]


class ChatModel(Protocol):
    name: str

    def chat(self, messages: list[Message], tools: list[dict[str, Any]]) -> Message: ...


class OllamaChat:
    """Native tool calling through a local Ollama server (free, no API key)."""

    def __init__(self, model: str | None = None, base_url: str | None = None) -> None:
        self.model = model or os.getenv("CHAT_MODEL", "qwen2.5:1.5b")
        self.base_url = (base_url or os.getenv("OLLAMA_URL", "http://localhost:11434")).rstrip("/")
        self.timeout = float(os.getenv("LLM_TIMEOUT", "300"))
        self.name = f"ollama:{self.model}"

    def chat(self, messages: list[Message], tools: list[dict[str, Any]]) -> Message:
        resp = httpx.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "messages": messages,
                "tools": tools,
                "stream": False,
                "options": {"temperature": 0},
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()["message"]


def ollama_available(base_url: str | None = None) -> bool:
    url = (base_url or os.getenv("OLLAMA_URL", "http://localhost:11434")).rstrip("/")
    try:
        return httpx.get(f"{url}/api/version", timeout=1.0).status_code == 200
    except httpx.HTTPError:
        return False


REVENUE = "SUM(o.quantity * o.unit_price)"
SQL_RULES: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"\b(by|per|each) city\b", re.I),
        f"SELECT c.city, {REVENUE} AS revenue FROM orders o JOIN customers c "
        "ON c.id = o.customer_id GROUP BY c.city ORDER BY revenue DESC",
    ),
    (
        re.compile(r"\b(top|best|biggest) customer", re.I),
        f"SELECT c.name, {REVENUE} AS revenue FROM orders o JOIN customers c "
        "ON c.id = o.customer_id GROUP BY c.id ORDER BY revenue DESC LIMIT 1",
    ),
    (
        re.compile(r"\b(top|best|most).*product|product.*\b(sold|most)\b", re.I),
        "SELECT product, SUM(quantity) AS units FROM orders GROUP BY product "
        "ORDER BY units DESC LIMIT 1",
    ),
    (
        re.compile(r"\b(by|per|each) month\b|\bmonthly\b", re.I),
        f"SELECT substr(o.order_date, 1, 7) AS month, {REVENUE} AS revenue FROM orders o "
        "GROUP BY month ORDER BY month",
    ),
    (
        re.compile(r"\bhow many orders\b|\bnumber of orders\b|\border count\b", re.I),
        "SELECT COUNT(*) AS orders FROM orders",
    ),
    (
        re.compile(r"\b(revenue|sales|turnover)\b", re.I),
        f"SELECT {REVENUE} AS total_revenue FROM orders o",
    ),
]
MATH = re.compile(r"[-+(]*\d[\d,.\s]*(?:[-+*/^%x×]\s*[-+(]*\d[\d,.\s)]*)+")


class RulePlanner:
    """Offline stand-in for an LLM: keyword rules pick the tool, so the loop still runs."""

    name = "rule-planner"

    def chat(self, messages: list[Message], tools: list[dict[str, Any]]) -> Message:
        if messages[-1]["role"] == "tool":
            results = [m["content"] for m in messages if m["role"] == "tool"]
            return {"role": "assistant", "content": "\n\n".join(results)}

        question = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        available = {t["function"]["name"] for t in tools}
        call = self._plan(question, available)
        if call is None:
            return {
                "role": "assistant",
                "content": "I can answer arithmetic, today's date and questions about the "
                "sales database (revenue, customers, products, orders).",
            }
        name, args = call
        return {"role": "assistant", "content": "",
                "tool_calls": [{"function": {"name": name, "arguments": args}}]}

    @staticmethod
    def _plan(question: str, available: set[str]) -> tuple[str, dict[str, Any]] | None:
        if "sql_query" in available:
            for pattern, sql in SQL_RULES:
                if pattern.search(question):
                    return "sql_query", {"query": sql}
        if "today" in available and re.search(r"\b(today|date|day is it)\b", question, re.I):
            return "today", {}
        match = MATH.search(question)
        if "calculator" in available and match:
            expr = match.group().replace("x", "*").replace("×", "*").strip()
            return "calculator", {"expression": expr}
        return None


def get_model() -> ChatModel:
    provider = os.getenv("LLM_PROVIDER", "auto").lower()
    if provider == "ollama" or (provider == "auto" and ollama_available()):
        return OllamaChat()
    return RulePlanner()
