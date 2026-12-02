"""The agent loop: ask the model, run the tools it requests, feed results back, repeat."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from toolagent.models import ChatModel, Message
from toolagent.tools import ToolError, ToolRegistry

SYSTEM_PROMPT = (
    "You are a precise analyst. Use the tools to get facts and do arithmetic; never guess "
    "numbers. Call one tool at a time when a later step depends on an earlier result. "
    "When you have the answer, reply in one or two plain sentences."
)


@dataclass
class Step:
    tool: str
    arguments: dict[str, Any]
    result: str
    error: bool = False


@dataclass
class RunResult:
    answer: str
    steps: list[Step] = field(default_factory=list)
    stopped_early: bool = False


def _parse_arguments(raw: Any) -> dict[str, Any]:
    # Ollama returns a dict; OpenAI-style APIs return a JSON string.
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ToolError(f"Arguments are not valid JSON: {raw[:80]}") from exc
        if isinstance(value, dict):
            return value
    return {}


class Agent:
    def __init__(self, model: ChatModel, tools: ToolRegistry, max_steps: int = 6) -> None:
        self.model = model
        self.tools = tools
        self.max_steps = max_steps

    def run(self, question: str) -> RunResult:
        if not question.strip():
            raise ValueError("Question is empty.")
        messages: list[Message] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question.strip()},
        ]
        steps: list[Step] = []
        schemas = self.tools.schemas()

        for _ in range(self.max_steps):
            reply = self.model.chat(messages, schemas)
            calls = reply.get("tool_calls") or []
            messages.append({"role": "assistant", "content": reply.get("content") or "",
                             "tool_calls": calls} if calls else
                            {"role": "assistant", "content": reply.get("content") or ""})
            if not calls:
                return RunResult(answer=(reply.get("content") or "").strip(), steps=steps)

            for call in calls:
                fn = call.get("function", {})
                name = fn.get("name", "")
                try:
                    args = _parse_arguments(fn.get("arguments"))
                    result, error = self.tools.call(name, args), False
                except ToolError as exc:
                    args, result, error = _safe_args(fn.get("arguments")), f"Error: {exc}", True
                steps.append(Step(tool=name, arguments=args, result=result, error=error))
                messages.append({"role": "tool", "tool_name": name, "content": result})

        return RunResult(
            answer="Stopped: the agent hit the step limit before reaching an answer.",
            steps=steps,
            stopped_early=True,
        )


def _safe_args(raw: Any) -> dict[str, Any]:
    return raw if isinstance(raw, dict) else {"raw": str(raw)[:200]}
