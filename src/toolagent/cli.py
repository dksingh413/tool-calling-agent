"""Command line: `toolagent "What was revenue by city?" [--trace] [--no-llm]`."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from toolagent.agent import Agent
from toolagent.db import create_sample_db
from toolagent.models import get_model
from toolagent.tools import ToolRegistry, default_tools

DEFAULT_DB = Path(os.getenv("TOOLAGENT_DB", Path.home() / ".cache" / "toolagent" / "sales.db"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="toolagent", description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--trace", action="store_true", help="Show every tool call")
    parser.add_argument("--no-llm", action="store_true", help="Offline rule-based planner")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="SQLite database path")
    args = parser.parse_args(argv)

    if args.no_llm:
        os.environ["LLM_PROVIDER"] = "none"
    if not args.db.exists():
        create_sample_db(args.db)

    model = get_model()
    agent = Agent(model, ToolRegistry(default_tools(args.db)))
    try:
        result = agent.run(args.question)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.trace:
        for i, step in enumerate(result.steps, 1):
            print(f"[{i}] {step.tool}({json.dumps(step.arguments)})")
            for line in step.result.splitlines():
                print(f"    {line}")
        print()
    print(result.answer)
    print(f"\n(planned by {model.name}, {len(result.steps)} tool call(s))")
    return 2 if result.stopped_early else 0


if __name__ == "__main__":
    raise SystemExit(main())
