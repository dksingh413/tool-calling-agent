# Tool-Calling Agent

[![CI](https://github.com/dksingh413/tool-calling-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/dksingh413/tool-calling-agent/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

![Tool-Calling Agent](docs/cover.jpg)

A small, readable AI agent with no framework. An LLM plans, calls tools (a safe calculator,
read-only SQL over a sales database and today's date), reads the results and answers.
Every step is traced. It runs on a free local model through [Ollama](https://ollama.com)'s
native tool calling. The whole loop is about 100 lines, so you can see exactly what an "agent"
is.

```text
$ toolagent "What is the total revenue?" --trace
[1] sql_query({"query": "SELECT SUM(quantity * unit_price) AS total_revenue FROM orders"})
    total_revenue
    811000.0

The total revenue is 811,000.

(planned by ollama:qwen2.5:1.5b, 1 tool call(s))
```

## The loop

```text
question ─► model(messages, tool schemas) ─┬─► final answer ─► done
                 ▲                         │
                 │                         └─► tool_calls ─► run tool (validated) ─┐
                 └──────────── tool results appended to messages ◄────────────────┘
                              (stops after max_steps)
```

## Safety: tool arguments are untrusted input

The model decides what to send to each tool, so every tool treats its input as hostile:

| Tool | Guard |
| --- | --- |
| `calculator` | Parses the expression to an AST and evaluates only numbers, `+ - * / // % **` and a whitelist of functions. No `eval`, no names, no attribute access. Huge exponents are refused. |
| `sql_query` | Only one `SELECT`/`WITH` statement; write keywords are rejected; the database is opened **read-only** (`mode=ro`), so SQLite itself blocks writes even if a check is bypassed. Results are capped at 50 rows. |
| Agent loop | Unknown tools, bad arguments and tool errors go back to the model as messages so it can recover; a step limit stops runaway loops. |

Tests try `__import__('os')`, `DROP TABLE`, stacked statements, `ATTACH` and `PRAGMA`, and
check that the data is unchanged afterwards.

## Quick start

```bash
git clone https://github.com/dksingh413/tool-calling-agent && cd tool-calling-agent
uv sync
uv run toolagent "Show revenue by city" --trace --no-llm   # offline planner, instant
ollama pull qwen2.5:1.5b                                     # free local model
uv run toolagent "What is the total revenue?" --trace
```

A sample SQLite sales database (customers and orders) is created on first run at
`~/.cache/toolagent/sales.db`. Point `--db` at your own database to query it instead.

## Choosing a model

| Model | Result |
| --- | --- |
| `qwen2.5:0.5b` | Too small: it answers in prose instead of calling tools. |
| `qwen2.5:1.5b` (default) | Reliable single tool calls (the demo above) on a laptop CPU. |
| `qwen2.5:7b`, `llama3.1:8b` | Recommended for multi-step questions ("top customer, then 18% GST on their revenue"). |

Without Ollama, a keyword-based `RulePlanner` drives the **same agent loop**, so the CLI,
the tracing and the tools can be tried anywhere. CI runs that way.

## Project layout

```text
src/toolagent/
  agent.py    the loop, step trace, step limit, error feedback
  tools.py    tool schemas, safe calculator, read-only SQL, date, registry
  models.py   Ollama tool-calling client + offline rule planner
  db.py       sample sales database
  cli.py
tests/        34 tests: tool safety, multi-step runs with a scripted model, error recovery
```

## License

MIT © Dharmendra Kumar Singh
