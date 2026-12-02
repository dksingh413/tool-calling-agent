import pytest

from toolagent.agent import Agent
from toolagent.cli import main
from toolagent.db import create_sample_db
from toolagent.models import RulePlanner
from toolagent.tools import ToolRegistry, default_tools


@pytest.fixture
def registry(tmp_path):
    return ToolRegistry(default_tools(create_sample_db(tmp_path / "sales.db")))


class ScriptedModel:
    """Replays a fixed list of assistant messages, like a recorded LLM session."""

    name = "scripted"

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def chat(self, messages, tools):
        self.seen.append(list(messages))
        return self.replies.pop(0)


def call(name, args):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"function": {"name": name, "arguments": args}}]}


def test_multi_step_run_feeds_tool_results_back(registry):
    model = ScriptedModel([
        call("sql_query", {"query": "SELECT SUM(quantity * unit_price) FROM orders"}),
        call("calculator", {"expression": "811000 * 0.18"}),
        {"role": "assistant", "content": "GST on 811000 is 145980."},
    ])
    result = Agent(model, registry).run("What is 18% GST on total revenue?")
    assert [s.tool for s in result.steps] == ["sql_query", "calculator"]
    assert result.steps[0].result.splitlines()[1] == "811000.0"
    assert result.steps[1].result == "145980"
    assert result.answer == "GST on 811000 is 145980."
    tool_msgs = [m for m in model.seen[-1] if m["role"] == "tool"]
    assert [m["tool_name"] for m in tool_msgs] == ["sql_query", "calculator"]


def test_json_string_arguments_are_accepted(registry):
    model = ScriptedModel([call("calculator", '{"expression": "6*7"}'),
                           {"role": "assistant", "content": "42"}])
    assert Agent(model, registry).run("6 times 7?").steps[0].result == "42"


def test_tool_errors_go_back_to_model(registry):
    model = ScriptedModel([
        call("sql_query", {"query": "DROP TABLE orders"}),
        {"role": "assistant", "content": "I can only read data."},
    ])
    result = Agent(model, registry).run("Delete all orders")
    assert result.steps[0].error
    assert "read-only" in result.steps[0].result
    assert result.answer == "I can only read data."


def test_step_limit(registry):
    model = ScriptedModel([call("today", {})] * 10)
    result = Agent(model, registry, max_steps=3).run("loop forever")
    assert result.stopped_early
    assert len(result.steps) == 3


def test_empty_question(registry):
    with pytest.raises(ValueError):
        Agent(RulePlanner(), registry).run("  ")


@pytest.mark.parametrize(
    ("question", "tool", "expected"),
    [
        ("What is the total revenue?", "sql_query", "811000"),
        ("Show revenue by city", "sql_query", "Mumbai | 175000"),
        ("Who is our top customer?", "sql_query", "Evergreen Labs"),
        ("Which product sold the most units?", "sql_query", "Monitor | 12"),
        ("What is 1250 * 12 + 300?", "calculator", "15300"),
    ],
)
def test_rule_planner_end_to_end(registry, question, tool, expected):
    result = Agent(RulePlanner(), registry).run(question)
    assert result.steps[0].tool == tool
    assert expected in result.answer


def test_rule_planner_out_of_scope(registry):
    result = Agent(RulePlanner(), registry).run("Write me a poem")
    assert not result.steps
    assert "sales database" in result.answer


def test_cli_trace(tmp_path, capsys):
    code = main(["Show revenue by city", "--trace", "--no-llm", "--db", str(tmp_path / "s.db")])
    out = capsys.readouterr().out
    assert code == 0
    assert "[1] sql_query(" in out and "Delhi" in out
