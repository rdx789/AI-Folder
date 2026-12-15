"""The tool-round cap must actually fire, and must leave the conversation usable.

`test_a_runaway_tool_loop_terminates` only asserts that MAX_TOOL_ROUNDS exists. With a
cap of 6 and run.py's recursion limit of 12, the recursion limit fired first, so the
"declared cap" was dead code that the suite reported as green. These tests check the
cap against the limit it has to fit inside, and what the cap leaves behind.
"""

import re

from langchain_core.messages import AIMessage, ToolMessage

from conftest import AGENT_DIR


def recursion_limit() -> int:
    """Read from run.py's source: importing run.py would start a Langfuse client."""

    found = re.search(r"^RECURSION_LIMIT\s*=\s*(\d+)", (AGENT_DIR / "run.py").read_text(), re.M)
    assert found, "run.py no longer declares RECURSION_LIMIT"
    return int(found.group(1))


def test_the_cap_fires_before_the_recursion_limit():
    """The WORST path must fit: distil, plan, select, model, rearm, model,
    rounds x (tools + model), tool_budget. The first version of this test left out
    the rearm (2 steps), and a rearmed runaway turn hit GraphRecursionError at 12."""

    from agent import MAX_TOOL_ROUNDS

    steps_at_cap = 3 + 1 + 2 + 2 * MAX_TOOL_ROUNDS + 1
    assert steps_at_cap <= recursion_limit(), (
        f"a turn reaching the cap needs {steps_at_cap} graph steps, but run.py allows "
        f"{recursion_limit()} — GraphRecursionError would fire first and the cap never runs"
    )


def test_the_cap_answers_every_pending_tool_call():
    """Ending on an unanswered tool call breaks the NEXT turn at the model API."""

    from graph import close_tool_budget

    last = AIMessage(content="", tool_calls=[
        {"name": "get_policy", "args": {"name": "a"}, "id": "c1", "type": "tool_call"},
        {"name": "list_policies", "args": {}, "id": "c2", "type": "tool_call"},
    ])
    closing = close_tool_budget(last)

    answered = {m.tool_call_id for m in closing if isinstance(m, ToolMessage)}
    assert answered == {"c1", "c2"}
    assert isinstance(closing[-1], AIMessage) and not closing[-1].tool_calls
    assert closing[-1].content, "the turn must end with a truthful answer, not an empty one"


def test_the_route_sends_a_capped_turn_to_the_budget_node():
    """Wiring, checked on the source like test_wiring.py: END here would skip the close."""

    source = (AGENT_DIR / "graph.py").read_text()
    assert '"tool_budget" if rounds >= MAX_TOOL_ROUNDS' in source
    assert 'add_edge("tool_budget", END)' in source


def _call(name, call_id):
    return {"name": name, "args": {}, "id": call_id, "type": "tool_call"}


def test_a_parallel_batch_counts_as_one_round():
    """MAX_TOOL_ROUNDS counts model responses that asked for tools, not tool results."""

    from langchain_core.messages import HumanMessage

    from graph import completed_tool_rounds

    batch = AIMessage(content="", tool_calls=[_call("a", "c1"), _call("b", "c2"), _call("c", "c3")])
    results = [ToolMessage(content="ok", tool_call_id=c) for c in ("c1", "c2", "c3")]
    pending = AIMessage(content="", tool_calls=[_call("d", "c4")])

    assert completed_tool_rounds([HumanMessage("q"), batch, *results, pending]) == 1


def test_only_the_current_turn_is_counted():
    from langchain_core.messages import HumanMessage

    from graph import completed_tool_rounds

    old_round = [AIMessage(content="", tool_calls=[_call("a", "o1")]),
                 ToolMessage(content="ok", tool_call_id="o1"), AIMessage(content="done")]
    pending = AIMessage(content="", tool_calls=[_call("b", "n1")])

    assert completed_tool_rounds([HumanMessage("old"), *old_round, HumanMessage("new"), pending]) == 0

