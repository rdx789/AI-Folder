"""The Webex workflow: an intent-specific tool-loadout graph with a human approval gate.

    START -> plan -> select -> model --+-- create_access_request called -> review --+-- approved -> tools -> model
                                       |                                            +-- rejected -> "DENIED" -> model
                                       +-- other tool calls -----------------------> tools -> model
                                       +-- no tool calls -> decide -> END

Where each piece comes from:
  plan, select, model_for, call_model   reference dynamic-tool-loadout graph
                                        (its tracing/METER/evals harness is left out;
                                        so is `rearm`, to keep the baseline minimal)
  review (interrupt / Command resume)   reference human-in-the-loop graph
  decide                                new: returns the structured AccessDecision

Two gates protect the one write tool:
  1. policy (select_tools): create_access_request is not even bound to the model unless
     the plan says this message authorises an access request;
  2. human (review): if the model calls it anyway, the graph pauses for a person.

The approval is written into state, so the checkpointer persists it with the thread.

Milestone 1 (Langfuse): the three lines from Lesson 11 02-instrument-agent/graph.py —
the `CallbackHandler` import and the `.with_config(...)` on build_graph's last line.
The compiled graph traces itself, so no caller passes callbacks. Who is asking and
which request this is are the caller's job (run.py). Do not change this file (or
anything in webex/) after Milestone 1: it is the baseline the next iteration improves on.
"""

from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langfuse.langchain import CallbackHandler
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt

from webex.common import get_model
from webex.policy import (
    WRITE_TOOLS,
    TurnPlan,
    answer_messages,
    planner_messages,
    render_transcript,
    select_tools,
)
from webex.schemas import AccessDecision, WebexState

# The one tool that changes state, so the one that needs a human's sign-off.
GATED_TOOL = "create_access_request"
assert GATED_TOOL in WRITE_TOOLS

DECIDE_PROMPT = (
    "You record the outcome of a NovaOps IT support conversation as an AccessDecision.\n"
    "Use ONLY values that appear in tool results in the transcript. Never invent ids or "
    "numbers; leave a field null if no tool result shows it.\n"
    "access_granted is always false: filing or reusing a request is not granting access.\n"
    "If active seats exceed the contract limit, the outcome is blocked."
)


def build_graph(tools: list, checkpointer=None):
    """Compile the Webex graph. Pass a persistent checkpointer (AsyncSqliteSaver) to keep
    approvals across processes; the default InMemorySaver is fine for quick tests."""

    base_model = get_model()
    by_name = {tool.name: tool for tool in tools}
    all_tool_names = sorted(by_name)
    planner = get_model().with_structured_output(TurnPlan, include_raw=True)
    decider = get_model().with_structured_output(AccessDecision)
    bound_cache: dict[tuple, object] = {}

    # The chosen names become the schemas bound to this model call.
    def model_for(names: list[str]):
        key = tuple(sorted(n for n in names if n in by_name))
        if key not in bound_cache:
            bound_cache[key] = (
                base_model.bind_tools([by_name[name] for name in key]) if key else base_model
            )
        return bound_cache[key]

    # 1. PLAN AND SELECT ----------------------------------------------------------
    async def plan_turn(state: WebexState) -> dict:
        result = await planner.ainvoke(planner_messages(state))
        plan = result["parsed"] or TurnPlan(current_intent="other", requires_tools=True)
        return {"plan": plan.model_dump()}

    def select(state: WebexState) -> dict:
        """Deterministic: the model says what the turn is ABOUT, code decides what it may touch."""
        chosen = select_tools(TurnPlan(**state["plan"]))
        if chosen is None:  # fail open for READS only — never release a write this way
            chosen = [n for n in all_tool_names if n not in WRITE_TOOLS]
        return {"loadout": chosen}

    # 2. MODEL ---------------------------------------------------------------------
    async def call_model(state: WebexState) -> dict:
        plan = TurnPlan(**state["plan"])
        response = await model_for(state["loadout"]).ainvoke(answer_messages(state, plan))
        return {"messages": [response]}

    def route(state: WebexState) -> str:
        calls = state["messages"][-1].tool_calls or []
        if any(c["name"] == GATED_TOOL for c in calls):
            return "review"
        return "tools" if calls else "decide"

    # 3. HUMAN APPROVAL ------------------------------------------------------------
    def human_review(state: WebexState) -> Command[Literal["tools", "model"]]:
        last = state["messages"][-1]
        gated = [c for c in last.tool_calls if c["name"] == GATED_TOOL]

        # interrupt() suspends the graph HERE; Command(resume=...) resumes on this line.
        decision = interrupt({
            "question": "Approve this access request?",
            "requests": [c["args"] for c in gated],
        })
        approved = bool(decision.get("approved"))
        record = {
            "status": "approved" if approved else "rejected",
            "reason": decision.get("reason") or "",
            "requests": [c["args"] for c in gated],
        }
        if approved:
            return Command(goto="tools", update={"approval": record})

        reason = record["reason"] or "no reason given"
        denials = [
            ToolMessage(content=f"DENIED by approver: {reason}", tool_call_id=c["id"])
            for c in last.tool_calls
        ]
        return Command(goto="model", update={"messages": denials, "approval": record})

    # 4. STRUCTURED RESULT (new) --------------------------------------------------
    async def decide(state: WebexState) -> dict:
        approval = state.get("approval") or {}
        messages = [
            SystemMessage(DECIDE_PROMPT),
            HumanMessage(
                "Transcript:\n" + render_transcript(state["messages"], tool_chars=1500)
                + f"\n\nHuman approval recorded by the workflow: {approval.get('status', 'not_requested')}"
            ),
        ]
        result: AccessDecision = await decider.ainvoke(messages)
        # The approval is a fact the graph owns, not something the model may restate.
        result.approval = approval.get("status", "not_requested")
        return {"decision": result.model_dump()}

    # 5. WIRING -------------------------------------------------------------------
    graph = StateGraph(WebexState)
    graph.add_node("plan", plan_turn)
    graph.add_node("select", select)
    graph.add_node("model", call_model)
    graph.add_node("review", human_review)
    graph.add_node("tools", ToolNode(tools))
    graph.add_node("decide", decide)

    graph.add_edge(START, "plan")
    graph.add_edge("plan", "select")
    graph.add_edge("select", "model")
    graph.add_conditional_edges(
        "model", route, {"review": "review", "tools": "tools", "decide": "decide"}
    )
    graph.add_edge("tools", "model")
    graph.add_edge("decide", END)

    # Milestone 1 — the instrumentation, in full: bind the Langfuse callback to the
    # compiled graph, so every invocation (including the resume after an interrupt) is
    # traced without the caller passing anything.
    return graph.compile(checkpointer=checkpointer or InMemorySaver()).with_config(
        {"callbacks": [CallbackHandler()]}
    )
