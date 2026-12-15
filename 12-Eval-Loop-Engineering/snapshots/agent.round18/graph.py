"""The NovaOps agent, supplied from Lesson 10 Stage 3 — and now completely silent.

    START -> needs distillation? -> distil -> plan -> select -> model -> tools
                | no                         ^
                +----------------------------+

Compare this with Lesson 10's `03-history-distillation/graph.py` and the diff is
almost entirely DELETION: every `tracing.trace(...)`, `tracing.update(...)` and
`METER.note(...)` call is gone, along with the `tracing.tool_node` wrapper and the
`--trace` flag. Lesson 10 hand-built its own observability, threaded through every
node, and it worked — on one machine, for one developer, printing to one terminal.

All of that hand-rolled observability is replaced by THREE LINES in this file: the
`CallbackHandler` import, and the `.with_config(...)` on the last line of
`build_graph`. That is the whole of it. You get back everything just deleted — plus
per-node timings, token counts, cost, and a shareable URL — and you get it for every
caller, because the compiled graph carries its own instrumentation.

**Trade-off:** binding the callback here means nobody can forget to instrument, and it
means this file now imports Langfuse. An agent that traces itself is no longer a pure
piece of application code: build it in a unit test and the observability dependency
comes with it. The alternative is passing `callbacks` at each call site, which keeps
the agent clean and relies on every caller remembering. This lab takes the first
trade; production systems mostly do too.

Read the `add_node` calls at the bottom before you open your first trace. Those six
names — `distil`, `plan`, `select`, `model`, `rearm`, `tools` — are exactly the span
names you will be clicking on, so this file is the map for the trace tree.
"""

import asyncio
import json
import logging
import re
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, ToolMessage
from langfuse.langchain import CallbackHandler
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from agent import (
    MAX_TOOL_ROUNDS,
    ConversationMemory,
    StructuredOutputError,
    TurnPlan,
    WRITE_TOOLS,
    answer_messages,
    call_with_retry,
    distiller_messages,
    get_model,
    memory_is_safe,
    needs_distillation,
    parse_with_repair,
    planner_messages,
    recent_turns,
    memory_is_stale,
    asks_for_current_state,
    forced_tool,
    message_authorises_write,
    message_text,
    select_tools,
)


# 1. GRAPH STATE -------------------------------------------------------------

# The state still shows which Lesson 10 stage added each field.
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]  # Stage 0: complete conversation
    plan: dict                              # Stage 1: current context plan
    loadout: list[str]                      # Stage 2: tools visible this turn
    rearmed: bool                           # Stage 2: fallback already used?
    fresh: bool                             # Round 13/15: message asks for the CURRENT state
    force_tool: str | None                  # Round 15: tool the retry must call, or None
    memory: dict                            # Stage 3: durable structured memory
    distilled_upto: int                     # Stage 3: memory/history boundary
    degraded: str                           # Lesson 12: a fallback fired, and why


def completed_tool_rounds(messages: list) -> int:
    """Tool rounds this turn has already run: model responses that asked for tools.

    Called from `route` while the LAST message is the model's new tool request, so that
    one is left out. A response that asks for three tools at once is ONE round — the
    old count used ToolMessages, so it counted that as three.
    """
    turn = recent_turns(messages, keep=1)
    return sum(1 for m in turn[:-1] if isinstance(m, AIMessage) and m.tool_calls)


def close_tool_budget(last) -> list:
    """End a turn that reached MAX_TOOL_ROUNDS without leaving the conversation broken.

    The model's last message still requests tools. Ending on it would leave tool calls
    with no result, and the model API rejects the NEXT turn for that. So every pending
    call gets a ToolMessage, and the turn gets a truthful closing answer — no extra model
    call, so it costs nothing and cannot loop again.
    """

    skipped = [
        ToolMessage(content=f"skipped: tool budget of {MAX_TOOL_ROUNDS} rounds reached",
                    tool_call_id=call["id"], name=call["name"])
        for call in (getattr(last, "tool_calls", None) or [])
    ]
    return skipped + [AIMessage(content=(
        f"I stopped after {MAX_TOOL_ROUNDS} rounds of tool lookups without finishing this "
        "request. Please narrow the question, or tell me to continue."
    ))]


def safe_last_message(state: dict):
    """The newest message, or None for an empty list (e.g. after a checkpoint restore)."""

    messages = state.get("messages") or []
    return messages[-1] if messages else None


class TurnInProgress(Exception):
    """This thread already has a turn running."""


# One lock per RUNNING conversation: run_turn removes it when the turn ends, so the dict
# does not grow with every conversation ever seen. In-process only — several workers
# would need a shared lock (DB/Redis).
_turn_locks: dict[str, asyncio.Lock] = {}


async def run_turn(app, thread_id: str, message: str, config: dict | None = None):
    """One turn per thread. A second concurrent turn is rejected, never queued, so it
    cannot run under a write loadout the first turn's confirmation unlocked."""

    lock = _turn_locks.setdefault(thread_id, asyncio.Lock())
    if lock.locked():
        raise TurnInProgress(f"thread {thread_id!r} already has a turn running")
    config = config or {}
    config = {**config, "configurable": {**config.get("configurable", {}), "thread_id": thread_id}}
    try:
        async with lock:  # released on success and on exception
            return await app.ainvoke({"messages": [HumanMessage(message)]}, config)
    finally:
        # Drop this conversation's lock once its turn is over. Safe because a second turn
        # is rejected, never queued, so nobody waits on it; and nothing awaits between the
        # release above and this line, so no other turn can slip in. `is lock` deletes only
        # our own entry.
        if _turn_locks.get(thread_id) is lock and not lock.locked():
            del _turn_locks[thread_id]


def used_tool_this_turn(messages: list) -> bool:
    """The fallback check: did any tool run since the user's last message?"""

    return any(
        isinstance(message, ToolMessage)
        for message in recent_turns(messages, keep=1)
    )


# Lever A: look the named person up in code, on an authorised write turn only.
# S4 t8 failed because the model asked the user for an id it could have looked up.
_NOT_A_NAME = {"her", "his", "him", "them", "the", "this", "that", "a", "an", "me", "us", "it"}
_NAME_AFTER_FOR = re.compile(r"\bfor\s+([a-z][\w'-]*\s+[a-z][\w'-]*)", re.IGNORECASE)
_NAME_POSSESSIVE = re.compile(r"\b([a-z][\w-]*\s+[a-z][\w-]*)['\u2019]s\b", re.IGNORECASE)
RESOLVE_TIMEOUT = 10  # seconds; a local MCP lookup answers in milliseconds, so this only bounds a hang


def extract_person_names(text: str) -> list[str]:
    """Candidate full names ("... for Rachel Stein", "Rachel Stein's ..."). Guesses only:
    resolve_person accepts one only if the directory has an employee with exactly that name."""

    found: list[str] = []
    for pattern in (_NAME_AFTER_FOR, _NAME_POSSESSIVE):
        for match in pattern.findall(text or ""):
            first = match.split()[0].lower()
            if first not in _NOT_A_NAME and match not in found:
                found.append(match)
    return found


async def resolve_person(text: str, loadout: list[str], lookup, timeout: float = RESOLVE_TIMEOUT) -> list:
    """The messages for a get_employee lookup done in code, or [] when there is nothing to add.

    Runs only when the write tool and the lookup tool are both in the loadout, so it can
    never release a write. An exact full-name match counts; a partial match is dropped. Two
    people with that exact name are both returned, for the model to ask about. A failing or
    hanging lookup adds nothing and the turn goes on as before."""

    if "create_access_request" not in loadout or "get_employee" not in loadout:
        return []
    for index, name in enumerate(extract_person_names(text)):
        try:
            rows = await asyncio.wait_for(lookup(name), timeout)
        except Exception as exc:  # flaky MCP call: the model can still ask the user
            logging.warning("resolve_person: get_employee(%r) failed: %s", name, exc)
            return []
        exact = [r for r in rows if str(r.get("full_name", "")).lower() == name.lower()]
        if exact:
            call_id = f"resolve-{index}"
            call = {"name": "get_employee", "args": {"query": name}, "id": call_id, "type": "tool_call"}
            return [
                AIMessage(content="", tool_calls=[call]),
                ToolMessage(content=json.dumps(exact), tool_call_id=call_id, name="get_employee"),
            ]
    return []


def build_graph(tools: list):
    base_model = get_model()
    by_name = {tool.name: tool for tool in tools}
    all_tool_names = sorted(by_name)
    planner = get_model().with_structured_output(TurnPlan, include_raw=True)
    distiller = get_model().with_structured_output(ConversationMemory, include_raw=True)
    bound_cache: dict[tuple, object] = {}

    def model_for(names: list[str], force: str | None = None):
        key = (tuple(sorted(names)), force)
        if key not in bound_cache:
            bound_cache[key] = (
                base_model.bind_tools(
                    [by_name[name] for name in key[0]],
                    **({"tool_choice": force} if force else {}),
                )
                if key[0]
                else base_model
            )
        return bound_cache[key]

    # 2. DISTIL DURABLE MEMORY -----------------------------------------------
    async def distil(state: AgentState) -> dict:
        try:
            updated = await parse_with_repair(
                distiller, distiller_messages(state), ConversationMemory
            )
        except StructuredOutputError as exc:
            # Keep old memory and raw history, but say so in state so a trace shows it.
            return {"degraded": f"distil: {exc}"}

        # Use new memory only after the safety check passes.
        if not memory_is_safe(state.get("memory") or {}, updated):
            # Preserve old memory and raw history. The safe failure mode is Stage 2 cost.
            return {"degraded": "distil: new memory rejected by memory_is_safe"}

        # Note what this does NOT do: it never deletes a message. Distillation changes
        # what gets SENT, and the raw history stays in state — so a summary that loses
        # something costs tokens on the next turn rather than costing the evidence.
        return {
            "memory": updated.model_dump(),
            "distilled_upto": len(state["messages"]),
        }

    # 3. PLAN, SELECT, ANSWER, FALL BACK -------------------------------------
    async def plan_turn(state: AgentState) -> dict:
        try:
            plan = await parse_with_repair(planner, planner_messages(state), TurnPlan)
        except StructuredOutputError as exc:
            # The default is still read-only (see select), but it is recorded as a fallback.
            fallback = TurnPlan(current_intent="other", requires_tools=True)
            return {"plan": fallback.model_dump(), "degraded": f"plan_turn: {exc}"}
        return {"plan": plan.model_dump()}

    def select(state: AgentState) -> dict:
        """The one node in the graph that spends no model call — deterministic code,
        not the model, decides which tools the turn may touch."""

        plan = TurnPlan(**state["plan"])
        fresh = asks_for_current_state(message_text(state["messages"][-1]))
        chosen = select_tools(
            plan,
            stale=memory_is_stale(state["messages"], plan.current_intent),
            # Round 10: the write also needs a go-ahead in the user's own words.
            authorised=message_authorises_write(message_text(state["messages"][-1])),
            # Round 13: a request for the current state overrules requires_tools=False.
            fresh=fresh,
        )
        # Lesson 12 fix (made by hand, outside the loop): `None` means "all READ tools"
        # (see select_tools), but this used to hand over the full catalogue, write tool
        # included. Any turn the planner called `other` with requires_tools=True — and
        # plan_turn's own parse-failure default is exactly that — saw
        # create_access_request without action_confirmed. Same filter as `rearm`.
        loadout = (
            [name for name in all_tool_names if name not in WRITE_TOOLS]
            if chosen is None else chosen
        )
        return {"loadout": loadout, "rearmed": False, "fresh": fresh, "force_tool": None}

    async def lookup_employee(query: str) -> list[dict]:
        """get_employee through the bound MCP tool; its result is a list of text blocks."""
        result = await by_name["get_employee"].ainvoke({"query": query})
        if isinstance(result, str):
            result = [result]
        rows: list[dict] = []
        for block in result:
            parsed = json.loads(block["text"] if isinstance(block, dict) else block)
            rows.extend(parsed if isinstance(parsed, list) else [parsed])
        return rows

    async def resolve(state: AgentState) -> dict:
        """No model call: on an authorised write turn, look the named person up first."""
        if "get_employee" not in by_name:
            return {}
        added = await resolve_person(
            message_text(state["messages"][-1]), state["loadout"], lookup_employee
        )
        return {"messages": added} if added else {}

    async def call_model(state: AgentState) -> dict:
        plan = TurnPlan(**state["plan"])
        response = await call_with_retry(
            model_for(state["loadout"], state.get("force_tool")), answer_messages(state, plan)
        )
        # One forced call only: after the tool runs, the model answers in its own words.
        return {"messages": [response], "force_tool": None}

    def rearm(state: AgentState) -> dict:
        """Three moves: reopen the read tools but never a write, guard against a second
        retry, and delete the answer that was produced without the lookup."""

        allowed = [
            name
            for name in all_tool_names
            if name not in WRITE_TOOLS or name in state["loadout"]
        ]
        plan = TurnPlan(**state["plan"])
        return {
            "loadout": allowed,
            "force_tool": forced_tool(plan.current_intent, allowed),
            "rearmed": True,
            "messages": [RemoveMessage(id=state["messages"][-1].id)],
        }

    def route(state: AgentState) -> str:
        """Distillation does not disturb this: the fallback check reads only the
        CURRENT turn, which is never distilled away."""

        last = safe_last_message(state)
        if last is None:
            return END
        if last.tool_calls:
            # Declared cap: stop here instead of letting GraphRecursionError crash the run.
            rounds = completed_tool_rounds(state["messages"])
            return "tool_budget" if rounds >= MAX_TOOL_ROUNDS else "tools"

        plan = TurnPlan(**state["plan"])
        lookup_was_missed = (
            (plan.requires_tools or state.get("fresh"))
            and not state["rearmed"]
            and not used_tool_this_turn(state["messages"])
        )
        return "rearm" if lookup_was_missed else END

    # 4. GRAPH WIRING ---------------------------------------------------------
    graph = StateGraph(AgentState)
    graph.add_node("distil", distil)
    graph.add_node("plan", plan_turn)
    graph.add_node("select", select)
    graph.add_node("resolve", resolve)
    graph.add_node("model", call_model)
    graph.add_node("rearm", rearm)
    graph.add_node("tools", ToolNode(tools))
    graph.add_node(
        "tool_budget",
        lambda state: {"messages": close_tool_budget(safe_last_message(state))},
    )

    # Distillation costs nothing until a threshold is crossed.
    graph.add_conditional_edges(
        START,
        lambda state: "distil" if needs_distillation(state) else "plan",
        {"distil": "distil", "plan": "plan"},
    )
    graph.add_edge("distil", "plan")
    graph.add_edge("plan", "select")
    graph.add_edge("select", "resolve")
    graph.add_edge("resolve", "model")
    graph.add_conditional_edges(
        "model",
        route,
        {"tools": "tools", "rearm": "rearm", "tool_budget": "tool_budget", END: END},
    )
    graph.add_edge("rearm", "model")
    graph.add_edge("tools", "model")
    graph.add_edge("tool_budget", END)

    # The instrumentation, in full. `with_config` binds the Langfuse callback to the
    # compiled graph, so every node, model call and tool call is exported without any
    # caller passing anything. LangGraph returns a CompiledStateGraph from with_config
    # (not a plain RunnableBinding), so `get_state` and the rest still work.
    return graph.compile(checkpointer=InMemorySaver()).with_config(
        {"callbacks": [CallbackHandler()]}
    )


__all__ = ["AgentState", "build_graph"]
