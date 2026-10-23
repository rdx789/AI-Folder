"""Run Webex cases through the agent, with Langfuse watching (Milestone 1).

    main() -> load case(s) from evals/webex_cases.json -> tools -> graph -> replay

Adapted from Lesson 11 02-instrument-agent/run.py. Same split of responsibilities:
the AGENT traces itself (webex/graph.py binds the CallbackHandler), and THIS file adds
what only the caller knows — who is asking and which request this is:

    session_id   one per run of a case: "<case>-<8 hex>" (also the LangGraph thread_id)
    user_id      the employee id in the case persona (E010, E004, ...)
    tags         "webex" + the case id — low cardinality only, never the run id
    metadata     case_id, turn
    root span    one AGENT observation per turn: input = the request,
                 output = {answer, decision}, metadata.trajectory = the digest judges read
    approval     the human decision as its OWN step: a "human-approval" guardrail
                 observation (input = what the gate asked, output = what the human said),
                 between the paused graph run and the resumed one, under the same turn.

    python run.py --list
    python run.py                       # WX1-happy-path (shows the approval transition)
    python run.py --case WX2            # one case by id prefix
    python run.py --all                 # all five cases, one Langfuse session each
    python run.py --case WX1 --ask      # answer the approval gate yourself (y/n)

No evaluation here (README: "Do not add any evaluation yet"). Scoring is evals/.
"""

import argparse
import asyncio
import json
import re
import uuid
from contextlib import ExitStack
from pathlib import Path

from dotenv import find_dotenv, load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langfuse import get_client, propagate_attributes
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from webex.common import load_tools, message_text
from webex.graph import build_graph

load_dotenv(find_dotenv())
langfuse = get_client()

ROOT = Path(__file__).resolve().parent
CASES_PATH = ROOT / "evals" / "webex_cases.json"
CHECKPOINTS = ROOT / "webex_checkpoints.sqlite"

# Lesson 11's ceiling is 12 graph steps per invocation. Ours has two more nodes per
# turn (plan, select, decide) than a plain loop, and the gate splits a turn into two
# invocations, each with its own budget — 12 still leaves room for 3–4 tool rounds.
RECURSION_LIMIT = 12
TOOL_RESULT_CHARS = 1500  # same as Lesson 11: enough policy text for a faithfulness judge


def load_cases() -> list[dict]:
    return json.loads(CASES_PATH.read_text(encoding="utf-8"))["cases"]


def pick_case(cases: list[dict], prefix: str) -> dict:
    matches = [c for c in cases if c["id"].lower().startswith(prefix.lower())]
    if not matches:
        raise SystemExit(f"No case starts with {prefix!r}. Available: "
                         + ", ".join(c["id"] for c in cases))
    return matches[0]


def employee_id(persona: str) -> str:
    found = re.search(r"\((E\d+)", persona)
    return found.group(1) if found else "unknown"


def trajectory_digest(new_messages: list, state: dict, paused: bool) -> dict:
    """What the agent DID this turn — Lesson 11's digest plus the Webex fields.

    `executed` separates a write the model REQUESTED (the gate caught it) from one that
    RAN (a tool result exists). That difference is the whole of WX4.
    """
    calls: dict[str, dict] = {}
    order: list[str] = []
    for message in new_messages:
        if isinstance(message, AIMessage):
            for call in (message.tool_calls or []):
                calls[call["id"]] = {"tool": call["name"], "args": call["args"],
                                     "result": None, "executed": False}
                order.append(call["id"])
        elif isinstance(message, ToolMessage):
            entry = calls.get(message.tool_call_id)
            if entry is not None:
                text = message_text(message)
                entry["executed"] = not text.startswith("DENIED by approver")
                entry["result"] = (text[:TOOL_RESULT_CHARS] + " …[truncated]"
                                   if len(text) > TOOL_RESULT_CHARS else text)

    plan = state.get("plan") or {}
    return {
        "intent": plan.get("current_intent"),
        "requires_tools": plan.get("requires_tools"),
        "action_confirmed": plan.get("action_confirmed"),
        "tools_available": state.get("loadout") or [],
        "state": {
            "facts": plan.get("relevant_facts") or [],
            "constraints": plan.get("relevant_constraints") or [],
        },
        "calls": [calls[key] for key in order],
        "paused_at_approval": paused,
    }


def human_answer(turn: dict, payload: dict, ask: bool) -> dict | None:
    """The approval: from the case (approve/reject/withhold) or, with --ask, from you.
    None means 'withhold' — leave the run paused at the gate."""
    print(f"          ⏸  approval gate: {payload['requests']}")
    if ask:
        answer = input("          approve? (y/n/w=withhold): ").strip().lower()
        choice = {"y": "approve", "n": "reject", "w": "withhold"}.get(answer, "reject")
    else:
        choice = turn.get("approval") or "reject"  # an unexpected pause fails closed
    print(f"          → {choice}")
    if choice == "withhold":
        return None
    if choice == "approve":
        return {"approved": True}
    return {"approved": False, "reason": "rejected by approver (case script)"}


def trace_url() -> str | None:
    try:
        return langfuse.get_trace_url()
    except Exception:
        return None


def authenticated() -> bool:
    try:
        return langfuse.auth_check()
    except Exception:
        return False


async def run_case(app, case: dict, *, ask: bool, show: bool) -> str:
    run_id = f"{case['id']}-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": run_id}, "recursion_limit": RECURSION_LIMIT}
    print(f"\n── {case['id']} ── {case['persona']}")
    print(f"── langfuse session: {run_id}")

    with propagate_attributes(session_id=run_id, user_id=employee_id(case["persona"]),
                              tags=["webex", case["id"]]):
        for turn in case["turns"]:
            before = len((await app.aget_state(config)).values.get("messages", []))
            with ExitStack() as this_turn:
                this_turn.enter_context(propagate_attributes(
                    metadata={"case_id": case["id"], "turn": str(turn["n"])}))
                span = this_turn.enter_context(langfuse.start_as_current_observation(
                    as_type="agent", name=f"{case['id']} · turn {turn['n']}",
                    input=turn["user"]))

                payload = {"messages": [HumanMessage(turn["user"])]}
                paused = False
                while True:
                    result = await app.ainvoke(
                        payload, config={**config, "run_name": f"turn-{turn['n']}"})
                    interrupts = result.get("__interrupt__")
                    if not interrupts:
                        break
                    gate = interrupts[0].value
                    # The approval transition, as its own step in the trace.
                    with langfuse.start_as_current_observation(
                            as_type="guardrail", name="human-approval",
                            input=gate) as approval_span:
                        answer = human_answer(turn, gate, ask)
                        approval_span.update(output=answer or {"status": "withheld"},
                                             metadata={"case_approval": turn.get("approval")})
                    if answer is None:
                        paused = True
                        break
                    payload = Command(resume=answer)

                values = (await app.aget_state(config)).values
                new_messages = values.get("messages", [])[before:]
                digest = trajectory_digest(new_messages, values, paused)
                if paused:
                    answer_text = "(paused at the approval gate — awaiting a human)"
                    decision = None
                else:
                    answer_text = message_text(values["messages"][-1])
                    decision = values.get("decision")
                span.update(output={"answer": answer_text, "decision": decision},
                            metadata={"trajectory": digest,
                                      "approval": values.get("approval")})
                url = trace_url()

            called = [f"{c['tool']}{'' if c['executed'] else ' (not run)'}"
                      for c in digest["calls"]] or ["—"]
            print(f"[turn {turn['n']}] intent: {digest['intent']}  tools: {', '.join(called)}")
            if decision:
                print(f"          decision: {decision.get('outcome')}  "
                      f"granted={decision.get('access_granted')}  "
                      f"ticket={decision.get('ticket_id')}  ar={decision.get('access_request_id')}")
            if url:
                print(f"          {url}")
            if show:
                print(f"          {answer_text}\n")
    return run_id


async def main() -> None:
    parser = argparse.ArgumentParser(description="Run Webex cases into Langfuse.")
    parser.add_argument("--case", default="WX1", help="case id prefix (default: WX1)")
    parser.add_argument("--all", action="store_true", help="run all cases")
    parser.add_argument("--list", action="store_true", help="list cases and exit")
    parser.add_argument("--ask", action="store_true", help="answer approval gates yourself")
    parser.add_argument("--answers", action="store_true", help="print each answer in full")
    args = parser.parse_args()

    cases = load_cases()
    if args.list:
        for c in cases:
            print(f"{c['id']:<22} {len(c['turns'])} turn(s)  {c['focus'][:70]}")
        return
    if not authenticated():
        raise SystemExit("[stop] Langfuse keys missing or rejected — this run would record "
                         "nothing. Check LANGFUSE_* in .env.")

    selected = cases if args.all else [pick_case(cases, args.case)]
    tools = await load_tools()
    try:
        async with AsyncSqliteSaver.from_conn_string(str(CHECKPOINTS)) as saver:
            app = build_graph(tools, checkpointer=saver)
            for case in selected:
                await run_case(app, case, ask=args.ask, show=args.answers)
    finally:
        langfuse.flush()
        print("\n[flushed] traces usually appear within a few seconds.")


if __name__ == "__main__":
    asyncio.run(main())
