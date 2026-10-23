"""Smoke test: one Webex conversation, end to end, with the approval gate.

    python server/server.py                      # terminal 1 (port 9877)
    python smoke_test.py                         # terminal 2, asks y/n at the gate
    python smoke_test.py --approve n             # non-interactive: reject
    python smoke_test.py --thread webex-E010-1   # reuse a thread (approval persists)
    python smoke_test.py "go ahead and file it" --thread webex-E010-1   # a second turn

Checkpoints go to webex_checkpoints.sqlite (interrupt/resume run loop, persistent saver).
"""

import argparse
import asyncio
import json
import uuid

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from webex.common import load_tools, message_text
from webex.graph import build_graph

RACHEL = (
    "I'm Rachel Stein (E010). I joined Customer Success and need Webex access. "
    "Webex says my account is not licensed."
)


def ask_human(payload: dict, preset: str | None) -> dict:
    """Terminal prompt for one approval interrupt."""
    print("\n⏸  APPROVAL NEEDED —", payload["question"])
    for req in payload["requests"]:
        print(f"     {req}")
    answer = preset or input("     approve? (y/n): ")
    if answer.strip().lower() in {"y", "yes"}:
        return {"approved": True}
    reason = "rejected by smoke test" if preset else input("     reason: ").strip()
    return {"approved": False, "reason": reason}


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--thread", default=None, help="thread_id; default: new one")
    ap.add_argument("--approve", choices=["y", "n"], default=None)
    args = ap.parse_args()

    question = " ".join(args.question).strip() or RACHEL
    thread_id = args.thread or f"webex-E010-{uuid.uuid4().hex[:6]}"
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 25}

    tools = await load_tools()
    async with AsyncSqliteSaver.from_conn_string("webex_checkpoints.sqlite") as saver:
        app = build_graph(tools, checkpointer=saver)
        print(f"thread: {thread_id}\nYou: {question}")
        payload = {"messages": [HumanMessage(question)]}
        while True:
            result = await app.ainvoke(payload, config=config)
            interrupts = result.get("__interrupt__")
            if not interrupts:
                break
            payload = Command(resume=ask_human(interrupts[0].value, args.approve))

        plan = result.get("plan", {})
        print(f"\nintent: {plan.get('current_intent')}   loadout: {result.get('loadout')}")
        tools_called = [
            c["name"] for m in result["messages"] for c in (getattr(m, "tool_calls", None) or [])
        ]
        print(f"tools called (whole thread): {tools_called}")
        print(f"approval: {result.get('approval')}")
        print(f"\nAssistant:\n{message_text(result['messages'][-1])}")
        print("\nAccessDecision:")
        print(json.dumps(result.get("decision"), indent=2))
        assert result["decision"]["access_granted"] is False


if __name__ == "__main__":
    asyncio.run(main())
