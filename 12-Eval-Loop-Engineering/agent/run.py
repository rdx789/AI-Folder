"""Replay a prepared NovaOps session through the agent, with Langfuse watching.

    main() -> load the session -> discover the tools -> build the graph -> replay it

This is the lab's front end. It has no UI: it replays one of the eight prepared
conversations in `data/sessions.json` on a single thread, because traces are only
comparable run to run if the input never changes. In a real product this file is your
chat endpoint, and everything it does with Langfuse below, it would do there.

**The instrumentation is not in this file.** The agent traces itself: `graph.py` binds
a Langfuse callback to the compiled graph in three lines, so everything below invokes
it exactly as it would an uninstrumented agent — no `callbacks` anywhere in the config.
Read `build_graph`'s last line before you read this one.

What that buys, per turn, with nothing written here:

    the graph run                     -> a trace
    each node (distil/plan/model/...) -> a nested span, timed
    each Bedrock call                 -> a generation with prompt, response,
                                         token counts, and cost once the model
                                         is priced in Langfuse (setup step 6)
    each MCP tool call                -> a span with its arguments and its result

**Trade-off:** the callback exports the LangChain/LangGraph objects it is handed, so
what you see is the *framework's* view of the run. That is why it is nearly free —
and why anything the framework does not model (your distillation threshold, whether a
rejected memory was rejected) will not appear on its own.

What IS in this file is the other half of the job: request identity. Only the caller
knows this is turn 7 of S5 for employee E004, so the session id, the per-turn root
span, the printed link and the final flush all live here. Tracing belongs to the agent;
knowing WHICH conversation is being traced belongs to whoever started it.

    python 02-instrument-agent/run.py                      # 12-turn Maya session
    python 02-instrument-agent/run.py --turns 3            # a quick first trace
    python 02-instrument-agent/run.py --session S5 --answers   # the one that fails
    python 02-instrument-agent/run.py --turns 1 --bare         # the three lines alone
"""

import argparse
import asyncio
import json
import re
import os
import uuid
from contextlib import ExitStack
from pathlib import Path

from dotenv import find_dotenv, load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langfuse import get_client, propagate_attributes
from langgraph.errors import GraphRecursionError

from agent import load_tools, message_text
from graph import build_graph, run_turn

load_dotenv(find_dotenv())

# Reads LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY / LANGFUSE_BASE_URL from .env. With
# no keys the client becomes a no-op rather than raising — the agent runs perfectly
# and exports nothing, which is an easy failure to miss. Hence the check in main().
langfuse = get_client()

# Lesson 12 moved this agent into its own folder, so the data root is now beside
# run.py rather than one level up. Nothing else in the agent changed.
AGENT_DIR = Path(__file__).resolve().parent
SESSIONS_PATH = AGENT_DIR / "data" / "sessions.json"

# One turn's model↔tools cycle is bounded. LangGraph's default is generous, and a
# degenerate turn will happily loop the ReAct cycle dozens of times — one such turn
# burned 1.2M tokens while Lesson 10 was being built. Every legitimate turn here
# finishes in at most five model calls. The ceiling must still sit ABOVE the tool cap's
# worst path (15 steps with distillation and a rearm — see MAX_TOOL_ROUNDS in agent.py),
# or the cap never fires; 16 leaves one step of margin (homework round 8, topic 4b).
RECURSION_LIMIT = 16


def load_session(prefix: str) -> dict:
    """Return the first prepared session whose id starts with `prefix` (default S2)."""

    sessions = json.loads(SESSIONS_PATH.read_text(encoding="utf-8"))["sessions"]
    matches = [s for s in sessions if s["id"].lower().startswith(prefix.lower())]
    if not matches:
        available = ", ".join(s["id"] for s in sessions)
        raise SystemExit(f"No session starts with {prefix!r}. Available: {available}")
    return matches[0]


def employee_id(persona: str) -> str:
    """Pull 'E004' out of 'Sara Ben-David (E004, People Operations Lead) — ...'.

    Langfuse's `user_id` wants your domain's identity for whoever is talking to the
    agent, not a session key — that is what makes "show me every trace for E004" a
    one-click filter later.
    """

    found = re.search(r"\((E\d+)", persona)
    return found.group(1) if found else "unknown"


# A tool result is a policy document, not a value. A faithfulness judge has to check
# claims against it, so the excerpt has to carry the substance — Lesson 10 truncated at
# this same 1500 for the same reason. Every character beyond it is prompt cost on every
# judged turn, on three judges.
TOOL_RESULT_CHARS = 1500


PLAN_LOG = Path(os.environ.get("NOVAOPS_PLAN_LOG") or Path(__file__).resolve().parent.parent / "plan_log.jsonl")


def log_plan(run_id: str, session_id: str, turn_no: int, digest: dict) -> None:
    """One line per turn on local disk: what the planner decided and which tools ran.

    inspect_plan.py used to read this back from Langfuse, whose observation API returns
    only part of an old run's turn spans (one turn in a dozen, whole sessions missing).
    A local line cannot be sampled away. Logging only: it never touches the agent."""

    line = {
        "run": run_id, "session": session_id, "turn": turn_no,
        "intent": digest.get("intent"), "requires_tools": bool(digest.get("requires_tools")),
        "offered": len(digest.get("tools_available") or []),
        "called": [call.get("tool") for call in digest.get("calls") or []],
    }
    try:
        with PLAN_LOG.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(line) + "\n")
    except OSError as exc:  # a full disk must not fail an eval turn
        print(f"[warn] plan log not written ({PLAN_LOG}): {exc}")


def trajectory_digest(new_messages: list, state: dict) -> dict:
    """What the agent DID this turn — calls, arguments, results, and the plan behind them.

    This exists for one reason: a Langfuse evaluation rule judges ONE object and reads
    only that object's own fields. The tool calls are already in the trace as their own
    observations, but they sit BESIDE this span, not inside it, so a server-side judge
    pointed here cannot see them. Anything such a judge must reason about has to be ON
    the thing it judges.

    **Trade-off:** this duplicates onto the span data the trace already holds, and the
    duplicate is truncated, so it is strictly worse evidence than the trace itself. What
    it buys is a judge that runs continuously on Langfuse without you. Scoring from
    outside (exercise 03) reads the untruncated originals and needs none of this — which
    is the honest reason to prefer it whenever a check does not need to be continuous.
    """

    calls: dict[str, dict] = {}
    order: list[str] = []
    for message in new_messages:
        if isinstance(message, AIMessage):
            for call in (message.tool_calls or []):
                calls[call["id"]] = {"tool": call["name"], "args": call["args"], "result": None}
                order.append(call["id"])
        elif isinstance(message, ToolMessage):
            entry = calls.get(message.tool_call_id)
            if entry is not None:
                text = message_text(message)
                entry["result"] = (
                    text[:TOOL_RESULT_CHARS] + " …[truncated]"
                    if len(text) > TOOL_RESULT_CHARS
                    else text
                )

    # The plan and loadout come straight off the returned state — ainvoke hands back the
    # final AgentState, so the planner's decision needs no digging out of a span.
    plan = state.get("plan") or {}
    return {
        "intent": plan.get("current_intent"),
        "requires_tools": plan.get("requires_tools"),
        "tools_available": state.get("loadout") or [],
        # What earlier turns established, as the planner carried it into this one. The
        # judges need it for two different reasons: a fact or rule the USER supplied has
        # no tool result behind it, so without this a correct answer that repeats it
        # scores as invented — Lesson 10 hit exactly that on four turns. And a
        # constraint still in force is what `correctness` grades against.
        #
        # **Trade-off:** this is the AGENT's view of the session, not the session. If
        # the planner dropped a constraint, the judge grades against the lossy copy and
        # cannot see the omission. Exercise 03 still catches the damage downstream.
        "state": {
            "facts": plan.get("relevant_facts") or [],
            "constraints": plan.get("relevant_constraints") or [],
        },
        "calls": [calls[key] for key in order],
    }


def trace_url() -> str | None:
    """The link to the trace being recorded right now; call inside a root span.

    With no argument this reads the SDK's current span. It resolves your project id
    over the API on first use and caches it, so a transient failure here should never
    take down a twelve-turn run — hence the swallowed exception, which is right for a
    printed convenience link and would be wrong for anything the run depends on.
    """

    try:
        return langfuse.get_trace_url()
    except Exception:
        return None


def authenticated() -> bool:
    """Whether traces would actually reach a project; 01-langfuse-setup/01-connect-langfuse.py says why not.

    `auth_check()` RAISES on rejected credentials rather than returning False, which
    is why this is a `try` and not a one-liner.
    """

    try:
        return langfuse.auth_check()
    except Exception:
        return False


async def replay_session(app, session: dict, *, turns: int, answers: bool,
                         bare: bool = False) -> None:
    """Replay the session's turns on one thread, exporting each turn to Langfuse.

    `bare` strips out everything THIS file contributes — the session, the user, the
    per-turn root span, the trajectory digest — and changes nothing about the agent.
    What still reaches Langfuse is exactly what graph.py's three lines produce, which
    is the point of running it: compare the two trace lists side by side.
    """

    # One thread_id for the whole session is what makes this a conversation rather
    # than a series of unrelated questions: the checkpointer keeps graph state between
    # turns. The Langfuse session_id below is the observability twin of that idea.
    # Lesson 12 addition (the second and last change to this file): the improvement loop
    # has to name the run it is about to compare, so it supplies the session id rather
    # than discovering it afterwards. Without the override the loop would be reduced to
    # "whatever ran most recently", which is not an exact-run comparison at all.
    run_id = os.environ.get("NOVAOPS_RUN_ID") or f"{session['id']}-{uuid.uuid4().hex[:8]}"
    config = {
        "configurable": {"thread_id": run_id},
        "recursion_limit": RECURSION_LIMIT,
        # No "callbacks" key: graph.py already bound one to the compiled graph.
    }

    print(f"\n── {session['id']} ── {session['persona']}")
    print(f"── langfuse session: {run_id}\n")

    # Twelve turns of one conversation are twelve traces, not one — a trace is a unit
    # of work you compare against other units of work, and turn 7 is only comparable
    # with other turn 7s. session_id stitches them back into a readable thread.
    #
    # **Trade-off:** user_id and tags are searchable DIMENSIONS, cheap to filter on and
    # expensive to get wrong. A value with unbounded cardinality (a uuid per run, a
    # timestamp) makes every group a group of one and every dashboard useless. Ids and
    # labels here; anything high-cardinality belongs in metadata.
    with ExitStack() as conversation:
        if not bare:
            conversation.enter_context(propagate_attributes(
                session_id=run_id,
                user_id=employee_id(session["persona"]),
                tags=["lesson-11", session["id"]],
            ))

        for turn in session["turns"][:turns]:
            before = len(app.get_state(config).values.get("messages", []))

            # Nesting a second propagate_attributes adds per-TURN trace metadata while
            # the session, user and tags from the outer block still apply. Without
            # these two fields a trace cannot be joined back to the dataset row that
            # says what this turn was supposed to do — which is exactly what exercise
            # 03 needs in order to score it.
            #
            # These go out as strings and come back as NUMBERS: Langfuse parses
            # metadata values, so "7" is stored and returned as 7. Anything reading
            # this back has to normalise the type rather than trust it — which is why
            # score.py wraps both halves of its lookup key in str().
            with ExitStack() as this_turn:
                span = None
                if not bare:
                    this_turn.enter_context(propagate_attributes(
                        metadata={"case_id": session["id"], "turn": str(turn["n"])}
                    ))
                    span = this_turn.enter_context(langfuse.start_as_current_observation(
                        # Opening the root span ourselves gives the trace a name and an
                        # owner. Without it the root is whatever LangGraph called first,
                        # and the trace list shows a raw state dict, not the question.
                        as_type="agent",
                        name=f"{session['id']} · turn {turn['n']}",
                        input=turn["user"],
                    ))

                try:
                    # Lesson 12 (family 7): every turn goes through run_turn, the
                    # one-turn-per-thread guard. Sequential replay can never trip it,
                    # but the harness should call the agent the way a served endpoint
                    # must — otherwise the guard exists and nothing uses it (family 6).
                    result = await run_turn(
                        app, run_id, turn["user"],
                        config={**config, "run_name": f"turn-{turn['n']}"},
                    )
                    answer = message_text(result["messages"][-1])
                except GraphRecursionError:
                    # Lesson 12 (measurement harness, not an agent lever): a runaway tool
                    # loop is a FAILED TURN, not a crashed replay. Without this, one bad
                    # turn raised out of run.py and loop.py (check=True) lost the whole
                    # round. Record it, keep the conversation valid, carry on.
                    result, answer = close_runaway_turn(app, config)
                    print(f"[turn {turn['n']:>2}] ERROR: {answer} — scored as a failed turn")
                digest = trajectory_digest(result["messages"][before:], result)
                log_plan(run_id, session["id"], turn["n"], digest)

                if span is not None:
                    # Exercise 04's rule reads this through its `metadata` mapping. See
                    # trajectory_digest for why a server-side judge cannot simply look
                    # at the tool observations it is sitting on top of.
                    span.update(output=answer, metadata={"trajectory": digest})
                url = trace_url()

            called = [call["tool"] for call in digest["calls"]] or ["—"]
            print(f"[turn {turn['n']:>2}] tools: {', '.join(called)}")
            if url:
                print(f"          {url}")
            if answers:
                print(f"          {answer}\n")

    # Traces are batched on a background thread, which is right for a server and wrong
    # for a script about to exit. Skipping this is the usual reason a run "produced no
    # traces".
    langfuse.flush()
    print("\n[flushed] traces usually appear within a few seconds.")


def close_runaway_turn(app, config) -> tuple[dict, str]:
    """End a turn that hit RECURSION_LIMIT so the session can continue.

    The checkpoint may end on an AIMessage whose tool calls were never answered; the
    next turn would then be rejected by the model API. So every dangling call gets a
    ToolMessage, and the turn gets a visible error answer that the rules and judges
    will grade as a failure.
    """

    state = app.get_state(config).values
    messages = list(state.get("messages", []))
    answer = f"[agent error: recursion limit {RECURSION_LIMIT} reached - runaway tool loop]"
    patch = []
    last = messages[-1] if messages else None
    if isinstance(last, AIMessage) and last.tool_calls:
        patch += [ToolMessage(content="aborted: recursion limit reached", tool_call_id=c["id"],
                              name=c["name"]) for c in last.tool_calls]
    patch.append(AIMessage(content=answer))
    app.update_state(config, {"messages": patch})
    return {**state, "messages": messages + patch}, answer


async def main() -> None:
    parser = argparse.ArgumentParser(description="Replay a NovaOps session into Langfuse.")
    parser.add_argument("--session", default="S2", help="session id prefix (default: S2)")
    parser.add_argument("--turns", type=int, default=12, help="how many turns to replay")
    parser.add_argument("--answers", action="store_true", help="print each answer in full")
    parser.add_argument("--bare", action="store_true",
                        help="drop session/user/root-span/digest — show what the three "
                             "lines in graph.py produce on their own")
    args = parser.parse_args()

    # Fails here instead of after twelve turns of Bedrock that export nothing.
    if not authenticated():
        raise SystemExit(
            "Langfuse keys are missing or rejected, so this run would record nothing.\n"
            "Run `python 01-langfuse-setup/01-connect-langfuse.py` for the diagnosis."
        )

    session = load_session(args.session)
    tools = await load_tools()
    app = build_graph(tools)
    await replay_session(app, session, turns=args.turns, answers=args.answers,
                         bare=args.bare)


if __name__ == "__main__":
    asyncio.run(main())
