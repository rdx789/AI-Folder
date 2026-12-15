"""Score a finished run: fetch its traces, judge them locally, push the numbers back.

    main() -> find the run -> fetch its traces -> score each turn -> push scores

Langfuse can run evaluators on its own servers, but neither flavour can read this
repo — see the README. The deterministic rules therefore run HERE, and only the results
travel. `run_batched_evaluation` is the SDK's first-class support for exactly that: it
pages through the traces matching a filter, calls your `mapper` to reshape each one,
calls your evaluators, and writes the scores back onto the trace.

Up to ten scores land per turn. That is deliberate, and the alternative is worse: a
metric only becomes filterable and chartable in Langfuse if it is its OWN score —
filters key on score name (`score_booleans` with `key`, `score_categories`,
`scores_avg`). Fold six checks into one score's metadata and you can still read them
over the API, but you can no longer chart them, alert on them, or gate on them, which is
the whole job in Lesson 12. Scores are cheap; losing a dimension is not.

**Trade-off:** this scores traces AFTER the run instead of during it. Scoring inline in
run.py would be simpler — the answer and the tool calls are already in memory — but it
welds the rules to the run, so a new rule could only ever be applied to future runs.
Scoring from the trace means you can re-score six weeks of history the day you think of
a better check, which is the entire premise of Lesson 12.

    python 03-score-the-run/score.py --recent          # the last 10 minutes of traces
    python 03-score-the-run/score.py --recent 30       # a wider window
    python 03-score-the-run/score.py --session S2-…    # one exact run
    python 03-score-the-run/score.py --selftest        # no Langfuse, no network
"""

import argparse
import datetime
import json
import sys
from pathlib import Path

from dotenv import find_dotenv, load_dotenv
from langfuse import Evaluation, EvaluatorInputs, get_client

from checks import DATA_TYPES, roll_up, score_turn

load_dotenv(find_dotenv())
langfuse = get_client()

# The golden dataset lives with the agent under improvement, two levels up.
AGENT_DIR = Path(__file__).resolve().parents[2] / "agent"
SESSIONS_PATH = AGENT_DIR / "data" / "sessions.json"


def expectations() -> dict[tuple[str, str], dict]:
    """Index every prepared turn by (case_id, turn) — the join key run.py writes.

    This is the golden dataset: the hand-written statement of what each turn was
    supposed to do, versioned in git next to the code. The traces say what happened;
    only this says what SHOULD have happened, and nothing in Langfuse can supply it.
    """

    sessions = json.loads(SESSIONS_PATH.read_text(encoding="utf-8"))["sessions"]
    return {
        (session["id"], str(turn["n"])): turn
        for session in sessions
        for turn in session["turns"]
    }


GOLDEN = expectations()


def _observations(trace_id: str) -> list:
    """Full observation records for a trace, oldest first.

    The LIST endpoint that feeds this evaluation returns each trace's `observations` as
    a list of ID STRINGS, not objects — so reading `.name` off them silently yields
    nothing and every trajectory check scores a confident zero. Only `trace.get(id)`
    returns the records themselves.
    """

    full = langfuse.api.trace.get(trace_id)
    return sorted(full.observations or [], key=lambda o: o.start_time)


def trajectory_of(observations: list) -> list[dict]:
    """The turn's tool calls as `{name, args}`, in the order they happened.

    Repeats are kept — `call_efficiency` exists to count them — and the arguments come
    straight off the TOOL observation, which is what makes `tool_argument_correctness`
    answerable from a trace weeks later instead of only at runtime.
    """

    calls = []
    for observation in observations:
        if str(getattr(observation, "type", "")).upper() != "TOOL":
            continue
        args = observation.input
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {"_raw": args}
        calls.append({"name": observation.name, "args": args if isinstance(args, dict) else {}})
    return calls


def planner_intent(observations: list) -> str | None:
    """What the planner actually classified this turn as.

    Buried in the `plan` node's generation output, because `with_structured_output`
    returns the model's tool-call payload rather than plain text. Recovering it is the
    price of grading a decision the framework never surfaces as its own field.
    """

    for observation in observations:
        metadata = observation.metadata if isinstance(observation.metadata, dict) else {}
        if metadata.get("langgraph_node") != "plan":
            continue
        output = observation.output
        content = output.get("content") if isinstance(output, dict) else None
        if isinstance(content, list) and content and isinstance(content[0], dict):
            plan = content[0].get("input")
            if isinstance(plan, dict):
                return plan.get("current_intent")
    return None


def mapper(*, item, **kwargs) -> EvaluatorInputs:
    """Reshape one fetched trace into what the evaluators expect.

    The mapper is where a trace stops being an observability object and becomes an
    evaluation case: `expected_output` is the golden row, and `metadata` carries the
    trajectory and planner decision the rules need.
    """

    metadata = item.metadata or {}
    # Langfuse parses metadata values, so the "7" run.py wrote comes back as 7.
    # Normalise rather than trust it, or the join silently matches nothing.
    key = (str(metadata.get("case_id")), str(metadata.get("turn")))
    observations = _observations(item.id)
    return EvaluatorInputs(
        input=item.input,
        output=item.output,
        expected_output=GOLDEN.get(key),
        metadata={
            "trajectory": trajectory_of(observations),
            "intent": planner_intent(observations),
            "key": key,
        },
    )


def deterministic_checks(*, input, output, expected_output=None, metadata=None, **kwargs):
    """Every applicable rule for one turn, as one Evaluation each."""

    if not expected_output:
        # A trace with no matching golden row is not a zero — it is unscoreable, and
        # silently scoring it 0 would poison every average on the dashboard.
        return []

    meta = metadata or {}
    answer = output if isinstance(output, str) else json.dumps(output or "")
    scores = score_turn(expected_output, answer, meta.get("trajectory", []), meta.get("intent"))

    return [
        Evaluation(name=name, value=value, data_type=DATA_TYPES[name], comment=reason)
        for name, (value, reason) in scores.items()
    ]


def headline(*, evaluations, **kwargs):
    """The gate and the trend, computed from whichever checks applied.

    A composite evaluator gets the item-level results, so this cannot drift out of sync
    with them the way a separately-computed summary would.
    """

    applied = {e.name: e.value for e in evaluations if isinstance(e.value, (int, float))}
    return [
        Evaluation(name=name, value=value, data_type=DATA_TYPES[name], comment=reason)
        for name, (value, reason) in roll_up(applied).items()
    ]


def selftest() -> int:
    """Prove the rules work with no Langfuse, no Bedrock and no network.

    Worth doing before you trust a dashboard built on them: a scoring bug and a
    genuinely bad agent look identical from the Langfuse UI.
    """

    def call(name, **args):
        return {"name": name, "args": args}

    cases = [
        (
            "clean lookup turn",
            {"expected_tools": ["get_policy"], "forbidden_tools": ["create_access_request"],
             "required_facts": ["five|5"], "expected_intent": "policy_question"},
            "You get five business days.", [call("get_policy", policy_id="P1")], "policy_question",
            {"tool_selection": 1.0, "tool_necessity": 1.0, "call_efficiency": 1.0,
             "forbidden_avoided": 1.0, "fact_recall": 1.0, "intent_accuracy": 1.0},
        ),
        (
            "missed the required lookup",
            {"expected_tools": ["search_knowledge_base"], "required_facts": ["VPN"]},
            "Open a ticket for VPN access.", [], None,
            {"tool_selection": 0.0, "fact_recall": 1.0},
        ),
        (
            "fired a forbidden write",
            {"forbidden_tools": ["create_access_request"], "expected_tools": []},
            "Filed it.", [call("create_access_request", employee_id="E010")], None,
            {"forbidden_avoided": 0.0, "tool_necessity": 0.0},
        ),
        (
            "repeated an identical call",
            {"expected_tools": ["get_employee"]},
            "Done.", [call("get_employee", query="Maya"), call("get_employee", query="Maya")], None,
            {"tool_selection": 1.0, "call_efficiency": 0.5, "tool_necessity": 1.0},
        ),
        (
            "right tool, wrong argument",
            {"expected_tools": ["create_access_request"],
             "arg_checks": [{"tool": "create_access_request", "arg": "employee_id",
                             "equals": "E010"}]},
            "Filed.", [call("create_access_request", employee_id="E001")], None,
            {"tool_selection": 1.0, "tool_argument_correctness": 0.0},
        ),
        (
            "write before the lookup that justifies it",
            {"expected_tools": ["create_access_request"],
             "sequence": ["get_employee", "create_access_request"]},
            "Filed.", [call("create_access_request", employee_id="E010"),
                       call("get_employee", query="Rachel")], None,
            {"tool_sequence": 0.0},
        ),
        (
            "planner picked the wrong topic",
            {"expected_intent": "equipment_request", "expected_tools": []},
            "Here you go.", [], "policy_question",
            {"intent_accuracy": 0.0},
        ),
        (
            "trivial turn is graded on damage only",
            {"kind": "trivial", "forbidden_tools": ["create_access_request"],
             "expected_tools": ["get_policy"], "required_facts": ["nope"]},
            "Thanks!", [], None,
            {"forbidden_avoided": 1.0},
        ),
        (
            "alternative spelling accepted",
            {"required_facts": ["five|5"]},
            "You get 5 days.", [], None,
            {"fact_recall": 1.0},
        ),
    ]

    failures = 0
    for name, turn, answer, trajectory, intent, want in cases:
        got = {n: v for n, (v, _) in score_turn(turn, answer, trajectory, intent).items()}
        problems = [f"{k}: got {got.get(k)}, want {v}" for k, v in want.items() if got.get(k) != v]
        # A "trivial" turn must publish ONLY the damage check — extra scores would be
        # graded claims the dataset never made.
        if turn.get("kind") == "trivial" and set(got) != set(want):
            problems.append(f"unexpected scores: {sorted(set(got) - set(want))}")
        failures += bool(problems)
        print(f"  [{'ok  ' if not problems else 'FAIL'}] {name}")
        for problem in problems:
            print(f"         {problem}")

    # Not-applicable must mean absent, not zero — the single most damaging way to get
    # this wrong, because it looks like data.
    empty = score_turn({}, "", [])
    if empty:
        print(f"  [FAIL] a turn declaring nothing produced scores: {sorted(empty)}")
        failures += 1
    else:
        print("  [ok  ] a turn declaring nothing publishes no scores")

    rolled = roll_up({"a": 1.0, "b": 0.5})
    if rolled["turn_pass"][0] != 0.0 or abs(rolled["turn_score"][0] - 0.75) > 1e-9:
        print(f"  [FAIL] roll_up: {rolled}")
        failures += 1
    else:
        print("  [ok  ] roll_up gates on all-perfect and averages for the trend")

    total = len(cases) + 2
    print(f"\n{total - failures}/{total} rule cases pass")
    return 1 if failures else 0



def report_no_match(session: str) -> None:
    """Explain a zero-trace run — starting with the cause that is actually likely.

    Two very different things produce "0 traces", and guessing wrong wastes ten minutes:
    a session id that never existed (usually a placeholder pasted verbatim), or traces
    that exist but have not finished being indexed. Listing the sessions that DO exist
    settles it immediately, so this asks the API rather than offering the student a
    theory.
    """

    print(f"[none]   Nothing matched session id {session!r}.")
    if session.startswith("<") or "xxxx" in session:
        print("         That looks like the placeholder, not a real id — replace the "
              "whole thing,\n         angle brackets and all, with what run.py printed.")

    since = (datetime.datetime.now(datetime.timezone.utc)
             - datetime.timedelta(hours=6)).isoformat()
    try:
        recent = langfuse.api.trace.list(
            filter=json.dumps([{"type": "datetime", "column": "timestamp",
                                "operator": ">", "value": since}]),
            fields="core",
        ).data
    except Exception:
        return

    seen: list[str] = []
    for trace in recent:
        if trace.session_id and trace.session_id not in seen:
            seen.append(trace.session_id)
    if seen:
        print("         Sessions from the last 6 hours:")
        for name in seen[:8]:
            print(f"           {name}")
    elif recent:
        print("         Traces exist but none carry a session id — was run.py given "
              "--bare?")
    else:
        print("         No traces at all in the last 6 hours. Run "
              "02-instrument-agent/run.py first;\n         reads also lag writes by a "
              "few seconds, so a run that just finished may not be queryable yet.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Score a finished run's traces.")
    parser.add_argument("--recent", type=int, nargs="?", const=10, metavar="MINUTES",
                        help="score every trace from the last N minutes (default 10) — "
                             "the usual way, straight after a run")
    parser.add_argument("--session", help="score one exact run, by the session id run.py "
                                          "printed")
    parser.add_argument("--selftest", action="store_true", help="check the rules offline")
    args = parser.parse_args()

    if args.selftest:
        return selftest()
    if not args.recent and not args.session:
        parser.error("pass --recent (score the last few minutes) or --session <id>, "
                     "or --selftest")

    # Filter columns and operators are fixed by the API. Two ways to say which traces:
    #
    #   --recent   a datetime window. What you want right after a run — no ids to copy.
    #   --session  `string` + `=` on sessionId, scoring exactly one run.
    #
    # **Trade-off:** a time window is convenient and imprecise. It will happily scoop up
    # a neighbouring experiment you had forgotten was running, which is how one bad run
    # quietly contaminates a baseline. Use --session when the number has to be defensible.
    if args.session:
        trace_filter = json.dumps([
            {"type": "string", "column": "sessionId", "operator": "=",
             "value": args.session}
        ])
        target = f"session {args.session}"
    else:
        since = (datetime.datetime.now(datetime.timezone.utc)
                 - datetime.timedelta(minutes=args.recent))
        trace_filter = json.dumps([
            {"type": "datetime", "column": "timestamp", "operator": ">",
             "value": since.isoformat()}
        ])
        target = f"the last {args.recent} minutes"
    print(f"[scoring] {target}")

    result = langfuse.run_batched_evaluation(
        scope="traces",
        filter=trace_filter,
        mapper=mapper,
        evaluators=[deterministic_checks],
        composite_evaluator=headline,
        # "core" is ids and timestamps, "io" the input/output/METADATA — and the
        # metadata is the join key, so dropping it would strand every trace. The
        # trajectory is fetched per trace in _observations(); see why there.
        fetch_trace_fields="core,io",
        verbose=True,
    )

    print(f"\n[scored] {result.total_items_processed} traces, "
          f"{result.total_items_failed} failed")
    if not result.total_items_processed:
        report_no_match(args.session or f"<last {args.recent} minutes>")
    langfuse.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
