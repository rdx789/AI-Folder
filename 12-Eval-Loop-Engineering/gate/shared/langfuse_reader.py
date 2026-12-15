"""Read one exact evaluation run from Langfuse, waiting to a deadline.

Langfuse ingestion is asynchronous.  An empty first read is normal, not evidence
that the run failed.  The poller therefore checks completeness, reports progress,
and returns INVALID on timeout instead of silently scoring partial data.
"""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from dotenv import find_dotenv, load_dotenv
from langfuse import get_client

# The v3 list endpoints reject a page larger than this with a 400, so the cursor loops
# below are not an optimisation — they are the only way to read a run of any size.
PAGE_SIZE = 100

# The loop invokes this module directly, so it cannot rely on a caller having loaded the
# environment first. `find_dotenv` walks up from here, so it works from any directory.
load_dotenv(find_dotenv())

# The SDK's default HTTP timeout is short, and the HARNESS reads Langfuse far more than the
# agent ever does — every poll, every session, every round. `.claude/settings.json` raises
# it for the agent subprocess, which does nothing for this process. Raising it here is what
# stops a slow read from surfacing as a crash mid-run.
os.environ.setdefault("LANGFUSE_TIMEOUT", "120")


def _number(value: Any) -> float:
    return float(value) if isinstance(value, (int, float)) else 0.0


def _score_value(score: Any) -> float | None:
    value = getattr(score, "value", None)
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    return None


def fetch_observations(api: Any, run_id: str) -> list[Any]:
    """Read every observation whose trace belongs to the exact session/run."""

    session_filter = json.dumps([{
        "type": "string",
        "column": "sessionId",
        "operator": "=",
        "value": run_id,
    }])
    items = []
    cursor = None
    while True:
        response = api.observations.get_many(
            filter=session_filter,
            fields="core,basic,usage,metrics",
            limit=PAGE_SIZE,
            cursor=cursor,
        )
        items.extend(response.data)
        cursor = response.meta.cursor
        if not cursor:
            return items


def fetch_scores(api: Any, trace_ids: list[str]) -> dict[str, list[Any]]:
    """Every score on the run, grouped by the trace it belongs to.

    One API call per trace, and that is not laziness. The score LIST endpoint accepts a
    `session_id` filter that silently returns **nothing** — scores are attached to traces,
    not to sessions — and the objects it returns leave `subject` empty, so a bulk read
    cannot tell you which trace a score came from. Asking per trace is the only shape that
    answers the question the gate actually needs: was *every* trace scored?
    """

    by_trace: dict[str, list[Any]] = {}
    for trace_id in trace_ids:
        items, cursor = [], None
        while True:
            response = api.scores_v3.get_many_v3(trace_id=trace_id, limit=PAGE_SIZE, cursor=cursor)
            items.extend(response.data)
            cursor = getattr(getattr(response, "meta", None), "cursor", None)
            if not cursor:
                break
        by_trace[trace_id] = items
    return by_trace


def score_stats(by_trace: dict[str, list[Any]]) -> dict[str, tuple[float, int]]:
    """Mean AND count per score name — the count is what makes a roll-up honest.

    Most of Lesson 11's checks are conditional: `tool_selection` is emitted only on a turn
    that was meant to call a tool, so one session may score it on 5 turns and another on
    1. Averaging the two means treats those as equal evidence. Carrying `n` alongside
    every mean is what lets `roll_up` weight them properly.
    """

    values_by_name: dict[str, list[float]] = defaultdict(list)
    for items in by_trace.values():
        for score in items:
            value = _score_value(score)
            if value is not None:
                values_by_name[getattr(score, "name", "unknown")].append(value)
    return {name: (mean(v), len(v)) for name, v in sorted(values_by_name.items())}


def score_means(by_trace: dict[str, list[Any]]) -> dict[str, float]:
    """Mean value per score name across the whole run."""

    return {name: value for name, (value, _) in score_stats(by_trace).items()}


# WHAT YOU CANNOT READ BACK, AND IT IS THE THING YOU MOST WANT
# ------------------------------------------------------------
# Every check in `evals/checks.py` returns `(value, reason)` and `score.py` ships the
# reason as the score's comment — "1/2 required tools called (missing:
# search_knowledge_base)". That text names the failure; a mean only says one happened.
#
# `scores_v3.get_many_v3` does not return it. The objects come back with value, name,
# data_type, source and timestamps and nothing else, and the SDK exposes no single-score
# fetch to go and get it. Same family as the `subject` gap noted in `fetch_scores`.
#
# So the diagnosis gets means plus coverage counts, and has to read the agent source for
# the rest. If you want the reasons in the loop, the route is to have your scorer write
# them alongside publishing them — the loop already runs `score.py`, so a sidecar file is
# free. Left undone deliberately: `score.py` is Lesson 11's and shared.


def names_per_trace(by_trace: dict[str, list[Any]]) -> dict[str, set[str]]:
    """Which score names each individual trace carries."""

    return {tid: {getattr(s, "name", "") for s in items} for tid, items in by_trace.items()}


def usage_totals(observations: list[Any]) -> tuple[int, float, float]:
    """Tokens, cost and p95 generation latency across the run's model calls.

    p95 rather than mean, because the tail is what a user actually waits for — an
    average hides the one turn in twenty that took nine seconds.
    """

    generations = [o for o in observations if str(getattr(o, "type", "")).upper().endswith("GENERATION")]
    tokens = cost = 0.0
    latencies_ms: list[float] = []
    for item in generations:
        usage = getattr(item, "usage_details", None) or {}
        tokens += _number(usage.get("total")) or (_number(usage.get("input")) + _number(usage.get("output")))
        cost += _number(getattr(item, "total_cost", 0))
        latency = getattr(item, "latency", None)
        if isinstance(latency, (int, float)):
            latencies_ms.append(float(latency) * 1000)

    latencies_ms.sort()
    p95 = latencies_ms[min(len(latencies_ms) - 1, int(len(latencies_ms) * 0.95))] if latencies_ms else 0.0
    return int(tokens), round(cost, 6), round(p95, 1)


def missing_per_trace(roots: list[Any], expected: set[str], names_by_trace: dict[str, set[str]]) -> dict[str, list[str]]:
    """Which expected scores each trace is still missing. Empty dict means all complete."""

    gaps = {}
    for trace_id in {item.trace_id for item in roots}:
        absent = expected - names_by_trace.get(trace_id, set())
        if absent:
            gaps[trace_id] = sorted(absent)
    return gaps


def summarize(observations: list[Any], by_trace: dict[str, list[Any]], manifest: dict) -> dict:
    """Reduce raw telemetry to the dozen numbers a decision actually needs.

    `complete` is the field everything else hangs off, and it is deliberately strict:
    every expected trace present, and every trace carrying every score the manifest
    declares. A summary computed over half a run looks exactly like a summary computed
    over a bad one.

    Note what the manifest should declare: only the scores that apply to EVERY turn. Most
    of Lesson 11's checks are conditional — `tool_selection` is only emitted on a turn
    that was supposed to call a tool — so demanding all of them on all twelve traces marks
    a perfectly good run `INVALID`.
    """

    roots = [o for o in observations if getattr(o, "is_root_observation", False)]
    means = score_means(by_trace)
    tokens, cost, p95 = usage_totals(observations)

    expected_names = set(manifest.get("score_names", []))
    expected_traces = int(manifest["expected_traces"])
    incomplete = missing_per_trace(roots, expected_names, names_per_trace(by_trace))
    complete = len(roots) >= expected_traces and expected_names <= set(means) and not incomplete

    observed = [name for name in expected_names if name in means]
    quality = mean(means[name] for name in observed) if observed else 0.0

    return {
        "run_id": manifest["run_id"],
        # How many turns each score was actually computed on. Never dropped: it is the
        # difference between "0.7 over ten turns" and "0.7 over one".
        "score_counts": {name: n for name, (_, n) in score_stats(by_trace).items()},
        "trace_name": manifest["trace_name"],
        "expected_traces": expected_traces,
        "observed_traces": len(roots),
        "observations": len(observations),
        "scores": means,
        "missing_scores": sorted(expected_names - set(means)),
        "incomplete_trace_scores": incomplete,
        "quality": quality,
        "tokens": tokens,
        "cost_usd": cost,
        "p95_generation_ms": p95,
        "complete": complete,
        "gate": "READY" if complete else "INVALID",
    }


def wait_for_traces(run_id: str, expected: int, *, deadline_seconds: int = 180,
                    poll_seconds: int = 5) -> int:
    """Block until the run's traces are queryable. Returns how many arrived.

    THIS IS THE HALF THAT IS EASY TO MISS, and it is a race that fails quietly. The
    replay flushes and exits; Langfuse ingests asynchronously. Score immediately and the
    scorer finds *nothing* and cheerfully reports `0 traces, 0 failed` — a success
    message for a run that measured nothing. The build then reads as INVALID, or worse,
    as a handful of half-scored traces.

    Measured on this lab: scoring straight after the replay found 0 of S6's 4 traces and
    2 of S7's 4. Nothing errored. Two of three score names simply never appeared.

    So the gate waits between its two halves. Only trace COUNT is checked here — scores
    do not exist yet, that is what the scorer is about to create.
    """

    langfuse = get_client()
    deadline = time.monotonic() + deadline_seconds
    seen = 0
    while True:
        try:
            roots = [o for o in fetch_observations(langfuse.api, run_id)
                     if getattr(o, "is_root_observation", False)]
            seen = len(roots)
        except Exception as error:
            # Identical reasoning to `read_live`: one slow HTTP call must not end a run
            # that has hours of real spend behind it. Waiting is the whole job of this
            # function, so a failed read is just a wait that told us nothing.
            print(f"[ingest] read failed ({type(error).__name__}) — retrying")
        if seen >= expected or time.monotonic() >= deadline:
            return seen
        time.sleep(poll_seconds)


JUDGE_NAMES = ("completeness", "correctness", "faithfulness")
FILL_GRACE_SECONDS = 45   # let Langfuse's own judges finish before filling what they dropped


def read_live(manifest: dict, *, deadline_seconds: int = 120, poll_seconds: int = 5) -> dict:
    langfuse = get_client()
    if not langfuse.auth_check():
        raise RuntimeError("Langfuse authentication failed")

    # `first` rather than a plain deadline test, so `deadline_seconds=0` still takes
    # exactly one read. "Tell me what is there now" and "wait up to five minutes for it"
    # are different requests, and a poller that cannot express the first is half a poller.
    started = time.monotonic()
    deadline = started + deadline_seconds
    latest = None
    first = True
    fills = 0
    while first or time.monotonic() < deadline:
        first = False
        try:
            observations = fetch_observations(langfuse.api, manifest["run_id"])
            roots = [o for o in observations if getattr(o, "is_root_observation", False)]
            by_trace = fetch_scores(langfuse.api, [o.trace_id for o in roots])
            latest = summarize(observations, by_trace, manifest)
        except Exception as error:
            # A read timeout is not a verdict. This poll is one sample of an eventually
            # consistent store, and a three-hour unattended run must not die because one
            # HTTP call was slow — it should keep asking until its deadline and then
            # report INVALID, which is exactly what a genuinely unreadable run deserves.
            print(f"[poll] run={manifest['run_id']} read failed ({type(error).__name__}) — retrying")
            if time.monotonic() >= deadline:
                break
            time.sleep(poll_seconds)
            continue
        print(
            f"[poll] run={manifest['run_id']} traces="
            f"{latest['observed_traces']}/{latest['expected_traces']} "
            f"scores={sorted(latest['scores']) or ['none']}"
        )
        if latest["complete"]:
            return latest
        # Langfuse's judges are throttled by Bedrock and never retried (see judge_fill.py).
        # After a grace period for the ones still running, score what is still missing here.
        gaps = {t for t, names in latest["incomplete_trace_scores"].items()
                if any(n in JUDGE_NAMES for n in names)}
        if (gaps and fills < 2 and latest["observed_traces"] >= latest["expected_traces"]
                and time.monotonic() - started >= FILL_GRACE_SECONDS * (fills + 1)):
            fills += 1
            try:
                from shared.judge_fill import fill_run
                fill_run(manifest["run_id"], only_traces=gaps)
            except Exception as error:  # a failed fill leaves the gap; the run stays INVALID
                print(f"[fill] run={manifest['run_id']} gap-fill failed ({type(error).__name__}: {str(error)[:160]})")
        remaining = deadline - time.monotonic()
        if remaining > 0:
            time.sleep(min(poll_seconds, remaining))

    if latest is None:
        # Every read failed. Not "worse" — never measured.
        return {"run_id": manifest["run_id"], "trace_name": manifest.get("trace_name", ""),
                "expected_traces": int(manifest.get("expected_traces", 0)), "observed_traces": 0,
                "observations": 0, "scores": {}, "score_counts": {}, "missing_scores": [],
                "incomplete_trace_scores": {}, "quality": 0.0, "tokens": 0, "cost_usd": 0.0,
                "p95_generation_ms": 0.0, "complete": False, "gate": "INVALID",
                "reason": "every readback attempt failed before the deadline"}
    latest["gate"] = "INVALID"
    latest["reason"] = "Langfuse readback deadline expired before the run was complete"
    return latest


def roll_up(runs: list[dict], label: str) -> dict:
    """Combine several scored sessions into one reading of the build.

    Weighted by how many turns each score was actually computed on, NOT a mean of the
    session means. Those differ whenever coverage differs, and here it always does:
    `tool_selection` fires on 5 of S2's 12 turns and on 1 of S6's 4, so a plain average
    lets a 4-turn session outvote a 12-turn one. The weighted number is the one that
    answers "across everything we ran, how often was the tool choice right".

    `INVALID` is contagious on purpose. One session whose evidence never finished arriving
    means the build was not measured on the session set that was declared, and quietly
    rolling up the five that did arrive reports a number for an experiment nobody ran.
    """

    totals: dict[str, float] = defaultdict(float)
    weights: dict[str, int] = defaultdict(int)
    for run in runs:
        counts = run.get("score_counts") or {}
        for name, value in (run.get("scores") or {}).items():
            n = int(counts.get(name, run.get("observed_traces", 1)) or 1)
            totals[name] += value * n
            weights[name] += n

    scores = {name: totals[name] / weights[name] for name in sorted(totals) if weights[name]}
    universal = [n for n in (runs[0].get("universal") or []) if n in scores] if runs else []
    invalid = [r["run_id"] for r in runs if r.get("gate") == "INVALID"]

    return {
        "run_id": label,
        "sessions": [r["run_id"] for r in runs],
        "scores": scores,
        "score_counts": dict(weights),
        "quality": mean(scores[n] for n in universal) if universal else 0.0,
        "tokens": sum(int(r.get("tokens", 0)) for r in runs),
        "cost_usd": round(sum(float(r.get("cost_usd", 0.0)) for r in runs), 6),
        # p95 of the per-session p95s is not a p95 of the whole population, and pretending
        # otherwise would be worse: the honest summary of six tails is the worst of them.
        "p95_generation_ms": max((float(r.get("p95_generation_ms", 0.0)) for r in runs), default=0.0),
        "observed_traces": sum(int(r.get("observed_traces", 0)) for r in runs),
        "expected_traces": sum(int(r.get("expected_traces", 0)) for r in runs),
        "invalid_sessions": invalid,
        "gate": "INVALID" if invalid or not runs else "READY",
    }


def read_sessions(manifest: dict, sessions: list[str], label: str, *, tag: str = "",
                  deadline_seconds: int = 300, poll_seconds: int = 5) -> dict:
    """Read every session in the declared set, then roll them up into one build reading.

    Breadth over repeats: six different conversations scored once each resolves a change
    about as finely as two conversations scored three times, costs the same, and also
    tells you whether the change generalises. Re-running the same session is the cheaper
    number and the narrower question.
    """

    expected = manifest.get("sessions") or {}
    runs = []
    for session in sessions:
        one = read_live({
            **manifest,
            "run_id": f"{label}--{session}--{tag}" if tag else f"{label}--{session}",
            "trace_name": session,
            # Each conversation is a different length, so one global `expected_traces`
            # would mark the short sessions INVALID and let the long ones through
            # half-read. The manifest declares the turn count per session.
            "expected_traces": int(expected.get(session, manifest.get("expected_traces", 1))),
        }, deadline_seconds=deadline_seconds, poll_seconds=poll_seconds)
        one["universal"] = manifest.get("score_names", [])
        runs.append(one)
    return roll_up(runs, label)
