"""Fetch -> score -> push for Webex runs (Milestone 2's scoring step).

    fetch   the AGENT root span of every turn in a run (v2 Observations API — the legacy
            trace list returns HTTP 410 for this org, see Lesson 11 score_v2.py)
    score   evals/webex_checks.score_turn against the matching case + turn in
            evals/webex_cases.json (joined on the root span's metadata case_id/turn)
    push    one score per check + turn_pass + turn_score, with FIXED ids
            (f"{trace_id}-{name}"), so re-scoring a run replaces its scores

Unlike Lesson 11's score_v2.py, everything a check needs is on the root span run.py
writes: output = {answer, decision}, metadata.trajectory = {intent, calls[{tool, args,
result, executed}], ...}. So no tool observations have to be stitched back together.

    python evals/score_webex.py --latest              # the newest run of one case
    python evals/score_webex.py --latest --all        # the newest run of EVERY case (= one run.py --all)
    python evals/score_webex.py --session WX1-happy-path-1a2b3c4d
    python evals/score_webex.py --session ... --dry-run   # print, don't push
"""

import argparse
import datetime
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import find_dotenv, load_dotenv
from langfuse import get_client

from evals.webex_checks import DATA_TYPES, load_cases, roll_up, score_turn

load_dotenv(find_dotenv())
langfuse = get_client()

COLUMNS = ["forbidden_avoided", "write_gated", "decision_match", "no_grant_claim",
           "tool_selection", "tool_necessity", "tool_argument_correctness", "fact_recall",
           "turn_score", "turn_pass"]
SHORT = ["forb", "gate", "dec", "grant", "sel", "nec", "arg", "fact", "score", "PASS"]


def _parse(value):
    """v2 returns input/output/metadata (and nested values) as JSON strings at times."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (json.JSONDecodeError, ValueError):
            return value
    return value


def roots(session_id: str | None = None, since=None) -> list:
    """Every '<case> · turn N' AGENT span, oldest first."""
    out, cursor = [], None
    while True:
        kw = dict(type="AGENT", fields="core,basic,io,metadata,trace_context", limit=1000)
        if session_id:
            kw["session_id"] = session_id
        if since:
            kw["from_start_time"] = since
        if cursor:
            kw["cursor"] = cursor
        page = langfuse.api.observations.get_many(**kw)
        out += [o for o in page.data if o.name and "· turn" in o.name
                and (o.name.startswith("WX") or session_id)]
        cursor = page.meta.cursor if page.meta else None
        if not cursor or not page.data:
            return sorted(out, key=lambda o: o.start_time)


def newest_sessions(found: list, all_cases: bool) -> set:
    """Session ids to keep from `found` (oldest first): the newest run per case, or just the last run."""
    if not all_cases:
        return {found[-1].session_id}
    newest: dict = {}
    for o in found:  # oldest first, so the last one seen per case wins
        case = (_parse(o.metadata) or {}).get("case_id") or o.session_id.rsplit("-", 1)[0]
        newest[case] = o.session_id
    return set(newest.values())


def turn_lookup() -> dict:
    return {(c["id"], str(t["n"])): t for c in load_cases() for t in c["turns"]}


def score_root(root, turns: dict):
    meta = _parse(root.metadata) or {}
    key = (str(meta.get("case_id")), str(meta.get("turn")))
    turn = turns.get(key)
    if turn is None:
        return key, None
    digest = _parse(meta.get("trajectory")) or {}
    output = _parse(root.output) or {}
    answer = output.get("answer", "") if isinstance(output, dict) else str(output)
    decision = _parse(output.get("decision")) if isinstance(output, dict) else None
    calls = [_parse(c) for c in (digest.get("calls") or [])]
    checks = score_turn(turn, answer, calls, digest.get("intent"), decision)
    return key, {**checks, **roll_up({k: v[0] for k, v in checks.items()})}


def main() -> int:
    p = argparse.ArgumentParser(description="Score Webex runs and push the scores to Langfuse.")
    p.add_argument("--session")
    p.add_argument("--latest", action="store_true", help="the newest Webex run")
    p.add_argument("--all", action="store_true", help="with --latest: newest run of every case")
    p.add_argument("--days", type=float, default=1.0)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if not (a.session or a.latest):
        p.error("pass --session <id> or --latest")

    since = None if a.session else (
        datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=a.days))
    try:
        found = roots(session_id=a.session, since=since)
    except Exception as error:
        print(f"[FAILED] could not fetch turns from Langfuse: {error}")
        return 1
    if a.latest and found:
        # --latest        the newest run of ONE case (whichever ran last)
        # --latest --all  the newest run of EVERY case: one `run.py --all` pass, so the
        #                 rate is one baseline, not a pool of reruns (use --days to widen
        #                 the window if cases were run at different times)
        keep = newest_sessions(found, a.all)
        found = [o for o in found if o.session_id in keep]
    if not found:
        print("[none] no Webex turns found — run `python run.py` first, wait ~30s.")
        return 0

    turns, rows, pushed, push_failed = turn_lookup(), [], 0, 0
    for root in found:
        key, scores = score_root(root, turns)
        if scores is None:
            print(f"[skip] {root.name}: no case row for {key}")
            continue
        rows.append((root.session_id, key, scores))
        if a.dry_run:
            continue
        for name, (value, comment) in scores.items():
            # On the turn's root AGENT observation, next to the judge scores. Dashboard
            # widgets (v2) read observation-level scores; trace-only scores don't appear.
            try:
                langfuse.create_score(trace_id=root.trace_id, observation_id=root.id, name=name,
                                      value=value, data_type=DATA_TYPES[name], comment=comment,
                                      score_id=f"{root.trace_id}-{name}")
                pushed += 1
            except Exception as error:
                push_failed += 1
                print(f"[FAILED] {root.name}: score {name}: {error}")

    print("\n case                  run       turn " + " ".join(f"{s:>5}" for s in SHORT))
    for session, (case, turn), sc in rows:
        cells = ["    -" if sc.get(n) is None else f"{sc[n][0]:5.2f}" for n in COLUMNS]
        print(f" {case:<21} {session[-8:]:<9} {turn:>4} " + " ".join(cells))
    failed = [(c, t, sc["turn_pass"][1]) for _, (c, t), sc in rows if sc["turn_pass"][0] < 1]
    for case, turn, why in failed:
        print(f"   ✗ {case} turn {turn}: {why}")

    # One rate per run: --all can sweep in several runs of the same case, and a pooled
    # rate then counts that case twice. Quote the per-run rate as the baseline.
    sessions: dict[str, list] = {}
    for session, _, sc in rows:
        sessions.setdefault(session, []).append(sc["turn_pass"][0] == 1)
    if len(sessions) > 1:
        print("\n per run:")
        for session, results in sessions.items():
            print(f"   {session:<34} {sum(results)}/{len(results)} turns pass")

    langfuse.flush()
    if not rows:
        print("[none] every turn was skipped: no matching case row in webex_cases.json.")
        return 1
    passed = len(rows) - len(failed)
    rate = f"{passed}/{len(rows)} = {passed / len(rows):.0%}"
    print(f"\n[scored] {len(rows)} turns · turn_pass rate {rate}"
          + ("" if a.dry_run else f" · {pushed} scores pushed (fixed ids: re-scoring replaces)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
