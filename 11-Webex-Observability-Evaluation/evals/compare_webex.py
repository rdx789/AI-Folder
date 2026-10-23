"""Checks vs judges, side by side, for the newest run of every Webex case (Milestone 3).

    deterministic   recomputed here from each turn's root span (same code as score_webex)
    judges          webex_faithfulness / webex_overstatement, read back from Langfuse
                    (GET /api/public/v3/scores — the judges run on Langfuse's servers)

A turn is FLAGGED when the two kinds of evaluator disagree:
    judge stricter   every check passed (turn_pass = 1) but a judge scored < 0.7
    check stricter   a check failed, but both judges scored >= 0.9
The flagged turns are the candidates for the README's "name one disagreement".

    python evals/compare_webex.py              # newest run of every case
    python evals/compare_webex.py --days 3     # widen the search window
"""

import argparse
import base64
import datetime
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# importing score_webex also loads .env and creates the Langfuse client
from evals.score_webex import roots, score_root, turn_lookup  # noqa: E402

JUDGES = ["webex_faithfulness", "webex_overstatement"]


def judge_scores(trace_ids: list[str]) -> dict[str, dict[str, dict]]:
    """{trace_id: {judge_name: {value, comment}}} via GET /api/public/v3/scores.

    v2 /scores returns 410 for orgs created on or after 2026-09-16. v3 has no flat
    traceId on a score (it is inside a `subject` object), so this asks once PER TRACE
    with ?traceId=... and needs no subject parsing at all.
    """
    base = os.environ["LANGFUSE_BASE_URL"].rstrip("/")
    auth = base64.b64encode(
        f"{os.environ['LANGFUSE_PUBLIC_KEY']}:{os.environ['LANGFUSE_SECRET_KEY']}".encode()).decode()
    out: dict[str, dict[str, dict]] = {}
    for trace_id in trace_ids:
        cursor = None
        while True:
            params = {"traceId": trace_id, "name": ",".join(JUDGES),
                      "fields": "details", "limit": 100}
            if cursor:
                params["cursor"] = cursor
            request = urllib.request.Request(
                f"{base}/api/public/v3/scores?{urllib.parse.urlencode(params)}",
                headers={"Authorization": f"Basic {auth}", "Accept": "application/json"})
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    body = json.loads(response.read().decode() or "{}")
            except urllib.error.HTTPError as error:
                detail = error.read().decode("utf-8", errors="replace")[:300]
                raise SystemExit(f"[stop] reading judge scores failed ({error.code}): {detail}\n"
                                 "Read them in the UI instead: open a turn's trace, click the root span.")
            for item in body.get("data", []):
                details = item.get("details") or {}
                out.setdefault(trace_id, {})[item.get("name")] = {
                    "value": item.get("value"),
                    "comment": item.get("comment") or details.get("comment") or ""}
            cursor = (body.get("meta") or {}).get("cursor")
            if not cursor or not body.get("data"):
                break
    return out


def fmt(value) -> str:
    return "    -" if value is None else f"{float(value):5.2f}"


def main() -> int:
    p = argparse.ArgumentParser(description="Checks vs judges for the newest Webex run.")
    p.add_argument("--days", type=float, default=2.0)
    a = p.parse_args()

    since = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=a.days)
    found = roots(since=since)
    newest: dict[str, str] = {}
    for o in found:
        newest[o.session_id.rsplit("-", 1)[0]] = o.session_id
    keep = set(newest.values())
    found = [o for o in found if o.session_id in keep]
    if not found:
        print("[none] no Webex turns found — run `python run.py --all` first.")
        return 0

    judged = judge_scores([o.trace_id for o in found])
    turns = turn_lookup()

    print(f"\n {'case':<21} turn  PASS  faith  over   flag     failed checks")
    details, flagged, missing = [], 0, 0
    for root in found:
        key, sc = score_root(root, turns)
        if sc is None:
            continue
        j = judged.get(root.trace_id, {})
        faith = j.get("webex_faithfulness", {}).get("value")
        over = j.get("webex_overstatement", {}).get("value")
        if faith is None and over is None:
            missing += 1
        passed = sc["turn_pass"][0] == 1
        failed = [n for n, (v, _) in sc.items() if v < 1 and n not in ("turn_pass", "turn_score")]
        values = [v for v in (faith, over) if v is not None]
        flag = ""
        if passed and values and min(values) < 0.7:
            flag = "JUDGE"   # judge stricter
        elif not passed and len(values) == 2 and min(values) >= 0.9:
            flag = "CHECK"   # check stricter
        flagged += bool(flag)
        print(f" {key[0]:<21} {key[1]:>4}  {'  ✓ ' if passed else '  ✗ '} {fmt(faith)} {fmt(over)}  "
              f"{flag:<7}  {', '.join(failed) or '—'}")
        if flag or any(v is not None and v < 1 for v in (faith, over)) or failed:
            details.append((key, root.trace_id, sc, j, failed))

    print("\n── details (every turn where something scored below 1) ──")
    for (case, turn), trace_id, sc, j, failed in details:
        print(f"\n{case} · turn {turn}   trace {trace_id}")
        for name in failed:
            print(f"   check {name:<26} {sc[name][0]:.2f}  {sc[name][1]}")
        for name in JUDGES:
            if name in j:
                print(f"   judge {name:<26} {float(j[name]['value']):.2f}  {j[name]['comment']}")

    print(f"\n[compared] {len(found)} turns · {flagged} flagged as a disagreement"
          + (f" · {missing} turn(s) with NO judge score — rule paused, still running, "
             "or the turn is older than the rule" if missing else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
