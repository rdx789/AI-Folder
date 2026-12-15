"""What the planner decided on each turn, across the runs of one build.

    python inspect_plan.py baseline

For every turn: the intent, whether the planner said a lookup was needed
(requires_tools), how many tools select offered, and which tools were called — per run.
Read from the `trajectory` metadata run.py writes on each turn's root span. Free: it
only reads Langfuse.

This is the evidence behind a prediction: "the turns where select offered nothing"
is a list you can read, not a guess.
"""

import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("LANGFUSE_TIMEOUT", "120")
from dotenv import find_dotenv, load_dotenv  # noqa: E402

load_dotenv(find_dotenv())
from langfuse import get_client  # noqa: E402

LOG = Path(__file__).resolve().parent / "measure.log"
ATTEMPTS = 4


def with_retry(what, call):
    """Bounded retries for transient failures only; anything else stops with the cause."""

    for attempt in range(1, ATTEMPTS + 1):
        try:
            return call()
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            transient = status in {408, 429, 500, 502, 503, 504} or "Timeout" in type(exc).__name__
            if not transient or attempt == ATTEMPTS:
                detail = getattr(exc, "body", None) or exc
                sys.exit(f"[error] {what} failed ({status or type(exc).__name__}): {str(detail)[:400]}")
            time.sleep(2 ** attempt)


def sessions_of(label: str) -> list[str]:
    found = re.findall(rf"langfuse session: ({re.escape(label)}-\d+--S\d--\S+)", LOG.read_text())
    return sorted(set(found))


def roots(api, session_id: str) -> list:
    filt = json.dumps([{"type": "string", "column": "sessionId", "operator": "=", "value": session_id}])
    out, cursor = [], None
    while True:
        page = with_retry("read observations", lambda: api.observations.get_many(
            filter=filt, fields="core,basic,metadata", expand_metadata="trajectory",
            limit=100, cursor=cursor))
        out += [o for o in page.data if getattr(o, "is_root_observation", False)]
        cursor = getattr(page.meta, "cursor", None)
        if not cursor:
            return out


PLAN_LOG = Path(__file__).resolve().parent / "plan_log.jsonl"


def local_rows(label: str) -> list[dict]:
    """Rows run.py wrote for this label (written from round 15 on), newest run last."""

    if not PLAN_LOG.exists():
        return []
    rows = []
    for line in PLAN_LOG.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if re.match(rf"{re.escape(label)}-\d+--", row.get("run", "")):
            rows.append(row)
    return rows


def main() -> int:
    label = sys.argv[1] if len(sys.argv) > 1 else "baseline"
    local = local_rows(label)
    if local:
        table = defaultdict(list)
        for row in local:
            table[f"{row['session'].split('-')[0]} t{row['turn']:>2}"].append(
                f"r{row['run'].split('--')[0].rsplit('-', 1)[1]}: {row['intent'] or '?'} "
                f"req={'T' if row['requires_tools'] else 'F'} offered={row['offered']} "
                f"called={','.join(row['called']) or '-'}")
        for key in sorted(table, key=lambda k: (k[:2], int(k.split('t')[1]))):
            print(f"{key}  " + "   |   ".join(sorted(table[key])))
        return 0
    print("[note] no local plan_log.jsonl rows for this label; reading Langfuse, which is "
          "often incomplete for old runs", file=sys.stderr)
    sessions = sessions_of(label)
    if not sessions:
        sys.exit(f"no sessions for {label!r} in {LOG.name}")
    api = get_client().api
    table = defaultdict(list)          # "S2 t 9" -> one cell per run
    for session_id in sessions:
        run = re.search(r"-(\d+)--", session_id).group(1)
        for root in roots(api, session_id):
            name = root.name or ""
            m = re.match(r"(S\d)\S* · turn (\d+)", name)
            if not m:
                continue
            meta = root.metadata if isinstance(root.metadata, dict) else {}
            traj = meta.get("trajectory")
            if isinstance(traj, str):
                try:
                    traj = json.loads(traj)
                except ValueError:
                    traj = {}
            traj = traj or {}
            called = [c.get("tool") for c in traj.get("calls") or []]
            table[f"{m.group(1)} t{int(m.group(2)):>2}"].append(
                f"r{run}: {traj.get('intent') or '?'} req={'T' if traj.get('requires_tools') else 'F'} "
                f"offered={len(traj.get('tools_available') or [])} called={','.join(called) or '-'}"
                + (f" mem={str(traj['answer_in_memory'])[:40]!r}" if traj.get("answer_in_memory") else ""))
    for key in sorted(table, key=lambda k: (k[:2], int(k.split('t')[1]))):
        print(f"{key}  " + "   |   ".join(sorted(table[key])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
