"""score.py, but reading traces through the v2 Observations API.

WHY THIS FILE EXISTS
    score.py uses `run_batched_evaluation`, which pages through GET /api/public/traces
    (or the v1 observations list). Langfuse orgs created on/after 2026-09-16 get
    HTTP 410 LEGACY_API_UNAVAILABLE_FOR_NEW_ORGANIZATION for those endpoints, and
    Langfuse Cloud removes them for everyone on 2026-11-16. The replacement is
    GET /api/public/v2/observations — so this script fetches every observation of the
    run there, rebuilds each turn (root span + its tool / plan observations), and then
    reuses score.py's own mapper logic, rules, golden dataset and composite gate.
    Same rules, same score names — only the read path changed. Scores are written with
    create_score (ingestion API), which is unaffected.

    python evals/score_v2.py --latest --chart        # newest run, no id to copy
    python evals/score_v2.py --session S2-onboarding-maya-xxxxxxxx
    python evals/score_v2.py --recent 30
    python evals/score_v2.py --session ... --dry-run   # score, don't push
    python evals/score_v2.py --session ... --chart     # + SVG chart in turn order, opened in Chrome
"""

import argparse
import datetime
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

# Lesson 12: set before score.py creates the client; the SDK default is too short for
# a multi-turn read (same reason shared/langfuse_reader.py raises it).
os.environ.setdefault("LANGFUSE_TIMEOUT", "120")

import score as S  # reuses langfuse client, GOLDEN, trajectory_of, planner_intent, checks  # noqa: E402

# Lesson 12: this copy is the eval loop's GATE (manifest eval_command). loop.py runs it
# with check=True, so it must fail LOUDLY: bounded retries for transient errors only,
# the API's own error body on failure, and non-zero exit codes —
#   0 scored · 1 nothing to score · 2 Langfuse error
ATTEMPTS = 4                                   # 1 call + 3 retries
TRANSIENT_STATUS = {408, 429, 500, 502, 503, 504}
TRANSIENT_NAMES = {"ReadTimeout", "ConnectTimeout", "ConnectError", "RemoteProtocolError",
                   "TimeoutError", "ConnectionError"}


def with_retry(what, call):
    """Run call(); retry transient failures with backoff; exit 2 on anything else."""
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return call()
        except Exception as exc:  # classified below, never swallowed
            status = getattr(exc, "status_code", None)
            transient = status in TRANSIENT_STATUS or type(exc).__name__ in TRANSIENT_NAMES
            if not transient or attempt == ATTEMPTS:
                detail = getattr(exc, "body", None) or str(exc)  # the body names the cause
                hint = {401: "check LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY in code/.env",
                        403: "the keys lack access to this project",
                        410: "a legacy endpoint was called — use the v2 API"}.get(status, "")
                print(f"[error] {what} failed ({f'HTTP {status}' if status else type(exc).__name__})"
                      f" after {attempt} attempt(s): {str(detail)[:500]}"
                      + (f"\n        {hint}" if hint else ""), file=sys.stderr)
                raise SystemExit(2)
            print(f"[retry] {what}: {type(exc).__name__} {status or ''} — retry "
                  f"{attempt}/{ATTEMPTS - 1} in {2 ** attempt}s", file=sys.stderr)
            time.sleep(2 ** attempt)


def _parse(value):
    """v2 returns input/output (and sometimes metadata) as raw strings — decode JSON."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (json.JSONDecodeError, ValueError):
            return value
    return value


def _norm(o) -> SimpleNamespace:
    meta = _parse(o.metadata)
    return SimpleNamespace(
        id=o.id, trace_id=o.trace_id, name=o.name, type=o.type,
        start_time=o.start_time, is_root=bool(o.is_root_observation),
        parent=o.parent_observation_id, session_id=o.session_id,
        input=_parse(o.input), output=_parse(o.output),
        metadata=meta if isinstance(meta, dict) else {},
    )



def latest_session(days: int = 7) -> str | None:
    """Session id of the newest instrumented run (read-only lookup).

    Looks at the root spans run.py opens ('<case> · turn N', type AGENT) and returns
    the session of the most recent one. Nothing is written to Langfuse.
    """
    since = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=days)
    newest, cursor = None, None
    while True:
        kw = dict(type="AGENT", from_start_time=since, limit=1000,
                  fields="core,basic,trace_context")
        if cursor:
            kw["cursor"] = cursor
        page = S.langfuse.api.observations.get_many(**kw)
        for o in page.data:
            if o.session_id and o.name and "· turn" in o.name:
                if newest is None or o.start_time > newest.start_time:
                    newest = o
        cursor = page.meta.cursor if page.meta else None
        if not cursor or not page.data:
            return newest.session_id if newest else None


def fetch(session_id=None, since=None) -> list[SimpleNamespace]:
    out, cursor = [], None
    while True:
        kw = dict(fields="core,basic,io,metadata", limit=1000)
        if cursor:
            kw["cursor"] = cursor
        if session_id:
            kw["session_id"] = session_id
        if since:
            kw["from_start_time"] = since
        page = with_retry("read observations", lambda: S.langfuse.api.observations.get_many(**kw))
        out += [_norm(o) for o in page.data]
        cursor = page.meta.cursor if page.meta else None
        if not cursor or not page.data:
            return out


def root_of(obs: list) -> SimpleNamespace | None:
    """The span run.py opened: '<case> · turn N' (as_type='agent')."""
    named = [o for o in obs if o.name and "· turn" in o.name]
    roots = named or [o for o in obs if o.is_root] or [o for o in obs if not o.parent]
    return sorted(roots, key=lambda o: o.start_time)[0] if roots else None



def score_id_for(trace_id: str, name: str) -> str:
    """Deterministic score id: the same turn + rule always maps to the same score."""
    return f"{trace_id}-{name}"


_DELETE_WARNED = False


def remove_old_scores(trace_id: str, names: set[str]) -> int:
    """Delete this trace's earlier scores of the same names that used random ids.

    Scores pushed before ids were made deterministic would otherwise stay next to the
    new ones. Best effort: if the delete endpoint is refused, warn once and carry on.
    """
    global _DELETE_WARNED
    try:
        old = S.langfuse.api.scores.get_many(trace_id=trace_id, limit=100).data
    except Exception as exc:  # listing refused -> nothing we can clean
        if not _DELETE_WARNED:
            print(f"[warn] could not list old scores ({exc.__class__.__name__}); "
                  "earlier duplicates, if any, are left in place")
            _DELETE_WARNED = True
        return 0
    n = 0
    for sc in old:
        if sc.name in names and sc.id != score_id_for(trace_id, sc.name):
            try:
                S.langfuse.api.legacy.score_v1.delete(sc.id)
                n += 1
            except Exception as exc:
                if not _DELETE_WARNED:
                    print(f"[warn] could not delete old score ({exc.__class__.__name__}); "
                          "earlier duplicates are left in place")
                    _DELETE_WARNED = True
                return n
    return n


def write_chart(rows, title: str, path: Path) -> Path:
    """Bar chart of turn_score in TURN ORDER (1 -> N), green = turn_pass, red = fail.

    Langfuse dashboard widgets can only sort bars by value, so this draws the
    conversation-order view locally. Plain SVG: no plotting dependency needed.
    Hover a bar in a browser to see which checks failed.
    """
    W, H, L, R, T, B = 900, 440, 60, 20, 60, 90
    pw, ph = W - L - R, H - T - B
    n = max(len(rows), 1)
    slot = pw / n
    bw = slot * 0.62
    esc = lambda t: (str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
           f'viewBox="0 0 {W} {H}" font-family="system-ui,sans-serif">',
           f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
           f'<text x="{L}" y="28" font-size="17" font-weight="600" fill="#111">'
           f'{esc(title)}</text>',
           f'<text x="{L}" y="47" font-size="12" fill="#666">turn_score per turn, in '
           f'conversation order · green = turn_pass, red = failed (hover for reasons)</text>']
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        y = T + ph * (1 - v)
        out.append(f'<line x1="{L}" y1="{y:.1f}" x2="{W-R}" y2="{y:.1f}" '
                   f'stroke="#e5e5e5"/>')
        out.append(f'<text x="{L-8}" y="{y+4:.1f}" font-size="11" fill="#666" '
                   f'text-anchor="end">{v:g}</text>')
    for i, ((case, turn), sc) in enumerate(rows):
        val = float(sc.get("turn_score") or 0)
        ok = sc.get("turn_pass") in (1, 1.0, True)
        failed = [k for k, v in sc.items()
                  if k not in ("turn_score", "turn_pass") and v is not None
                  and float(v) < 1]
        x = L + i * slot + (slot - bw) / 2
        h = ph * val
        y = T + ph - h
        color = "#2e9e5b" if ok else "#d64545"
        tip = f"turn {turn}: {val:.2f}" + (f" · failed: {', '.join(failed)}" if failed
                                         else " · all checks pass" if ok else " · failed")
        out.append(f'<g><title>{esc(tip)}</title>'
                   f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{h:.1f}" '
                   f'rx="3" fill="{color}"/></g>')
        out.append(f'<text x="{x+bw/2:.1f}" y="{y-6:.1f}" font-size="11" fill="#333" '
                   f'text-anchor="middle">{val:.2f}</text>')
        out.append(f'<text x="{x+bw/2:.1f}" y="{T+ph+18:.1f}" font-size="12" fill="#111" '
                   f'text-anchor="middle">{esc(turn)}</text>')
        if failed:
            short = {"tool_selection": "tool", "tool_necessity": "need", "fact_recall": "fact",
                     "tool_argument_correctness": "args", "tool_sequence": "order",
                     "call_efficiency": "repeat", "forbidden_avoided": "FORBID",
                     "intent_accuracy": "intent"}
            for j, name in enumerate(failed[:3]):
                out.append(f'<text x="{x+bw/2:.1f}" y="{T+ph+33+j*11:.1f}" font-size="10" '
                           f'fill="#d64545" text-anchor="middle">{esc(short.get(name, name[:6]))}</text>')
    out.append(f'<text x="{L+pw/2:.1f}" y="{H-12}" font-size="12" fill="#666" '
               f'text-anchor="middle">turn</text></svg>')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out), encoding="utf-8")
    return path



def open_in_browser(path: Path) -> None:
    """Open the chart in Chrome (macOS), else Safari, else the default browser.

    `open file.svg` on macOS uses whatever app owns .svg (e.g. an IDE), so ask for a
    browser by name; hover tooltips on the bars need a browser anyway.
    """
    import shutil
    import subprocess
    import webbrowser
    if sys.platform == "darwin" and shutil.which("open"):
        for app in ("Google Chrome", "Safari"):
            if subprocess.run(["open", "-a", app, str(path)],
                              capture_output=True).returncode == 0:
                return
    webbrowser.open(path.resolve().as_uri())

def main() -> int:
    p = argparse.ArgumentParser(description="Score a run via the v2 Observations API.")
    p.add_argument("--session")
    p.add_argument("--latest", action="store_true",
                   help="score the newest run (finds its session id for you)")
    p.add_argument("--recent", type=int, nargs="?", const=10, metavar="MINUTES")
    p.add_argument("--dry-run", action="store_true", help="print scores, don't push")
    p.add_argument("--clean", action="store_true",
                   help="also try to delete duplicate scores pushed before ids were fixed "
                        "(only needed for runs scored before 2026-10-11)")
    p.add_argument("--chart", action="store_true",
                   help="also save an SVG bar chart in turn order to 03-score-the-run/charts/")
    p.add_argument("--no-open", action="store_true",
                   help="with --chart: save the SVG but don't open it in the browser")
    a = p.parse_args()
    if a.latest:
        a.session = latest_session()
        if not a.session:
            print("[none] no instrumented run found in the last 7 days — run "
                  "02-instrument-agent/run.py first (wait ~30s after it finishes).")
            return 1
        print(f"[latest] newest run is {a.session}")
    if not a.session and not a.recent:
        p.error("pass --latest, --session <id> or --recent [MINUTES]")

    since = None
    if a.recent and not a.session:
        since = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=a.recent)
    target = f"session {a.session}" if a.session else f"the last {a.recent} minutes"
    print(f"[scoring v2] {target}")

    obs = fetch(session_id=a.session, since=since)
    by_trace = defaultdict(list)
    for o in obs:
        by_trace[o.trace_id].append(o)
    print(f"[fetched] {len(obs)} observations in {len(by_trace)} traces")

    rows, pushed, skipped, removed = [], 0, 0, 0
    for trace_id, items in by_trace.items():
        items.sort(key=lambda o: o.start_time)
        root = root_of(items)
        if root is None:
            continue
        md = root.metadata
        key = (str(md.get("case_id")), str(md.get("turn")))
        golden = S.GOLDEN.get(key)
        output = root.output if isinstance(root.output, str) else json.dumps(root.output or "")
        evals = S.deterministic_checks(
            input=root.input, output=output, expected_output=golden,
            metadata={"trajectory": S.trajectory_of(items),
                      "intent": S.planner_intent(items), "key": key},
        )
        if not evals:
            skipped += 1
            continue
        evals += S.headline(evaluations=evals)
        rows.append((key, {e.name: e.value for e in evals}))
        if not a.dry_run:
            if a.clean:
                removed += remove_old_scores(trace_id, {e.name for e in evals})
            for e in evals:
                # Fixed id per (trace, score name): Langfuse upserts on score id, so
                # re-scoring a run REPLACES its scores instead of adding duplicates.
                S.langfuse.create_score(trace_id=trace_id, name=e.name, value=e.value,
                                        data_type=e.data_type, comment=e.comment,
                                        score_id=score_id_for(trace_id, e.name))
                pushed += 1

    rows.sort(key=lambda r: (r[0][0], int(r[0][1]) if r[0][1].isdigit() else 0))
    names = ["tool_selection", "tool_necessity", "tool_argument_correctness", "tool_sequence",
             "call_efficiency", "forbidden_avoided", "fact_recall", "intent_accuracy",
             "turn_score", "turn_pass"]
    short = ["sel", "nec", "arg", "seq", "eff", "forb", "fact", "intent", "score", "PASS"]
    print("\n turn " + " ".join(f"{s:>6}" for s in short))
    for (case, turn), sc in rows:
        cells = []
        for n in names:
            v = sc.get(n)
            cells.append("     -" if v is None else f"{float(v):6.2f}")
        print(f" {turn:>4} " + " ".join(cells))

    if a.chart and rows:
        label = a.session or f"last-{a.recent}-min"
        path = write_chart(rows, f"Turn scores · {label}",
                           Path(__file__).resolve().parent / "charts" / f"{label}.svg")
        print(f"[chart] {path}")
        if not a.no_open:
            open_in_browser(path)

    if not a.dry_run:
        with_retry("flush scores", S.langfuse.flush)
    passed = sum(1 for _, sc in rows if sc.get("turn_pass") in (1, 1.0, True))
    print(f"\n[scored] {len(rows)} turns, {passed} passed, {skipped} without a golden row"
          + ("" if a.dry_run else f", {pushed} scores pushed (replacing earlier ones)"
             + (f", {removed} old duplicate scores deleted" if removed else "")))
    if not rows:
        print("[none] nothing scored — check the session id, or wait ~30s after a run.")
        return 1  # Lesson 12: a gate that scored nothing must not report success
    return 0


if __name__ == "__main__":
    sys.exit(main())
