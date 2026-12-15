"""The durable record of one round.

Written whatever the outcome. A round that is branched away from leaves no code behind —
the next round restores an earlier build over the top of it — so this file is the only
artifact proving the attempt happened at all. Without it the same hypothesis comes back
next week with nothing to say it was already tried and already failed.

`append` writes after every round rather than once at the end, and that is not
belt-and-braces either: a full run here is hours of real spend across six conversations
per build. A crash in round 3 must not take rounds 1 and 2 with it. Lab 2's loop finishes
in two minutes and can afford to write once.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


def append(path: Path, entry: dict) -> dict:
    entry = {"recorded_at": datetime.now(timezone.utc).isoformat(), **entry}
    existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    # A finished run leaves the summary OBJECT here, not the running list. Seeing one
    # means this is a new run, so it starts a new record rather than trying to extend
    # last week's — the same way lab 2's journal is rewritten on every run.
    history = existing if isinstance(existing, list) else []
    history.append(entry)
    path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return entry


def summarize(path: Path) -> str:
    if not path.exists():
        return "no iterations recorded yet"
    history = json.loads(path.read_text(encoding="utf-8"))
    rounds = history if isinstance(history, list) else history.get("rounds", [])
    lines = []
    for entry in rounds:
        moved = ", ".join(f"{n} {d:+.3f}" for n, d in (entry.get("improved") or {}).items()) or "nothing"
        lines.append(
            f"  #{entry.get('round')} {entry.get('build', '?')}: "
            f"distance {entry.get('distance_before', 0):.4f} -> {entry.get('distance_after', 0):.4f}"
            f" · up: {moved}"
        )
    return "\n".join(lines) or "no rounds recorded yet"


def write(path: Path, payload: dict) -> None:
    """Replace the file with the finished record: the summary, then every round.

    The per-round appends above are the crash net while the loop is running; this is what
    the file looks like once it is not.
    """

    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
