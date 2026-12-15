"""Freeze and restore the code that produced a reading.

Lab 2 needed none of this: its rounds are cumulative and `git checkout` is the undo. Here
rounds BRANCH — round 3 may start from round 1's build — so "start from an earlier build"
has to mean something on disk.

Pure file copying, deliberately. Which build to branch from is a decision and lives in
`loop.py` beside the other decisions; this file only carries it out.
"""

from __future__ import annotations

import shutil
from pathlib import Path

# EVERY file a round is allowed to change, and this list must match `loop-prompt/plan.md`
# exactly. It did not, and the gap is the kind that corrupts a measurement silently:
# `plan.md` permits editing the tool docstrings in `server/server.py`, a round did exactly
# that, and because this tuple omitted it the snapshot did not record it. Nothing failed —
# the builds were simply not the builds. A later branch would then restore agent.py and
# graph.py while leaving the newer server.py in place, producing a build that was never
# measured and whose score belongs to nothing.
#
# Whatever the brief allows the agent to change, the snapshot has to capture. Add to both
# or neither. The corpus and the rest of the server are excluded because no round may
# touch them.
BUILD_FILES = ("agent.py", "graph.py", "server/server.py")


def capture(builds_dir: Path, agent_dir: Path, label: str) -> Path:
    """Snapshot the current agent under `label`, replacing any earlier snapshot of it."""

    target = builds_dir / label
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)
    for name in BUILD_FILES:
        source = agent_dir / name
        if not source.exists():
            continue
        destination = target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    return target


def restore(builds_dir: Path, agent_dir: Path, label: str) -> None:
    """Put an earlier build back on disk. Reverting is not a change; it is a branch point."""

    root = builds_dir / label
    for path in root.rglob("*.py"):
        destination = agent_dir / path.relative_to(root)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)


def diff(builds_dir: Path, agent_dir: Path, label: str) -> str:
    """What actually changed between a frozen build and what is on disk now.

    The ground truth for attribution. An agent's own account of its round is the obvious
    alternative and it is not reliable: a run cut off at the turn cap loses its summary to
    "Reached max turns" in exactly the round you most need to understand. The files cannot
    be truncated.
    """

    import difflib

    out = []
    for name in BUILD_FILES:
        old = (builds_dir / label / name).read_text(encoding="utf-8").splitlines(keepends=True)
        new = (agent_dir / name).read_text(encoding="utf-8").splitlines(keepends=True)
        out.extend(difflib.unified_diff(old, new, f"a/{name}", f"b/{name}", n=2))
    return "".join(out)
