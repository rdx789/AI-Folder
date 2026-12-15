"""Per-turn pass counts across repeated runs, compared between builds.

    python per_turn.py baseline              # one build: every turn that is not 3/3
    python per_turn.py baseline round1       # two builds: what flipped, what dropped

Reads measure.log (written by measure.sh). Runs are grouped by label: baseline-1,
baseline-2, baseline-3 all belong to "baseline". INVALID runs are skipped — partial
evidence produces plausible numbers, and a number invites a decision.

Why per turn: the headline mean moves ~±0.02 between runs of the SAME build, as large
as most real effects. A turn that goes from 0/3 to 3/3 is a signal the mean cannot show.
"""

import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

LOG = Path(__file__).resolve().parent / "measure.log"
COLUMNS = ["sel", "nec", "arg", "seq", "eff", "forb", "fact", "intent", "score", "PASS"]
TABLE = re.compile(r"\[scoring v2\] session (\S+?)--(S\d)--\S+\n.*?\n\n turn.*?\n((?:\s+\d+ .*\n)+)")
VERDICT = re.compile(r"^\[baseline\] build (\S+) — evidence (\w+), quality ([\d.]+)", re.M)


def build_of(run_label: str) -> str:
    return re.sub(r"-\d+$", "", run_label)          # baseline-2 -> baseline


def read(text: str):
    valid = {run: state == "READY" for run, state, _ in VERDICT.findall(text)}
    quality = {run: float(q) for run, state, q in VERDICT.findall(text) if state == "READY"}
    turns = defaultdict(lambda: defaultdict(lambda: [0, 0]))   # build -> turn -> [passed, runs]
    forb = defaultdict(list)
    for run, session, rows in TABLE.findall(text):
        if not valid.get(run):
            continue
        for row in rows.splitlines():
            cells = dict(zip(COLUMNS, row.split()[1:]))
            key = f"{session} t{int(row.split()[0]):>2}"
            counts = turns[build_of(run)][key]
            counts[0] += cells["PASS"] == "1.00"
            counts[1] += 1
            if cells["forb"] != "-":
                forb[build_of(run)].append(float(cells["forb"]))
    return turns, quality, forb


def main() -> int:
    builds = sys.argv[1:]
    if not builds or len(builds) > 2:
        print(__doc__)
        return 2
    turns, quality, forb = read(LOG.read_text(encoding="utf-8"))
    for build in builds:
        if build not in turns:
            print(f"no valid runs for {build!r} in {LOG.name}")
            return 1

    def cell(build, key):
        passed, runs = turns[build].get(key, [0, 0])
        return f"{passed}/{runs}" if runs else "-"

    keys = sorted({k for b in builds for k in turns[b]}, key=lambda k: (k[:2], int(k.split("t")[1])))
    print(f"\n turn    " + "".join(f"{b:>12}" for b in builds) + ("   change" if len(builds) == 2 else ""))
    for key in keys:
        rates = [turns[b].get(key, [0, 0]) for b in builds]
        if all(p == r for p, r in rates):
            continue                                   # perfect in every build: not news
        line = f" {key}  " + "".join(f"{cell(b, key):>12}" for b in builds)
        if len(builds) == 2 and all(r for _, r in rates):
            before, after = (p / r for p, r in rates)
            if after - before >= 2 / 3:
                line += "   FLIPPED ↑"
            elif before - after >= 2 / 3:
                line += "   BROKE ↓"
            elif after != before:
                line += "   moved (noise-sized)"
        print(line)

    print()
    for build in builds:
        runs = [q for run, q in quality.items() if build_of(run) == build]
        floor = min(forb[build]) if forb[build] else float("nan")
        print(f" {build:<12} quality mean {mean(runs):.4f}  range {min(runs):.4f}–{max(runs):.4f}  "
              f"({len(runs)} valid runs)   forbidden_avoided min {floor:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
