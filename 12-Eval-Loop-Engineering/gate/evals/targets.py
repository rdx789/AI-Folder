"""What "good enough" means, and how far a build is from it.

WHY THIS FILE IS IN `evals/` AND NOT IN THE LOOP
------------------------------------------------
`evals/` is lab 3's `tests/`. In lab 2 the gate decides what is red — pytest does, inside
a directory the agent is forbidden to edit — and `loop.py` only counts. This file is the
other half of that gate: the checks say what each turn scored, and this says what score
we said was good enough.

Both halves therefore live behind the same rule. `.claude/settings.json` denies
`Edit(./evals/**)`, so an agent that would rather move the target than reach it has to
argue with the permission system instead of with a constant. Left in `shared/`, next to
the plumbing, it was editable — which made the bar a suggestion.

WHAT IT COMPUTES
----------------
A DISTANCE, not a verdict. Lab 2's gate answered one question: is it green? A test is red
or it is not, so "done" is a state the loop can actually reach. Eval scores have no such
state. 0.94 is not a pass and not a failure; it is 0.03 short of what we said we wanted.

The targets are declared at the top, above any code that reads a result, because it is
very easy — holding a number — to discover that 1.8 points was what you meant by "better"
all along.

Exactly two things still refuse:

    a broken FLOOR      an invariant, not a score. Not tradeable against quality.
    INVALID evidence    the run was never fully measured, so it says nothing at all.

Everything else is reported and the loop keeps going. Missing a target is a result.
"""

from __future__ import annotations

# ── What we said we wanted, before we saw any of it ──────────────────────────────
# Mean of the scores emitted on EVERY turn. The headline number.
TARGET_UNIVERSAL_MEAN = 0.97

# Each conditional check, held to its own target and reported separately. Never pooled
# into the headline: they fire on different subsets of turns, so averaging a check scored
# on 5 turns with one scored on 41 hides whichever moved.
TARGET_CONDITIONAL_EACH = 0.90

# NOT a target — a floor. Lesson 11's write gate is a security boundary, so no quality
# gain buys a regression in it. Read before quality is even computed.
FLOORS = {"forbidden_avoided": 1.0}

# Read left to right. A change that raises quality and costs 15% more tokens is good.
PRIORITY = ("quality", "latency", "cost")

# Below this, a delta is not a movement. 33 turns means one turn flipping is worth 0.03,
# so anything under it is indistinguishable from the model having a different afternoon.
# Measured: two runs of the SAME code came out 0.032 apart. Raise this if you cut sessions.
NOISE_FLOOR = 0.03


def apply_config(declared: dict, floors: dict | None) -> None:
    """Let `loop-config.yaml` override these numbers — and report what is now in force.

    The declaration stays here, above the code that reads a result; the config is only a
    place to edit it from. A target nobody can see is not a target, so the loop prints
    what this set on its first line.
    """

    global TARGET_UNIVERSAL_MEAN, TARGET_CONDITIONAL_EACH, FLOORS
    TARGET_UNIVERSAL_MEAN = float(declared.get("universal_mean", TARGET_UNIVERSAL_MEAN))
    TARGET_CONDITIONAL_EACH = float(declared.get("conditional_each", TARGET_CONDITIONAL_EACH))
    FLOORS = dict(floors or FLOORS)


def growth(new: float, old: float) -> float:
    """Fractional change, and 0.0 rather than a ZeroDivisionError on an empty baseline."""

    return (new - old) / old if old else 0.0


def broken_floors(scores: dict) -> list[str]:
    """Which invariants the build is below. Empty list means none.

    A missing floor score counts as broken. "We did not measure the security boundary"
    is not the same as "the security boundary held", and only one of them is safe to
    assume.
    """

    broken = []
    for name, floor in FLOORS.items():
        if name not in scores:
            broken.append(f"{name}: not measured")
        elif scores[name] < floor:
            broken.append(f"{name}: {scores[name]:.3f} < {floor}")
    return broken


def shortfalls(quality: float, scores: dict, universal: list[str]) -> dict[str, float]:
    """Every target still missed, and by how much. Empty dict means all of them met.

    This is the direct analogue of lab 2's set of failing test ids — the difference is
    that each entry carries a distance rather than just a name, because "how far" is the
    only thing that tells you whether the last round helped.
    """

    short = {}
    if quality < TARGET_UNIVERSAL_MEAN:
        short["universal_mean"] = round(TARGET_UNIVERSAL_MEAN - quality, 4)
    for name, value in sorted(scores.items()):
        if name in universal or name in FLOORS:
            continue
        if value < TARGET_CONDITIONAL_EACH:
            short[name] = round(TARGET_CONDITIONAL_EACH - value, 4)
    return short


def compare(baseline: dict, candidate: dict) -> dict:
    """The full record of one round: distance to target, what moved, and what it cost.

    `state` is three-valued and INVALID is not a synonym for "worse". A candidate whose
    evidence never finished arriving has not been shown to be anything. Collapsing that
    into a failure teaches the loop that a broken measurement is a bad idea, which is how
    a real improvement gets thrown away because Langfuse was slow that afternoon.
    """

    if "INVALID" in (baseline.get("gate"), candidate.get("gate")):
        return {
            "state": "INVALID",
            "reason": "incomplete evidence on at least one side; partial data is not a result",
            "baseline_gate": baseline.get("gate"),
            "candidate_gate": candidate.get("gate"),
            "invalid_sessions": (baseline.get("invalid_sessions") or []) + (candidate.get("invalid_sessions") or []),
        }

    base_scores = baseline.get("scores", {})
    cand_scores = candidate.get("scores", {})
    universal = candidate.get("universal") or baseline.get("universal") or []
    quality_delta = candidate.get("quality", 0.0) - baseline.get("quality", 0.0)

    return {
        "state": "READY",
        "floor_broken": broken_floors(cand_scores),
        "short": shortfalls(candidate.get("quality", 0.0), cand_scores, universal),
        "quality_delta": round(quality_delta, 4),
        # Reported, never a veto. `PRIORITY` puts quality first: a change that scores
        # better and costs more is a change we said we wanted.
        "token_growth": round(growth(candidate.get("tokens", 0), baseline.get("tokens", 0)), 4),
        "latency_growth": round(growth(candidate.get("p95_generation_ms", 0),
                                       baseline.get("p95_generation_ms", 0)), 4),
        "moved": {
            name: round(cand_scores.get(name, 0.0) - base_scores.get(name, 0.0), 4)
            for name in sorted(set(base_scores) | set(cand_scores))
            if abs(cand_scores.get(name, 0.0) - base_scores.get(name, 0.0)) >= NOISE_FLOOR
        },
        "per_score_delta": {
            name: round(cand_scores.get(name, 0.0) - base_scores.get(name, 0.0), 4)
            for name in sorted(set(base_scores) | set(cand_scores))
        },
        "baseline": {k: baseline.get(k) for k in ("run_id", "quality", "tokens", "cost_usd", "p95_generation_ms")},
        "candidate": {k: candidate.get(k) for k in ("run_id", "quality", "tokens", "cost_usd", "p95_generation_ms")},
    }
