"""The eval loop: lab 2's harness, with a gate that cannot say "done".

    evidence -> diagnose -> claude -p -> re-evaluate -> closer? -> again, or stop

Read `main` first — it is the whole loop in a dozen lines, one call per stage. Everything
above it is a single-purpose helper that stage calls. Put this file beside
`02-coding-loop/loop.py` and diff them: the skeleton is deliberately identical, and what
differs is exactly what changes when a gate stops being deterministic.

WHAT THE DIFF SHOWS
-------------------
Lab 2's gate returned a count of red tests, and `0` was a state the loop could reach. So
the GATE decided when the work was done, and the budgets were a safety net that normally
never fired.

An eval score has no such state. 0.94 is not a pass and not a failure — it is 0.03 short
of a target somebody declared in advance. So here the gate only ever reports a DISTANCE,
and the thing that actually ends the loop is the budget. That inversion is the lesson:

    lab 2   the gate stops the loop, the budget is insurance
    lab 3   the budget stops the loop, the gate is the scoreboard

Three budgets, same three as lab 2, and they matter more here because nothing else will
stop you:

    --max-iterations   how many rounds we run at all
    --max-turns        how much rope the agent gets inside ONE round (passed through)
    --max-seconds      the wall clock, which catches everything the other two miss —
                       and it is passed INTO the agent call as a timeout, because a
                       budget only checked between rounds cannot stop a call that hangs
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

sys.path.insert(0, str(Path(__file__).resolve().parent / "evals"))

from evals import targets
from evals.targets import compare
from shared import builds, journal
from shared.langfuse_reader import read_sessions, wait_for_traces

LAB_DIR = Path(__file__).resolve().parent
AGENT_DIR = LAB_DIR.parent / "agent"
BUILDS_DIR = LAB_DIR / "builds"


@dataclass
class Gate:
    """What the evals said. `short` is what the loop actually steers on.

    The direct analogue of lab 2's `Gate`, and the fields line up one for one:
    `red` (which test ids are failing) becomes `short` (which targets are missed, and by
    how much), and `failed` counts it either way. The difference is that every entry here
    carries a distance, because "how far" is the only thing that says whether the last
    round helped.
    """

    run_id: str
    scores: dict[str, float] = field(default_factory=dict)
    quality: float = 0.0                       # mean of the universal scores — the headline
    tokens: int = 0
    cost_usd: float = 0.0
    p95_ms: float = 0.0
    state: str = "READY"                       # READY | INVALID — never a pass/fail
    short: dict[str, float] = field(default_factory=dict)   # target -> gap still to close
    floor_broken: list[str] = field(default_factory=list)
    sessions: list[str] = field(default_factory=list)
    raw: dict = field(default_factory=dict)

    @property
    def failed(self) -> int:
        """How many declared targets are still missed. Lab 2 counted red tests."""

        return len(self.short)

    @property
    def distance(self) -> float:
        """Total gap left to close. This is the number a round is judged on.

        Summing the gaps is crude — it adds a headline mean to a conditional check — and
        it is deliberately crude. It exists to answer one question the loop must answer
        without a human: did this round get closer? The per-score breakdown underneath is
        what you actually read.
        """

        return round(sum(self.short.values()), 4)


@dataclass
class Run:
    """What one agent call did, read from its own report rather than inferred."""

    exit_code: int
    transcript: str
    turns: int = 0
    cost_usd: float = 0.0
    stop_reason: str = ""
    subtype: str = ""
    denials: int = 0

    @property
    def hit_budget(self) -> bool:
        """Did the TURN BUDGET run out, as opposed to the work finishing?

        Conflating those two is how a loop retries a truncated run forever — and here it
        is worse than in lab 2. A round cut off mid-edit leaves the agent half-applied,
        and the next stage spends real money re-scoring that half-applied state as if it
        were a finished experiment.

        Read `subtype`, not `stop_reason`. They answer different questions: `stop_reason`
        is the API's reason for ending the last message, and a run cut off at the cap
        almost always reports `tool_use` — the model was mid-request for another tool.
        The CLI's own verdict is `subtype`, which says `error_max_turns`. The exit code is
        the fallback for a report we could not parse at all.
        """

        return self.subtype == "error_max_turns" or (not self.subtype and self.exit_code != 0)


def load_config(path: Path) -> dict:
    """The dials, from YAML. Everything here changes what the loop does."""

    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def run_id_for(label: str, session: str, tag: str) -> str:
    """The exact Langfuse id one build's one conversation is tagged with.

    The build label alone is NOT enough, and this cost a phase-0 run to learn: re-run the
    loop and `v0-baseline--S6` collides with the previous execution's traces, so the
    scorer grades 8 traces for a 4-turn conversation and the "baseline" is two runs
    averaged together. The per-execution tag is what keeps a comparison a comparison.
    """

    return f"{label}--{session}--{tag}"


def run_session(manifest: dict, label: str, session: str, turns: int, tag: str) -> None:
    """Replay one conversation through the CURRENT agent, then score what it produced.

    Two commands, and the first is the half that is easy to forget. `score.py` reads
    finished traces; it does not create any. Run only the scorer and you score whatever
    was already in Langfuse — which is the previous build — and your change will look
    like it did nothing at all.

    The run id goes through the environment because these commands belong to your
    project, not to this harness: the only contract is "tag your traces with
    NOVAOPS_RUN_ID". Tagging is what makes the comparison exact. Reusing an earlier id
    merges two builds into one unreadable pile of traces, and that cannot be undone
    after the fact.
    """

    run_id = run_id_for(label, session, tag)
    env = {**os.environ, "NOVAOPS_RUN_ID": run_id, "NOVAOPS_RUN_LABEL": label}
    # Resolved against LAB_DIR, not the process cwd. `project_root: "."` means "where the
    # manifest lives", which is a fixed place; resolving it against the cwd instead made
    # the loop work only when launched from inside its own folder, and fail with a bare
    # exit 2 when run as `python 03-eval-loop/loop.py` from one level up.
    root = (LAB_DIR / manifest.get("project_root", ".")).resolve()
    fill = {"$SESSION": session, "$TURNS": str(turns), "$RUN_ID": run_id}

    for key, what in (("generate_command", "replay"), ("eval_command", "score")):
        command = [fill.get(part, part) for part in manifest[key]]
        print(f"[{what}] {' '.join(command)}", flush=True)
        subprocess.run(command, cwd=root, env=env, check=True, timeout=1800)
        if key == "generate_command":
            # The replay has flushed; Langfuse has not necessarily ingested. Scoring now
            # would grade whatever happens to be queryable — measured here as 0 of 4.
            seen = wait_for_traces(run_id, turns)
            print(f"[ingest] {seen}/{turns} traces queryable", flush=True)


def run_gate(manifest: dict, config: dict, label: str, args: argparse.Namespace,
             tag: str = "") -> Gate:
    """Score the build that is currently on disk, and measure it against the targets.

    This is lab 2's `run_gate`, and it is the only stage that genuinely had to be
    rewritten. Lab 2 shelled out to pytest and got an answer in two seconds, for free,
    identical every time. This one runs the agent over six real conversations, waits for
    an asynchronous store to finish ingesting them, and gets a different number each time
    even when the code did not change.
    """

    sessions = list(config.get("sessions") or [manifest.get("session", "S2")])
    for session in sessions:
        run_session(manifest, label, session,
                    int((manifest.get("sessions") or {}).get(session, 12)), tag)
    deadline = int((config.get("langfuse") or {}).get("poll_deadline_seconds", 300))
    summary = read_sessions(manifest, sessions, label, deadline_seconds=deadline, tag=tag)
    summary["universal"] = manifest.get("score_names", [])

    scores = summary.get("scores", {})
    return Gate(
        run_id=summary.get("run_id", label),
        scores=scores,
        quality=summary.get("quality", 0.0),
        tokens=int(summary.get("tokens", 0)),
        cost_usd=float(summary.get("cost_usd", 0.0)),
        p95_ms=float(summary.get("p95_generation_ms", 0.0)),
        state=summary.get("gate", "READY"),
        short=targets.shortfalls(summary.get("quality", 0.0), scores, manifest.get("score_names", [])),
        floor_broken=targets.broken_floors(scores),
        sessions=summary.get("sessions", sessions),
        raw=summary,
    )


def build_prompt(plan: str, gate: Gate, iteration: int, proposal: str, resume: bool) -> str:
    """The brief plus the current evidence — and on a fresh session, the brief every time.

    Lab 2 resumes one session, so it sends the plan once and afterwards sends only what
    changed. This loop starts a FRESH session each round (see `call_agent`), which means
    the agent has no memory of the brief and it has to be re-sent every round. That is the
    bill for a fresh session, and it is paid in input tokens rather than in turns.
    """

    header = plan if (iteration == 1 or not resume) else f"--- round {iteration} ---"
    return (
        f"{header}\n\n"
        f"--- where the current build stands ---\n\n{render_gap(gate)}\n\n"
        f"--- the proposal for this round ---\n\n{proposal}\n\n"
        "Apply the proposal. Change only the levers it names, and only in the files the "
        "plan allows. Do not edit evals/, tests/ or data/sessions.json. When you are done, "
        "say which lines you changed and which score each change is aimed at."
    )


def call_agent(prompt: str, max_turns: int, agent_cmd: list[str], session: str, first: bool,
               timeout: float | None = None) -> Run:
    """One bounded, non-interactive agent run.

    `-p` is headless: no TTY, no approval prompts, stdout is the transcript and the exit
    code is the verdict. Everything that keeps it safe — the allowlist, the deny rules,
    the test-edit hook — lives in .claude/settings.json, not in this prompt.

    `--settings` passes that file explicitly rather than relying on Claude Code finding
    it. A project `.claude/settings.json` has its `allow` entries IGNORED until you have
    trusted the workspace, which a headless run cannot do — so without this flag the loop
    loses its allowlist and stalls on the first command — it warns on stderr and names the
    repo root to trust, but by then the round is already being refused. (Deny rules and
    hooks bind either way; it is only the permissive half that needs your say-so.)

    `--output-format json` is what makes the journal worth reading. It reports what the
    run actually did: how many turns it spent, what it cost, why it stopped, and how many
    times a permission rule refused it. In a lab whose rounds cost real money, a harness
    that cannot say what a round cost is asking you to take the budget on faith.

    TRADE-OFF — fresh vs resume, and this lab answers it the OPPOSITE way to lab 2.
    Lab 2 resumes one session all the way through and measured that as cheaper: the same
    work took 2 rounds and $0.95 resumed, against 3 rounds and $1.38 fresh, because a
    resumed agent does not re-read code it wrote thirty seconds ago.

    Two things make this lab different, and both point the other way:

      * Rounds BRANCH. Round 3 may start from round 1's build, so a resumed session
        would be remembering code that is no longer on disk — and arguing from it.
      * The evidence is NOISY. Scores move run to run with the code unchanged. A session
        carrying round 1's numbers will reason from a measurement that has since been
        superseded, and it cannot tell the difference between that and a real regression.

    So: same dial, opposite setting, and the reason is the shape of the work rather than
    a preference. `--session resume` is here if you want to measure it yourself.
    """

    session_flag = ["--session-id", session] if first else ["--resume", session]
    try:
        result = subprocess.run(
            [*agent_cmd, "-p", *session_flag,
             "--max-turns", str(max_turns),
             "--settings", str(LAB_DIR / ".claude/settings.json"),
             "--output-format", "json"],
            # The prompt goes in on STDIN, not as an argv value. It is generated text: the
            # moment a `---` heading or a line of eval output lands at the front of it, the
            # CLI's argument parser reads it as a flag and the run dies with
            # `error: unknown option` before one token is spent. Prompts are data, and data
            # does not belong in argv.
            cwd=LAB_DIR, input=prompt, capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        # An unattended loop with no timeout here has no wall clock at all: `stop_reason`
        # is only consulted between rounds, so a call that never returns is never
        # interrupted by it. 124 is the conventional timeout exit code, and a non-zero
        # exit with no parseable report is exactly what `hit_budget` reads as "stopped
        # early", which is what this was.
        return Run(exit_code=124, transcript=f"agent call exceeded {timeout:.0f}s and was killed")
    return parse_run(result)


def parse_run(result: subprocess.CompletedProcess) -> Run:
    """Read the agent's own report of the run, falling back to the exit code.

    A crashed or killed agent may print nothing parseable, so every field degrades to a
    sane default rather than taking the loop down with it.
    """

    raw = (result.stdout or "").strip()
    run = Run(exit_code=result.returncode, transcript=(result.stdout + result.stderr)[-4000:])
    try:
        report_json = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
    except (ValueError, json.JSONDecodeError):
        return run

    run.turns = int(report_json.get("num_turns", 0))
    run.cost_usd = float(report_json.get("total_cost_usd", 0.0))
    run.stop_reason = str(report_json.get("stop_reason") or report_json.get("terminal_reason") or "")
    run.subtype = str(report_json.get("subtype") or "")
    run.denials = len(report_json.get("permission_denials") or [])
    run.transcript = str(report_json.get("result", ""))[-4000:] or run.transcript
    return run


def diagnose(gate: Gate, args: argparse.Namespace, agent_cmd: list[str]) -> str:
    """One bounded proposal, produced in a context that is then thrown away.

    The subagent exists for the CALLER's benefit: traces are enormous and repetitive, and
    reading them here would push the task out of the window by round three, with every
    later round still paying for every earlier round's raw evidence.

    WATCH THE BUDGET HERE — `--max-turns` DOES NOT BOUND A SUBAGENT.
    The cap applies to this call's own turns. Delegating to a subagent costs the parent
    ONE turn no matter how much work happens inside it. Measured on this lab: a
    diagnose call reported `1 turns` and `$1.11` — a turn cap of 25 bounded nothing,
    because 24 of them were never going to be used.

    So the turn cap is not the control on this stage; the wall clock and the per-round
    cost readout are. If you want the diagnosis itself bounded, bound it in the
    subagent's own definition — or read the cost after every round, which is why the
    loop prints it.
    """

    if args.no_diagnose:
        return "(diagnosis skipped — applying the plan directly)"

    # Scope the reading, or it wanders. Given only score means, a diagnose call was
    # observed reading `loop.py --help`, the eval selftest, the build snapshots and its
    # own activity log — reverse-engineering the harness instead of diagnosing the agent.
    # The gap report below now carries each check's own failure comment, which is the
    # evidence that makes that exploration unnecessary.
    prompt = (
        "Use the eval-diagnostician subagent. Give it the gap report below and have it "
        "return 2 to 5 bounded changes. For each, name the file, the lever, the score it "
        "targets and the direction you expect.\n\n"
        "Scope: read ONLY ../agent/agent.py, ../agent/graph.py and ../agent/server/server.py. "
        "Do not read or run the harness (loop.py, shared/, builds/, logs) and do not read "
        "evals/ — the gap report already tells you what every check said, and the golden "
        "answers are not yours to look at. Diagnose the agent, not the scaffolding.\n\n"
        "Print only what the subagent returns.\n\n"
        f"--- gap to target ---\n\n{render_gap(gate)}"
    )
    run = call_agent(prompt, args.max_turns, agent_cmd, str(uuid.uuid4()), first=True,
                     timeout=args.diagnose_seconds)
    print(f"[diagnose] {run.turns} turns ${run.cost_usd:.2f}")
    return run.transcript


def review(diff_text: str, before: Gate, after: Gate, said: str,
           args: argparse.Namespace, agent_cmd: list[str]) -> dict:
    """Decide whether this build is worth building on — and attribute what moved.

    WHY A MODEL AND NOT A COMPARISON. A rule can rank two numbers; it cannot say WHICH of
    a round's changes produced them. A round makes two to five changes at once, so a
    better headline is a strong reason to keep the build and a weak reason to believe any
    particular change worked. Recording "quality +0.012" and moving on means round two
    starts from a build nobody can explain, and by round three the chain of reasoning is
    gone.

    Measured, and this is why the stage exists: a round improved the headline (0.9479 ->
    0.9597, closer to target) while one conditional check dipped under its own threshold.
    A summed-distance rule read that as "further away" and branched off the better build.
    The judgement — is a small dip in one check worth a real gain in the ship metric? —
    is not arithmetic.

    The hard vetoes stay out of the model's hands. A broken floor and INVALID evidence are
    refusals, not opinions, and `pick_baseline` applies them whatever this returns.
    """

    if not diff_text.strip():
        return {"keep": True, "reasoning": "no change to review"}

    prompt = (
        "You are reviewing one round of an improvement loop. Decide whether to KEEP this "
        "build as the base for the next round, and attribute what moved.\n\n"
        f"--- the diff this round applied ---\n\n{diff_text[:12000]}\n\n"
        f"--- what the agent said it did ---\n\n{said[:2000]}\n\n"
        f"--- before ---\n{render_gap(before)}\n\n--- after ---\n{render_gap(after)}\n\n"
        "A better headline (the five-score mean) is a strong reason to keep. A dip in one "
        "conditional check is not by itself a reason to discard, but say what it cost.\n\n"
        "Be honest about what you CANNOT attribute: several changes landed together, and "
        "the run-to-run noise on this sample is real, so some movement is not caused by "
        "anything. Name which changes you believe moved which score, which you cannot "
        "separate, and what the next round should isolate to find out.\n\n"
        "If any score looks low because the EXPECTATION is wrong rather than the agent — a "
        "golden row demanding a tool the turn does not need, a required fact no reasonable "
        "answer would contain, two intents that are both defensible — say so under a "
        "'Evaluator concerns' heading and propose no agent change for it. An agent bent to "
        "match a bad golden row is worse than one that fails it honestly.\n\n"
        "End with exactly one line: KEEP or BRANCH."
    )
    run = call_agent(prompt, args.max_turns, agent_cmd, str(uuid.uuid4()), first=True,
                     timeout=args.review_seconds)
    keep = run.transcript.strip().upper().endswith("KEEP")
    print(f"[review] {'KEEP' if keep else 'BRANCH'} ({run.turns} turns ${run.cost_usd:.2f})")
    return {"keep": keep, "reasoning": run.transcript[-3000:], "cost_usd": run.cost_usd}


def render_gap(gate: Gate) -> str:
    """The scoreboard, as the agent and the terminal both see it.

    Distances, not verdicts. Nothing here says pass or fail, because nothing measured
    here is a pass or a fail.
    """

    lines = [f"build {gate.run_id} — evidence {gate.state}, "
             f"quality {gate.quality:.4f}, {gate.tokens:,} tokens, p95 {gate.p95_ms:.0f} ms"]
    if gate.floor_broken:
        lines.append(f"FLOOR BROKEN: {'; '.join(gate.floor_broken)}")
    if not gate.short:
        lines.append("every declared target met")
    for name, gap in sorted(gate.short.items(), key=lambda kv: -kv[1]):
        n = (gate.raw.get("score_counts") or {}).get(name)
        seen = f", over {n} turns" if n else ""
        lines.append(f"  short {gap:+.4f}  {name}  "
                     f"(now {gate.scores.get(name, gate.quality):.4f}{seen})")

    # Coverage for every score, short or not. "0.70 over 5 turns" and "0.70 over 41" are
    # different findings, and the second one is the only one worth a round.
    counts = gate.raw.get("score_counts") or {}
    if counts:
        lines.append("  all scores: " + ", ".join(
            f"{n}={gate.scores[n]:.2f}/{counts.get(n, '?')}t" for n in sorted(gate.scores)))
    return "\n".join(lines)


def findings(before: Gate, after: Gate) -> dict:
    """What this round achieved, read off the scoreboard rather than the transcript.

    Same three buckets as lab 2's `findings`, measured differently: `fixed` becomes
    `improved`, `broke` becomes `regressed`. This exists for the same reason it did
    there — an agent that hit `--max-turns` loses its own summary to "Error: Reached max
    turns" in exactly the round you most want to understand. The scoreboard cannot be
    truncated.

    A movement under `NOISE_FLOOR` is not reported at all. With 33 turns, one turn
    flipping is worth 0.03, so a smaller delta is indistinguishable from the model having
    a different afternoon — and naming it would invite exactly the over-reading this
    lesson is about.
    """

    if "INVALID" in (before.state, after.state):
        # Partial evidence produces perfectly plausible deltas, and every one of them is
        # an artifact of which traces happened to arrive first. Reporting them would be
        # worse than reporting nothing, because a number invites a decision.
        return {"improved": {}, "regressed": {}, "still_short": sorted(after.short),
                "unmeasured": True}

    moved = {}
    for name in sorted(set(before.scores) | set(after.scores)):
        delta = after.scores.get(name, 0.0) - before.scores.get(name, 0.0)
        if abs(delta) >= targets.NOISE_FLOOR:
            moved[name] = round(delta, 4)

    return {
        "improved": {n: d for n, d in moved.items() if d > 0},
        "regressed": {n: d for n, d in moved.items() if d < 0},
        "still_short": sorted(after.short),
    }


def report(iteration: int, run: Run, before: Gate, after: Gate) -> None:
    """One round, on screen: the tally, then the named scores that moved."""

    note = "budget exhausted" if run.hit_budget else "completed"
    cost = f" ${run.cost_usd:.2f}" if run.cost_usd else ""
    denied = f" {run.denials} denied" if run.denials else ""
    moved = findings(before, after)

    if moved.get("unmeasured"):
        print(f"[round {iteration}] agent {note} ({run.turns} turns{cost}{denied}) — "
              f"NOT MEASURED: the evidence never finished arriving. Not worse — unknown.")
        return

    print(f"[round {iteration}] agent {note} ({run.turns} turns{cost}{denied}) — "
          f"distance {before.distance} -> {after.distance} "
          f"(quality {before.quality:.4f} -> {after.quality:.4f})")
    for name, delta in moved["improved"].items():
        print(f"    up    {delta:+.4f}  {name}")
    for name, delta in moved["regressed"].items():
        print(f"    DOWN  {delta:+.4f}  {name}")
    # Reported every round, never enforced: `PRIORITY` puts quality first, so a change
    # that scores better and costs more is a change we said we wanted. Printing it anyway
    # is what lets you stop for a reason of your own after any round.
    print(f"    cost  evals ${after.cost_usd:.4f} · tokens {targets.growth(after.tokens, before.tokens):+.1%}"
          f" · p95 {targets.growth(after.p95_ms, before.p95_ms):+.1%}")
    for entry in after.floor_broken:
        print(f"    FLOOR {entry} — first item next round")


def stop_reason(gate: Gate, elapsed: float, max_seconds: int, last: Run | None, before: float) -> str | None:
    """The entire stopping policy, in one place. None means keep going.

    Scattering these checks through the loop body is how a harness ends up with a
    termination condition nobody can state out loud.

    Note what is NOT here: falling short of a target. Missing a target is a result, and a
    round that closes half the gap is a good round. The only things that stop this loop
    early are evidence that never arrived, a budget, and a stall.
    """

    if gate.state == "INVALID":
        return "the evidence is incomplete — fix the measurement before spending another round"
    if not gate.short:
        return "every declared target met"
    if elapsed > max_seconds:
        return f"wall-clock budget exhausted after {elapsed:.0f}s"
    if last is not None and last.hit_budget and gate.distance >= before:
        return "no progress and the agent ran out of turns"
    return None


def pick_baseline(history: list[tuple[str, Gate, bool]], mode: str) -> tuple[str, Gate]:
    """Which build the next round starts from.

    Two filters, in this order, and only the first is mechanical. A broken floor or
    INVALID evidence disqualifies a build outright — those are refusals, not judgements.
    Among what survives, the KEEP decision from `review` is what counts: a round the model
    could not justify keeping is branched away from rather than built on.

    Ranking by `distance` was the earlier rule and it was wrong. It discarded a build that
    had moved the ship metric closer to target because one conditional check had dipped
    below its own threshold, which a sum cannot tell apart from a real regression.
    """

    eligible = [(label, gate) for label, gate, keep in history
                if gate.state == "READY" and not gate.floor_broken and keep]
    if not eligible:
        return history[-1][0], history[-1][1]
    if mode != "best":
        return next(((label, gate) for label, gate in eligible if label == mode), eligible[-1])
    # The most recent build the review kept — the chain, minus the rounds it branched off.
    return eligible[-1]


def write_journal(path: Path, args: argparse.Namespace, gate: Gate, entries: list[dict]) -> None:
    journal.write(path, {
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "budgets": {
            "max_iterations": args.max_iterations,
            "max_turns": args.max_turns,
            "max_seconds": args.max_seconds,
        },
        "targets": {
            "universal_mean": targets.TARGET_UNIVERSAL_MEAN,
            "conditional_each": targets.TARGET_CONDITIONAL_EACH,
            "floors": targets.FLOORS,
        },
        "final_quality": round(gate.quality, 4),
        "final_distance": gate.distance,
        "final_short": gate.short,
        # What the whole loop cost, on both sides of the bill: the coding agent that made
        # the changes, and the eval runs that measured them. A lesson about budgets that
        # cannot report this is asking you to take budgets on faith.
        "total_agent_cost_usd": round(sum(e.get("agent_cost_usd", 0) for e in entries), 4),
        "total_review_cost_usd": round(sum(e.get("review_cost_usd", 0) for e in entries), 4),
        "total_eval_cost_usd": round(sum(e.get("eval_cost_usd", 0) for e in entries), 4),
        "total_agent_turns": sum(e.get("agent_turns", 0) for e in entries),
        "rounds": entries,
    })


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=LAB_DIR / "loop-prompt/loop-config.yaml")
    parser.add_argument("--manifest", type=Path, default=LAB_DIR / "manifest.example.json")
    parser.add_argument("--max-iterations", type=int, default=3)
    # A round here reads trace evidence, compares outputs across six conversations and
    # applies two to five changes across several files — lab 2's round fixes one named
    # failing test in 12. The wall clock and the per-round cost readout are the real
    # backstop; the turn cap only has to stop a confused agent from running all night.
    parser.add_argument("--max-turns", type=int, default=40, help="per agent run")
    parser.add_argument("--max-seconds", type=int, default=10800, help="whole loop")
    parser.add_argument("--plan", type=Path, default=LAB_DIR / "loop-prompt/plan.md")
    parser.add_argument("--journal", type=Path, default=LAB_DIR / "improvement-journal.json")
    parser.add_argument("--agent-cmd", default="claude",
                        help="the coding-agent CLI. Swap it for a stub to test the harness itself.")
    parser.add_argument("--session-id", default="",
                        help="reuse a specific agent session (default: a fresh uuid per round)")
    # The same flag lab 2 carries, with the opposite default. See `call_agent`.
    parser.add_argument("--session", choices=["fresh", "resume"], default="fresh",
                        help="one session across rounds, or a new one each round")
    parser.add_argument("--baseline", default="best",
                        help="which build a round starts from: 'best', or a build label")
    parser.add_argument("--run-tag", default="",
                        help="stamped into every Langfuse run id (default: a fresh one)")
    parser.add_argument("--baseline-label", default="v0-baseline",
                        help="what to call the build that is on disk right now")
    # The turn cap does not bound a subagent — delegating costs the parent one turn
    # however much work happens inside it — so this stage needs a clock of its own.
    parser.add_argument("--review-seconds", type=float, default=600,
                        help="ceiling on one review call")
    parser.add_argument("--diagnose-seconds", type=float, default=900,
                        help="ceiling on one diagnose call (the turn cap does not bound a subagent)")
    parser.add_argument("--no-diagnose", action="store_true",
                        help="skip the subagent and apply the plan directly")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config) if args.config.exists() else {}
    targets.apply_config(config.get("targets") or {}, config.get("invariants"))
    print(f"[targets] universal mean {targets.TARGET_UNIVERSAL_MEAN} · "
          f"each conditional {targets.TARGET_CONDITIONAL_EACH} · floors {targets.FLOORS}")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    plan = args.plan.read_text(encoding="utf-8")
    agent_cmd = args.agent_cmd.split()
    started = time.monotonic()
    entries: list[dict] = []

    # One tag for this execution of the loop, stamped into every Langfuse run id it
    # creates. Two runs of the same build must not land in the same pile of traces.
    tag = args.run_tag or uuid.uuid4().hex[:6]
    print(f"[run tag] {tag}")

    # The baseline is measured, not assumed: on a first run there are no traces to read,
    # so it is generated and scored like any other build.
    gate = run_gate(manifest, config, args.baseline_label, args, tag=tag)
    print(f"[baseline] {render_gap(gate)}")

    # One session id per round by default, so a branched round never argues from a build
    # that is no longer on disk. `--session resume` keeps one id for the whole loop.
    session = args.session_id or str(uuid.uuid4())
    print(f"[session] {session}" if args.session == "resume"
          else "[session] a new one each round (--session fresh)")
    builds.capture(BUILDS_DIR, AGENT_DIR, args.baseline_label)
    # (label, gate, keep). The baseline is kept by definition — it is what shipped.
    history: list[tuple[str, Gate, bool]] = [(args.baseline_label, gate, True)]

    last: Run | None = None
    before = gate.distance
    for iteration in range(1, args.max_iterations + 1):
        if reason := stop_reason(gate, time.monotonic() - started, args.max_seconds, last, before):
            print(f"[stop] {reason}")
            break

        # v0 is the baseline that shipped; round N produces vN. The old scheme started at
        # v2 because there used to be a hardening build in between — there is not any more.
        label = f"v{iteration}-round{iteration}"
        print(f"[round {iteration}] distance {gate.distance} — diagnosing")
        proposal = diagnose(gate, args, agent_cmd)

        before_gate, before = gate, gate.distance
        if args.session == "fresh":
            session = args.session_id or str(uuid.uuid4())
        prompt = build_prompt(plan, gate, iteration, proposal, args.session == "resume")
        # Whatever is left of the wall clock is the agent's ceiling for this round, so
        # `--max-seconds` bounds the whole run rather than only the gaps between rounds.
        left = args.max_seconds - (time.monotonic() - started)
        last = call_agent(prompt, args.max_turns, agent_cmd, session,
                          first=args.session == "fresh" or iteration == 1, timeout=left)
        builds.capture(BUILDS_DIR, AGENT_DIR, label)
        gate = run_gate(manifest, config, label, args, tag=tag)

        report(iteration, last, before_gate, gate)

        # The model decides whether this build is worth building on, and has to say which
        # of its own changes it can and cannot attribute. Floors and INVALID are not its
        # call — `pick_baseline` refuses those whatever the review says.
        verdict = review(builds.diff(BUILDS_DIR, AGENT_DIR, before_gate.run_id),
                         before_gate, gate, last.transcript, args, agent_cmd)
        history.append((label, gate, verdict["keep"]))
        entries.append({
            "round": iteration,
            "build": label,
            "baseline_build": before_gate.run_id,
            "agent_exit_code": last.exit_code,
            "hit_turn_budget": last.hit_budget,
            "agent_turns": last.turns,
            "agent_cost_usd": round(last.cost_usd, 4),
            "agent_stop_reason": last.stop_reason,
            "agent_subtype": last.subtype,
            "permission_denials": last.denials,
            "eval_cost_usd": round(gate.cost_usd, 6),
            "review_cost_usd": round(verdict.get("cost_usd", 0.0), 4),
            "kept": verdict["keep"],
            # What the model could and could not attribute. The only place a later round
            # can learn that a lever was already tried and told us nothing.
            "attribution": verdict.get("reasoning", ""),
            "distance_before": before,
            "distance_after": gate.distance,
            "elapsed_seconds": round(time.monotonic() - started, 1),
            **compare(before_gate.raw, gate.raw),
            **findings(before_gate, gate),
            # Truncated to "Reached max turns" whenever the budget was hit — read
            # `improved`/`regressed` above for what actually happened.
            "transcript_tail": last.transcript,
        })
        journal.append(args.journal, entries[-1])

        # Branch, rather than build on a round that went backwards.
        next_label, next_gate = pick_baseline(history, args.baseline)
        if next_label != label:
            builds.restore(BUILDS_DIR, AGENT_DIR, next_label)
            print(f"[branch] next round starts from {next_label}")
            gate = next_gate
    else:
        print("[stop] round budget exhausted")

    write_journal(args.journal, args, gate, entries)
    print(f"[done] {render_gap(gate)}\n[journal] {args.journal.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
