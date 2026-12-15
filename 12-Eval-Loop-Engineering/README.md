# Lesson 12 homework — eval-loop engineering, NovaOps (Path B, by hand)

Start with **[HOMEWORK.md](HOMEWORK.md)**: it is the journal. It has the baseline (measured before
any change), 19 rounds each with its prediction, measurement and verdict, what could not be
attributed, and the answer to Path A's question. `README_org.md` is the assignment text and
`PROMPT.md` the brief this folder was built from.

| Path | What it is |
|---|---|
| `agent/` | the hardened NovaOps agent, **round 18** (round 19 was tried and rejected) |
| `tests/`, `pytest.ini` | offline test gate, 121 tests |
| `gate/` | eval harness used for measuring only (`loop.py --max-iterations 0`, `evals/`, `manifest.json`) |
| `measure.sh`, `measure_one.sh`, `paired_run.sh` | three runs per build; paired old/new runs, each on a fresh MCP server |
| `per_turn.py`, `inspect_plan.py` | per-turn pass counts across runs; what the planner decided per turn |
| `measure.log`, `plan_log.jsonl` | raw numbers behind every table |
| `snapshots/` | the files each round changed, plus `unexplained/` |
| `captures/` | planner inputs and replay results for round 19 |
| `predictions_lever_A.md` | a prediction written before its change |

## Run
```
cp .env.example .env        # fill in AWS and Langfuse keys
python -m pytest -q         # 121 passed, offline
./measure.sh <label>        # needs AWS + Langfuse; about 20 min per run
python per_turn.py <label>
```
Same-build noise is about ±0.02, so compare per turn and in pairs, not by one mean.
Runs up to 9 Dec are in the Langfuse project `novaops`; 14 Dec and later in `novaops-12`.
The Langfuse project `novaops-12` is in the organisation `novaops-final-project`, where the instructor is a Member. Runs before 14 Dec are in `novaops`, in another organisation the instructor cannot see. Every number in `HOMEWORK.md` can also be re-derived from `measure.log` and `plan_log.jsonl` in this folder, without Langfuse access.
