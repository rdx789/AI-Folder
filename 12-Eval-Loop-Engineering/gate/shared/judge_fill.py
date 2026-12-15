"""Fill the judge scores Langfuse's own evaluators dropped, with the same prompt and model.

Why this exists: the three LLM-as-a-judge evaluators (completeness, correctness,
faithfulness) call Bedrock Nova 2 Lite on the same AWS account the agent uses. During a
sweep Bedrock answers some of those calls with "Too many requests" (HTTP 429), and
Langfuse does not retry them: about 10 of 46 turns per run end with no judge score, and
the gate marks the run INVALID. Measured on r14d-1: 36/36/35 of 46, unchanged 30 minutes
later.

This module finds the traces that are missing a judge score and scores just those, here,
with the evaluator's own prompt (read from Langfuse, not copied) and model, retrying
throttling with the AWS SDK's adaptive retry. The score is pushed to the same trace and
root observation, so it is in Langfuse like every other score. It is an API-source score,
not an EVAL-source one, and its metadata says so.

It never invents a score: if the local call also fails, the gap stays and the run stays
INVALID.

    python gate/shared/judge_fill.py --label r14d-1      # fill every session of that run
    python gate/shared/judge_fill.py --session r14d-1--S2--97744e
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, Field

JUDGES = ("completeness", "correctness", "faithfulness")
LOG = Path(__file__).resolve().parents[2] / "measure.log"


class JudgeScore(BaseModel):
    """What the evaluators return: a short reason, then the number.

    The ORDER matters: the model writes fields in order, so the reason must come first
    (as Langfuse's own output does: scoreExplanation, then score). With the score first
    the local judge committed to a number before reasoning and ran lenient (correctness
    0.90 against Langfuse's 0.73 on the same traces)."""

    reasoning: str = Field(description="At most two sentences.")
    score: float = Field(description="Value from 0.0 to 1.0.")


def render(prompt: list[dict], variables: dict[str, Any]) -> list[tuple[str, str]]:
    """Fill {{name}} placeholders; objects go in as JSON, like the evaluators map them."""

    def text(value: Any) -> str:
        return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"))  # compact, as Langfuse renders it

    out = []
    for message in prompt:
        body = message["content"]
        for name, value in variables.items():
            body = body.replace("{{" + name + "}}", text(value))
        out.append((message["role"], body))
    return out


def variables_of(root: Any) -> dict[str, Any]:
    """The evaluators' variable mapping: request=input, answer=output,
    tool_results=metadata.trajectory.calls, state=metadata.trajectory.state."""

    meta = root.metadata if isinstance(root.metadata, dict) else {}
    trajectory = meta.get("trajectory")
    if isinstance(trajectory, str):
        try:
            trajectory = json.loads(trajectory)
        except ValueError:
            trajectory = {}
    trajectory = trajectory or {}
    return {
        "request": root.input, "answer": root.output,
        "tool_results": trajectory.get("calls"), "state": trajectory.get("state"),
    }


def clamp(value: float) -> float:
    """Judge scores live in [0, 1] in steps of 0.1; a stray 1.2 or -0.1 is not a score."""

    return round(min(1.0, max(0.0, float(value))), 1)


def fill_trace(
    trace_id: str, root: Any, names: list[str], prompts: dict[str, list[dict]],
    judge: Callable[[list[tuple[str, str]]], JudgeScore], push: Callable[..., None],
) -> dict[str, str]:
    """Score one trace's missing judges. Returns name -> 'filled' or the failure."""

    result: dict[str, str] = {}
    variables = variables_of(root)
    for name in names:
        if name not in JUDGES or name not in prompts:
            continue
        try:
            verdict = judge(render(prompts[name], variables))
        except Exception as error:  # one failed call must not abort the other traces
            result[name] = f"failed: {type(error).__name__}: {str(error)[:120]}"
            continue
        push(
            name=name, value=clamp(verdict.score), trace_id=trace_id, observation_id=root.id,
            data_type="NUMERIC", comment=verdict.reasoning[:500],
            score_id=f"gapfill-{trace_id}-{name}",  # same id on a re-run: overwrites, never duplicates
            metadata={"source": "local-gap-fill", "reason": "langfuse judge call throttled (HTTP 429)"},
        )
        result[name] = "filled"
    return result


def make_judge(model_id: str) -> Callable[[list[tuple[str, str]]], JudgeScore]:
    """Bedrock call with the SDK's adaptive retry: it backs off on 429 and honours the
    service's signal. 10 attempts because a sweep's burst clears in seconds to a minute;
    the timeouts keep one stuck call from holding the gate past its readback deadline."""

    from botocore.config import Config
    from langchain_aws import ChatBedrockConverse

    model = ChatBedrockConverse(
        model=model_id, region_name=os.environ["AWS_REGION"], temperature=0,
        config=Config(retries={"max_attempts": 10, "mode": "adaptive"},
                      connect_timeout=10, read_timeout=60),
    ).with_structured_output(JudgeScore)
    return lambda messages: model.invoke(messages)


def fill_run(run_id: str, only_traces: set[str] | None = None) -> dict[str, dict[str, str]]:
    """Find this run's traces that miss a judge score and fill them."""

    from langfuse import get_client

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from shared import langfuse_reader as lr

    langfuse = get_client()
    api = langfuse.api
    evaluators = [e.dict() for e in api.evaluators.list().data]
    prompts = {e["name"]: e["prompt"] for e in evaluators if e["name"] in JUDGES}
    model_id = next((e["modelConfig"]["model"] for e in evaluators if e["name"] in JUDGES), None)
    if not prompts or not model_id:
        raise RuntimeError("no judge evaluators found in Langfuse; nothing to copy the prompts from")

    roots = [o for o in lr.fetch_observations(api, run_id) if getattr(o, "is_root_observation", False)]
    names_by_trace = lr.names_per_trace(lr.fetch_scores(api, [o.trace_id for o in roots]))
    gaps = lr.missing_per_trace(roots, set(JUDGES), names_by_trace)
    if only_traces is not None:
        gaps = {t: n for t, n in gaps.items() if t in only_traces}

    judge = make_judge(model_id)
    done: dict[str, dict[str, str]] = {}
    for trace_id, names in sorted(gaps.items()):
        page = api.observations.get_many(
            filter=json.dumps([{"type": "string", "column": "traceId", "operator": "=", "value": trace_id}]),
            fields="core,basic,io,metadata", expand_metadata="trajectory", limit=100)
        root = next((o for o in page.data if getattr(o, "is_root_observation", False)), None)
        if root is None:
            done[trace_id] = {n: "failed: root observation not readable" for n in names}
            continue
        done[trace_id] = fill_trace(trace_id, root, names, prompts, judge, langfuse.create_score)
    langfuse.flush()
    filled = sum(r == "filled" for d in done.values() for r in d.values())
    failed = sum(r != "filled" for d in done.values() for r in d.values())
    print(f"[fill] run={run_id} traces with gaps={len(gaps)} filled={filled} failed={failed}")
    return done


def main() -> int:
    from dotenv import find_dotenv, load_dotenv

    load_dotenv(find_dotenv(usecwd=True))
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--session", action="append", default=[], help="a full Langfuse session id")
    parser.add_argument("--label", help="a measure.log label such as r14d-1; fills all its sessions")
    args = parser.parse_args()
    sessions = list(args.session)
    if args.label:
        sessions += sorted(set(re.findall(rf"langfuse session: ({re.escape(args.label)}--S\d--\w+)", LOG.read_text())))
    if not sessions:
        sys.exit("no sessions: pass --session or a --label that appears in measure.log")
    for session in sessions:
        fill_run(session)
    return 0


if __name__ == "__main__":
    sys.exit(main())
