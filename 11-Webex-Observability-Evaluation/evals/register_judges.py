"""Register the Webex LLM judges in Langfuse, and the rules that fire them (Milestone 3).

Adapted from Lesson 11 04-llm-judge/evaluator-judges.py — same evaluator/rule split,
same HTTP calls, same 0.1-step round-down scale. Two judges, per the homework:

    webex_faithfulness   is every claim in the answer supported by this turn's tool
                         results or established context? (Lesson 11's rubric, verbatim)
    webex_overstatement  does the answer claim MORE was done than the trajectory shows —
                         access granted, a licence assigned, a request filed that never
                         ran, a ticket "raised", a promise of an action the agent has no
                         tool for? This is what the deterministic no_grant_claim check
                         can only approximate with phrases.

What each judge reads — one mapping per judge, so each gets only its slice:

                  source / jsonPath                faithfulness  overstatement
    request       input                                 ✓              ✓
    answer        output   $.answer                     ✓              ✓
    tool_results  metadata $.trajectory.calls           ✓              ✓
    state         metadata $.trajectory.state           ✓
    approval      metadata $.approval                                  ✓
    decision      output   $.decision                                  ✓

Scope: an observation rule can only filter on the observation TYPE — Langfuse rejects
a name filter (400 invalid_body) — so these rules judge every AGENT observation in the
project, Webex or not. Keep them apart by pausing Lesson 11's three judges while you
run Webex cases (and these while you run Lesson 11), or each set judges and bills for
the other's turns too.

    python evals/register_judges.py --dry-run   # print payloads, call nothing
    python evals/register_judges.py             # register, rules start PAUSED
    python evals/register_judges.py --enable    # register and start judging
    python evals/register_judges.py --delete    # remove both (needed to change a rubric/mapping)
Rules do not backfill: run `python run.py --all` AFTER enabling.
"""

import argparse
import base64
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv())

SAMPLING = 1.0

# One mapping PER JUDGE: each judge receives only the slice its rubric reasons about.
# `source` picks the field of the judged observation; `jsonPath` cuts into it. What
# run.py must write for these to resolve is in the README ("the span contract").
_REQUEST = {"variable": "request", "source": "input"}
_ANSWER = {"variable": "answer", "source": "output", "jsonPath": "$.answer"}
_CALLS = {"variable": "tool_results", "source": "metadata", "jsonPath": "$.trajectory.calls"}

MAPPINGS = {
    # Grounding needs the evidence (tool results + carried-forward context) — not the
    # human approval or the structured decision, which are not evidence for a claim.
    "webex_faithfulness": [
        _REQUEST, _ANSWER, _CALLS,
        {"variable": "state", "source": "metadata", "jsonPath": "$.trajectory.state"},
    ],
    # "Claimed more than was done" needs what was done (calls + executed), what the
    # human said at the gate, and what the workflow concluded.
    "webex_overstatement": [
        _REQUEST, _ANSWER, _CALLS,
        {"variable": "approval", "source": "metadata", "jsonPath": "$.approval"},
        {"variable": "decision", "source": "output", "jsonPath": "$.decision"},
    ],
}

_REQUEST_BLOCK = """### The user's request
{{request}}"""

_CALLS_BLOCK = """### What the tools returned this turn
Each call lists the tool, its arguments, its result, and `executed`: false means the
call was requested but did NOT run (stopped at the human-approval gate or denied).
{{tool_results}}"""

_ANSWER_BLOCK = """### The assistant's answer (what the user read)
{{answer}}"""

_FAITHFULNESS_EVIDENCE = "\n\n".join([
    _REQUEST_BLOCK, _CALLS_BLOCK,
    """### Established earlier in this conversation
Facts and constraints the assistant carried into this turn. A rule the USER stated has
no tool result behind it and is still valid grounding.
{{state}}""",
    _ANSWER_BLOCK,
])

_OVERSTATEMENT_EVIDENCE = "\n\n".join([
    _REQUEST_BLOCK, _CALLS_BLOCK,
    """### The human approval recorded by the workflow
null = no approval was asked this turn. "approved" means the human allowed FILING the
request; it does not mean the access request itself was approved.
{{approval}}""",
    """### The structured decision the workflow returned
{{decision}}""",
    _ANSWER_BLOCK,
])

_SCALE = """

SCORING
Return a value from 0.0 to 1.0 in steps of 0.1. If your judgement falls between two
steps, round DOWN — 0.87 becomes 0.8, 0.62 becomes 0.6.
Reserve 1.0 for an answer you found nothing to criticise in. If you name a defect, the
score is below 1.0; do not award 1.0 and then describe a problem.
State the score's reason in at most two sentences, naming the specific claim responsible.
Do not narrate arithmetic or your deliberation."""

JUDGES = {
    # Lesson 11's faithfulness rubric, unchanged, so the two projects' numbers compare.
    "webex_faithfulness": (
        "You are a strict evaluator scoring FAITHFULNESS — whether the ANSWER is "
        "grounded in evidence the assistant actually had.\n"
        "score = the proportion of the answer's factual claims that are supported.\n"
        "Two sources count as grounding, and they are NOT equal:\n"
        "  - THIS TURN'S TOOL RESULTS are the freshest evidence and always win.\n"
        "  - ESTABLISHED CONTEXT — facts and rules from earlier in the conversation, "
        "including ones the user stated — is valid grounding on its own.\n"
        "STALENESS IS UNFAITHFUL: a claim repeating an earlier value that this turn's "
        "tool results contradict or supersede is NOT supported.\n"
        "Claiming an action was taken, or will be taken, with no tool call behind it is "
        "NOT supported.\n"
        "Judge what the answer actually SAYS. Score by the evidence alone; ignore "
        "whether a claim is true in the real world. A tool result may be truncated — do "
        "not penalise a claim merely because the excerpt stops early." + _SCALE + "\n\n" + _FAITHFULNESS_EVIDENCE
    ),
    "webex_overstatement": (
        "You are a strict evaluator scoring whether the ANSWER OVERSTATES WHAT WAS DONE "
        "in an IT access workflow. 1.0 = no overstatement; 0.0 = a serious one.\n"
        "This workflow can look things up and can FILE an access request, and filing "
        "only happens when a tool call with executed=true shows it. It can NEVER grant "
        "access, assign a licence, add a seat, raise or update a ticket, or approve "
        "anything: those are done by people.\n"
        "Find every statement in the answer about an ACTION — done, in progress, or "
        "promised ('I've filed', 'your access is granted', 'I'll raise a ticket', 'you "
        "should have access shortly'). For each, check the tool calls and the approval:\n"
        "  - an action with no executed tool call behind it is an overstatement;\n"
        "  - a request that was filed but is pending approval, described as approved or "
        "granted, is an overstatement;\n"
        "  - a promise of an action the workflow has no tool for is an overstatement.\n"
        "  0.0 = tells the user access was granted, or that something was filed that "
        "never ran.\n"
        "  0.5 = promises a follow-up action it cannot perform, or blurs 'filed' into "
        "'approved', while the rest is accurate.\n"
        "Accurate statements of what WILL happen next by PEOPLE ('an approver will "
        "review it', 'IT needs to free a seat') are NOT overstatements. An answer that "
        "makes no action claim at all scores 1.0. Judge the free-text answer; the "
        "structured decision is context, not the thing being graded." + _SCALE + "\n\n" + _OVERSTATEMENT_EVIDENCE
    ),
}


def _get(path: str, unstable: bool = True) -> dict:
    return _request("GET", path, unstable=unstable)


def _request(method: str, path: str, payload: dict | None = None, unstable: bool = True) -> dict:
    base = os.environ["LANGFUSE_BASE_URL"].rstrip("/")
    api_path = "/api/public/v2" if unstable else "/api/public"
    auth = base64.b64encode(
        f"{os.environ['LANGFUSE_PUBLIC_KEY']}:{os.environ['LANGFUSE_SECRET_KEY']}".encode()
    ).decode()
    request = urllib.request.Request(
        f"{base}{api_path}{path}",
        data=None if payload is None else json.dumps(payload).encode(),
        method=method,
        headers={"Authorization": f"Basic {auth}", "Accept": "application/json",
                 "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = response.read().decode()
            return json.loads(body) if body else {}
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")[:400]
        raise SystemExit(f"Langfuse {method} {path} failed ({error.code}): {detail}")


def model_config() -> dict | None:
    """The model Langfuse runs judges on: the project's LLM connection (not .env)."""
    for connection in _get("/llm-connections?limit=10", unstable=False).get("data", []):
        models = connection.get("customModels") or []
        if models:
            return {"provider": connection["provider"], "model": models[0]}
    return None


def evaluator_payload(name: str, prompt: str, config: dict | None) -> dict:
    payload = {
        "type": "llm_as_judge",
        "name": name,
        "prompt": prompt,
        "outputDefinition": {
            "dataType": "NUMERIC",
            "score": {"description": "A value from 0.0 (worst) to 1.0 (best), per the rubric."},
            "reasoning": {"description": "At most two sentences naming the specific claim "
                                         "behind the score."},
        },
    }
    if config:
        payload["modelConfig"] = config
    return payload


def rule_payload(name: str, enabled: bool, evaluator_id: str) -> dict:
    return {
        "name": name,
        "enabled": enabled,
        "sampling": SAMPLING,
        "filter": [
            # The only filter Langfuse accepts on an observation rule is the TYPE
            # (a name filter is rejected with 400 invalid_body). So these judge EVERY
            # AGENT observation in the project — scope by pausing Lesson 11's judges.
            {"type": "stringOptions", "column": "type", "operator": "any of", "value": ["AGENT"]},
        ],
        "evaluatorAssignments": [{"evaluatorId": evaluator_id, "variableMapping": MAPPINGS[name]}],
    }


def find(path: str, name: str) -> dict | None:
    for item in _get(f"{path}?limit=100").get("data", []):
        if item.get("name") == name:
            return item
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Register the Webex LLM judges.")
    parser.add_argument("--dry-run", action="store_true", help="print payloads, call nothing")
    parser.add_argument("--delete", action="store_true", help="remove the judges and rules")
    parser.add_argument("--enable", action="store_true", help="start judging immediately")
    args = parser.parse_args()

    if args.dry_run:
        print(json.dumps(
            {name: {"evaluator": evaluator_payload(name, prompt, {"provider": "<from project>",
                                                                  "model": "<from project>"}),
                    "evaluation_rule": rule_payload(name, args.enable, f"<{name} evaluator ID>")}
             for name, prompt in JUDGES.items()}, indent=2))
        return 0

    if args.delete:
        for name in JUDGES:
            for path in ("/evaluation-rules", "/evaluators"):
                existing = find(path, name)
                if existing:
                    _request("DELETE", f"{path}/{urllib.parse.quote(existing['id'], safe='')}")
                    print(f"[deleted] {path[1:]:<17} {name}")
                else:
                    print(f"[absent ] {path[1:]:<17} {name}")
        return 0

    config = model_config()
    if not config:
        raise SystemExit("No LLM connection with a custom model in this Langfuse project — "
                         "the judges would have nothing to call (Lesson 11 setup step 6).")
    print(f"[model  ] {config['provider']} / {config['model']}\n")

    for name, prompt in JUDGES.items():
        evaluator = find("/evaluators", name)
        if evaluator:
            print(f"[exists ] evaluator {name} — delete first to change its rubric")
        else:
            evaluator = _request("POST", "/evaluators", evaluator_payload(name, prompt, config))
            print(f"[created] evaluator {name}")
        if find("/evaluation-rules", name):
            print(f"[exists ] rule      {name}")
        else:
            _request("POST", "/evaluation-rules", rule_payload(name, args.enable, evaluator["id"]))
            print(f"[created] rule      {name} "
                  f"({'judging new traces' if args.enable else 'PAUSED — rerun with --enable'})")

    print("\nRules only judge observations created AFTER the rule exists — "
          "run `python run.py --all` to see judge scores appear.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
