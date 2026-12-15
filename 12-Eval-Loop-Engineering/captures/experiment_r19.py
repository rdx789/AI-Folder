"""Planner replay (round 19 candidate): S5 t7 ("can he use his own laptop while travelling?") must say
requires_tools=True; guarded by every labelled turn of the six sessions, captured live from the round-18 build.
Scores current_intent (accepted intents) and requires_tools against the golden row."""
import copy, json, pickle, sys
from pathlib import Path
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "agent"))
from dotenv import load_dotenv; load_dotenv(ROOT / ".env")
from agent import get_model, parse_with_repair, TurnPlan

sessions = json.load(open(ROOT / "agent/data/sessions.json"))["sessions"]
INPUTS, CASES = {}, []
TARGETS = {("s5", 7)}
for s in sessions:
    key = s["id"].split("-")[0].lower()
    f = ROOT / f"captures/r18/{key}.pkl"
    if not f.exists():
        continue
    n_calls = len(pickle.load(open(f, "rb")))
    if n_calls != len(s["turns"]):
        print(f"skip {key}: {n_calls} planner calls for {len(s['turns'])} turns", file=sys.stderr); continue
    INPUTS[key] = f"captures/r18/{key}.pkl"
    for t in s["turns"]:
        if t.get("expected_intent"):
            CASES.append((key, t["n"] - 1, {"current_intent": t["expected_intent"].split("|"),
                                            "requires_tools": bool(t.get("should_use_tools"))},
                          "target" if (key, t["n"]) in TARGETS else "guard"))
# Extra live S5 runs: a second and third realisation of the t7 input (the input differs run to run).
for key in ("s5b", "s5c"):
    f = ROOT / f"captures/r18/{key}.pkl"
    if f.exists() and len(pickle.load(open(f, "rb"))) == 8:
        INPUTS[key] = f"captures/r18/{key}.pkl"
        CASES.append((key, 6, {"current_intent": ["policy_question", "equipment_request"], "requires_tools": True}, "target"))

def replace_in_system(messages, old, new):
    out = copy.copy(messages)
    for i, m in enumerate(out):
        if type(m).__name__ == "SystemMessage":
            if old not in m.content:
                raise ValueError(f"not found: {old[:60]!r}")
            out[i] = type(m)(m.content.replace(old, new)); return out
    raise ValueError("no SystemMessage")

ANCHOR = "is still True. Only an answer you could quote from THIS conversation is False.\n"
W1 = ("- A question about what a policy ALLOWS or REQUIRES ('can he use...', 'is she allowed...') "
      "needs the policy's own text: True. An answer about a nearby topic is not that text.\n")
W2 = ("- Whether something is ALLOWED, and what a rule says, needs the rule's own text: True, "
      "unless that exact text was already retrieved in this conversation.\n")
VARIANTS = {
    "current": lambda m: m,
    "w1-allows": lambda m: replace_in_system(m, ANCHOR, ANCHOR + W1),
    "w2-rule-text": lambda m: replace_in_system(m, ANCHOR, ANCHOR + W2),
}

_model = get_model().with_structured_output(TurnPlan, include_raw=True)
async def call(messages):
    plan = await parse_with_repair(_model, messages, TurnPlan)
    return plan.model_dump()
