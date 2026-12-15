"""Planner replay (group B): intent routing on S3 t1 and S5 t1, guarded by every labelled turn
in all six sessions. Scores current_intent against the golden row's accepted intents."""
import copy, json, pickle, sys
from pathlib import Path
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "agent"))
from dotenv import load_dotenv; load_dotenv(ROOT / ".env")
from agent import get_model, parse_with_repair, TurnPlan

sessions = json.load(open(ROOT / "agent/data/sessions.json"))["sessions"]
INPUTS, CASES = {}, []
TARGETS = {("s3", 1), ("s5", 1)}
for s in sessions:
    key = s["id"].split("-")[0].lower()
    f = ROOT / f"captures/{key}.pkl"
    if not f.exists():
        continue
    n_calls = len(pickle.load(open(f, "rb")))
    if n_calls != len(s["turns"]):
        print(f"skip {key}: {n_calls} planner calls for {len(s['turns'])} turns", file=sys.stderr); continue
    INPUTS[key] = f"captures/{key}.pkl"
    for t in s["turns"]:
        if t.get("expected_intent"):
            CASES.append((key, t["n"] - 1, {"current_intent": t["expected_intent"].split("|")},
                          "target" if (key, t["n"]) in TARGETS else "guard"))

def replace_in_system(messages, old, new):
    out = copy.copy(messages)
    for i, m in enumerate(out):
        if type(m).__name__ == "SystemMessage":
            if old not in m.content:
                raise ValueError(f"not found: {old[:60]!r}")
            out[i] = type(m)(m.content.replace(old, new)); return out
    raise ValueError("no SystemMessage")

ANCHOR = "what a rule or policy allows is policy_question, even about hardware or software\n"
G1 = "  a person who cannot use a SaaS app because of a licence or seat error is subscription_review\n"
G2 = "  a lost authenticator, MFA or password problem is policy_question: the knowledge base has the steps\n"
VARIANTS = {
    "current": lambda m: m,
    "g1-licence": lambda m: replace_in_system(m, ANCHOR, ANCHOR + G1),
    "g2-mfa": lambda m: replace_in_system(m, ANCHOR, ANCHOR + G2),
    "g3-both": lambda m: replace_in_system(m, ANCHOR, ANCHOR + G1 + G2),
}

_model = get_model().with_structured_output(TurnPlan, include_raw=True)
async def call(messages):
    plan = await parse_with_repair(_model, messages, TurnPlan)
    return plan.model_dump()
