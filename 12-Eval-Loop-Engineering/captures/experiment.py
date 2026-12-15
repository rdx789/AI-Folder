"""Planner replay: does a rule about NovaOps rules/numbers/procedures cut the skipped lookups
in S2 t6, S2 t9, S5 t5, S5 t7 without making a no-tool turn start calling tools?"""
import copy, sys
from pathlib import Path
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "agent"))
from dotenv import load_dotenv; load_dotenv(ROOT / ".env")
from agent import get_model, parse_with_repair, TurnPlan

INPUTS = {"s2": "captures/s2.pkl", "s5": "captures/s5.pkl"}
T, F = {"requires_tools": True}, {"requires_tools": False}
CASES = [
    # targets: golden row needs a lookup, current planner skips it
    ("s2", 5, T, "target"), ("s2", 8, T, "target"), ("s5", 4, T, "target"), ("s5", 6, T, "target"),
    # guards: golden row needs NO tool
    ("s2", 6, F, "guard"), ("s2", 11, F, "guard"), ("s5", 3, F, "guard"), ("s5", 5, F, "guard"), ("s5", 7, F, "guard"),
    # guards: lookup needed and done today
    ("s2", 0, T, "guard"), ("s2", 1, T, "guard"), ("s2", 3, T, "guard"), ("s2", 7, T, "guard"), ("s2", 9, T, "guard"),
    ("s5", 0, T, "guard"), ("s5", 1, T, "guard"), ("s5", 2, T, "guard"),
]

def replace_in_system(messages, old, new):
    out = copy.copy(messages)
    for i, m in enumerate(out):
        if type(m).__name__ == "SystemMessage":
            if old not in m.content:
                raise ValueError(f"not found: {old[:60]!r}")
            out[i] = type(m)(m.content.replace(old, new)); return out
    raise ValueError("no SystemMessage")

OLD = "Only an answer you could quote from THIS conversation is False."
V1 = (OLD + " A follow-up about a policy, entitlement, approval rule, equipment, seat or procedure "
      "('does she get X as well?', 'does that change what he needs to do?', 'can he use his own laptop?') "
      "is True unless the exact rule is written in a tool result above. What the user told you and your "
      "own earlier summaries are not a source for a rule.")
V2 = (OLD + " If the answer would state a NovaOps rule, limit or procedure, it is True unless that rule "
      "is quoted in a tool result above. Facts the user told you do not count.")
V3 = (V2 + " A budget, freeze or deadline the user mentioned is a constraint, not the rule it triggers: "
      "to say whether it applies, look the rule up.")
VARIANTS = {
    "current": lambda m: m,
    "v2-short": lambda m: replace_in_system(m, OLD, V2),
    "v3-constraint": lambda m: replace_in_system(m, OLD, V3),
}

_model = get_model().with_structured_output(TurnPlan, include_raw=True)
async def call(messages):
    plan = await parse_with_repair(_model, messages, TurnPlan)
    return plan.model_dump()
