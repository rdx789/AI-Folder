"""The gap-filler scores only what Langfuse's judges dropped, with their own prompt, and never invents a score."""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gate"))
from shared import judge_fill as jf  # noqa: E402
from shared import langfuse_reader as lr  # noqa: E402

PROMPT = [{"role": "user", "content": "Q: {{request}}\nTOOLS: {{tool_results}}\nSTATE: {{state}}\nA: {{answer}}"}]
ROOT = SimpleNamespace(
    id="obs1", input="is a seat free?", output="Yes, 3 seats.",
    metadata={"trajectory": {"calls": [{"tool": "check_software_subscription"}], "state": {"facts": ["x"]}}},
)


def test_variables_follow_the_evaluators_mapping():
    v = jf.variables_of(ROOT)
    assert v["request"] == "is a seat free?" and v["answer"] == "Yes, 3 seats."
    assert v["tool_results"] == [{"tool": "check_software_subscription"}]
    assert v["state"] == {"facts": ["x"]}


def test_a_trajectory_stored_as_a_json_string_is_read():
    root = SimpleNamespace(id="o", input="q", output="a", metadata={"trajectory": '{"calls": [1], "state": {}}'})
    assert jf.variables_of(root)["tool_results"] == [1]


def test_render_fills_every_placeholder_and_serialises_objects():
    (role, body), = jf.render(PROMPT, jf.variables_of(ROOT))
    assert role == "user" and "{{" not in body
    assert "check_software_subscription" in body and "is a seat free?" in body


def test_missing_trajectory_does_not_crash_the_render():
    (_, body), = jf.render(PROMPT, jf.variables_of(SimpleNamespace(id="o", input="q", output="a", metadata=None)))
    assert "{{" not in body


def test_clamp_keeps_scores_in_range_and_in_tenths():
    assert jf.clamp(1.2) == 1.0 and jf.clamp(-0.1) == 0.0 and jf.clamp(0.74) == 0.7


def test_only_the_missing_judges_are_scored_and_pushed_with_a_stable_id():
    pushed, asked = [], []

    def judge(messages):
        asked.append(messages)
        return jf.JudgeScore(score=0.8, reasoning="ok")

    result = jf.fill_trace("T1", ROOT, ["faithfulness", "turn_pass"], {"faithfulness": PROMPT, "correctness": PROMPT},
                           judge, lambda **kw: pushed.append(kw))
    assert result == {"faithfulness": "filled"}          # turn_pass is not a judge: left alone
    assert len(asked) == 1 and len(pushed) == 1
    p = pushed[0]
    assert (p["name"], p["value"], p["trace_id"], p["observation_id"]) == ("faithfulness", 0.8, "T1", "obs1")
    assert p["score_id"] == "gapfill-T1-faithfulness"
    assert p["metadata"]["source"] == "local-gap-fill"


def test_a_failed_judge_call_leaves_the_gap_and_does_not_stop_the_others():
    pushed = []

    def judge(messages):
        if "STATE" in messages[0][1] and not pushed:
            pushed.append("first-call-seen")
            raise RuntimeError("Too many requests")
        return jf.JudgeScore(score=1.0, reasoning="fine")

    pushes = []
    result = jf.fill_trace("T2", ROOT, ["completeness", "correctness"], {"completeness": PROMPT, "correctness": PROMPT},
                           judge, lambda **kw: pushes.append(kw))
    assert result["completeness"].startswith("failed: RuntimeError")
    assert result["correctness"] == "filled"
    assert [p["name"] for p in pushes] == ["correctness"]   # nothing was invented for the failure


def test_missing_per_trace_names_the_judges_a_trace_lacks():
    roots = [SimpleNamespace(trace_id="A"), SimpleNamespace(trace_id="B")]
    gaps = lr.missing_per_trace(roots, set(jf.JUDGES), {"A": set(jf.JUDGES), "B": {"completeness"}})
    assert gaps == {"B": ["correctness", "faithfulness"]}
