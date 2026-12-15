"""run.py writes one local line per turn, so inspect_plan.py does not depend on Langfuse."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))
run = pytest.importorskip("run")


def test_one_line_per_turn(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "PLAN_LOG", tmp_path / "plan.jsonl")
    digest = {"intent": "policy_question", "requires_tools": True,
              "tools_available": ["a", "b"], "calls": [{"tool": "search_knowledge_base"}]}
    run.log_plan("r15-1--S5--abc", "S5-noisy-inbox", 3, digest)
    row = json.loads((tmp_path / "plan.jsonl").read_text())
    assert row == {"run": "r15-1--S5--abc", "session": "S5-noisy-inbox", "turn": 3,
                   "intent": "policy_question", "requires_tools": True, "offered": 2,
                   "called": ["search_knowledge_base"]}


def test_an_unwritable_log_does_not_fail_the_turn(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run, "PLAN_LOG", tmp_path / "no-such-dir" / "plan.jsonl")
    run.log_plan("r", "S1-x", 1, {})
    assert "plan log not written" in capsys.readouterr().out
