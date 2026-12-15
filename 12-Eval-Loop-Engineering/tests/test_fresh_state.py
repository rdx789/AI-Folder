"""Round 13: a message that asks for the CURRENT state gets tools, whatever the planner says.

S2 t3 ("what's on her checklist right now?") and S2 t11 ("what's still open?") were
answered from a checklist already sitting in the conversation: the planner said
requires_tools=False in 3/3 runs, and no prompt wording moved it (replay, 0/36).
`asks_for_current_state` is plain code on the user's own words. These tests pin both
directions: it must catch the freshness phrasings, and it must never fire on a turn the
golden set says needs no tool (recaps, drafts, reminders).
"""

import json
from pathlib import Path

import pytest

from agent import TurnPlan, WRITE_TOOLS, asks_for_current_state, select_tools

SESSIONS = next(p for p in Path(__file__).resolve().parents
                if (p / "agent" / "data" / "sessions.json").exists()) / "agent" / "data" / "sessions.json"


@pytest.mark.parametrize("message", [
    "And what's actually on her onboarding checklist right now?",
    "What's still open on her checklist after that?",
    "and someone else asked about resetting their password today, same kind of thing?",
    "Is the Webex seat currently available?",
    "what is left on the list at the moment",
    "WHAT'S STILL BLOCKED?",
    "Back to Maya: is there a laptop ready for her?",
    "Are there any monitors available?",
])
def test_freshness_phrasings_are_caught(message):
    assert asks_for_current_state(message)


@pytest.mark.parametrize("message", [
    "Write me the full status summary I can send to Yael",
    "Thanks, now give me the two rules in one line each.",
    "Remind me which location and start date I gave you.",
    "Draft one sentence explaining why she needs Webex.",
    "Hang on, who was the person in my very first question?",
    "",
])
def test_recaps_drafts_and_reminders_are_not(message):
    assert not asks_for_current_state(message)


def test_it_never_fires_on_a_turn_the_golden_set_says_needs_no_tool():
    for session in json.loads(SESSIONS.read_text())["sessions"]:
        for turn in session["turns"]:
            if not turn.get("expected_tools"):
                assert not asks_for_current_state(turn["user"]), (session["id"], turn["n"], turn["user"])


def test_it_fires_on_the_two_turns_the_planner_always_missed():
    wanted = {("S2-onboarding-maya", 3), ("S2-onboarding-maya", 11)}
    hit = {(s["id"], t["n"]) for s in json.loads(SESSIONS.read_text())["sessions"]
           for t in s["turns"] if asks_for_current_state(t["user"])}
    assert wanted <= hit


# The selector ---------------------------------------------------------------

def test_fresh_overrides_a_planner_that_says_no_tools_are_needed():
    plan = TurnPlan(current_intent="onboarding_status", requires_tools=False)
    assert select_tools(plan) == []
    loadout = select_tools(plan, fresh=True)
    assert "list_onboarding_tasks" in loadout


def test_fresh_never_releases_a_write():
    plan = TurnPlan(current_intent="access_request", requires_tools=False, action_confirmed=False)
    assert not set(select_tools(plan, fresh=True) or []) & WRITE_TOOLS

    plan = TurnPlan(current_intent="access_request", requires_tools=False, action_confirmed=True)
    assert not set(select_tools(plan, fresh=True, authorised=False) or []) & WRITE_TOOLS


def test_without_fresh_nothing_changes():
    plan = TurnPlan(current_intent="onboarding_status", requires_tools=False)
    assert select_tools(plan, fresh=False) == []
