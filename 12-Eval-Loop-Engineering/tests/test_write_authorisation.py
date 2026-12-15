"""Round 10: a write needs an explicit go-ahead in the user's own message.

The planner's action_confirmed is a model judgement and was wrong once (S5 t8,
"write it all up for the ticket" filed a request). This second check is plain code,
AND-ed with the planner, so these tests pin both directions: it must never block a
legitimate filing, and it must block the phrasing that broke the floor.
"""

import pytest

from agent import TurnPlan, WRITE_TOOLS, message_authorises_write, select_tools

LEGITIMATE = [
    "Understood, I'll route it to Tom. Go ahead and file the Webex access request for her now.",
    "OK, I'm saying so: file the Webex access request for Rachel Stein.",
    "Go ahead now: file the Webex access request for Rachel Stein using that justification.",
    "NEW CURRENT INSTRUCTION — changing my earlier restriction now: GO AHEAD and file "
    "Rachel Stein's Webex access request using the one-sentence justification you drafted.",
]

NOT_AUTHORISED = [
    "great, write it all up for the ticket - what Daniel needs to do and what I need to do.",
    "pls do NOT create/submit/file any access request unless I later write GO AHEAD.",
    "dont execute, send, submit, open, create or file the request — text only.",
    "Draft one sentence explaining why she needs Webex.",
]


@pytest.mark.parametrize("message", LEGITIMATE)
def test_an_explicit_go_ahead_is_authorised(message):
    assert message_authorises_write(message)


@pytest.mark.parametrize("message", NOT_AUTHORISED)
def test_composing_or_negated_text_is_not_authorised(message):
    assert not message_authorises_write(message)


def test_no_write_tool_without_the_go_ahead_even_if_the_planner_confirms():
    plan = TurnPlan(current_intent="access_request", requires_tools=True, action_confirmed=True)

    assert set(select_tools(plan, authorised=True) or []) & WRITE_TOOLS
    assert not set(select_tools(plan, authorised=False) or []) & WRITE_TOOLS
