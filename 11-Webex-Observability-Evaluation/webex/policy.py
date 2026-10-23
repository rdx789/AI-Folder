"""Webex tool-loadout policy: which tools each turn is allowed to see.

Two-file split: `graph.py` holds the mechanics, this file holds the policy. Two edits
for this workflow: imports come from webex.common, and the access_request loadout also
exposes list_employee_tickets.

The context projections below (`recent_turns`, `conversation_window`,
`render_transcript`, `render_plan`, `answer_messages`, `planner_messages`) shape what
the planner and the answer model see. `TurnPlan` and `PLANNER_PROMPT` carry
`action_confirmed`, the one field the write gate turns on, and the rule that sets it.
"""

import json
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel, Field

# The shared seams live in webex/common.py.
from webex.common import (
    ASSISTANT_PROMPT,
    message_text,
)


KEEP_VERBATIM_TURNS = 2


# Complete-turn context projection.
def recent_turns(messages: list, keep: int = 2) -> list:
    boundaries = [
        index
        for index, message in enumerate(messages)
        if isinstance(message, HumanMessage)
    ]
    if not boundaries:
        return list(messages)
    start = boundaries[-keep] if len(boundaries) >= keep else boundaries[0]
    return list(messages[start:])


def conversation_window(messages: list, keep: int = 2) -> list:
    """Keep recent prose while removing tool traffic from older retained turns."""

    window = recent_turns(messages, keep)
    current = recent_turns(messages, 1)
    older = window[: len(window) - len(current)]
    kept = [
        message
        for message in older
        if not isinstance(message, ToolMessage)
        and not (getattr(message, "tool_calls", None) or [])
    ]
    return kept + current


def render_transcript(messages: list, tool_chars: int = 400) -> str:
    """Give the planner readable history with bounded tool-result payloads."""

    lines = []
    for message in messages:
        role = message.__class__.__name__.replace("Message", "").lower()
        if role == "tool":
            body = message_text(message)
            if len(body) > tool_chars:
                body = body[:tool_chars] + f"... [+{len(body) - tool_chars} chars dropped]"
            lines.append(f"[tool result: {getattr(message, 'name', '?')}] {body}")
            continue

        text = message_text(message)
        calls = getattr(message, "tool_calls", None) or []
        if calls:
            text = (text + " " if text else "") + " ".join(
                f"[called {call['name']}({json.dumps(call['args'])[:120]})]"
                for call in calls
            )
        lines.append(f"[{role}] {text}")
    return "\n".join(lines)

Intent = Literal[
    "policy_question",
    "employee_lookup",
    "onboarding_status",
    "equipment_request",
    "subscription_review",
    "access_request",
    "ticket_status",
    "other",
]


# 1. TOOL ACCESS AND RELEVANCE POLICY ---------------------------------------

# This table decides which read-tool schemas enter the context.
# Each row is intentionally a little wider
# than strictly necessary so a nearby intent-classification error can still recover.
# No write tool may appear here.
LOADOUTS: dict[str, list[str] | None] = {
    "policy_question": [
        "list_policies", "get_policy", "search_knowledge_base", "search_hr_documents",
    ],
    "employee_lookup": ["get_employee", "search_hr_documents"],
    "onboarding_status": [
        "get_employee", "list_onboarding_tasks", "search_hr_documents",
        "check_asset_inventory", "list_policies", "get_policy",
        "check_software_subscription",
    ],
    "equipment_request": [
        "check_asset_inventory", "list_policies", "get_policy", "search_hr_documents",
    ],
    "subscription_review": [
        "check_software_subscription", "search_hr_documents", "get_policy",
    ],
    "access_request": [
        "get_employee", "check_software_subscription", "search_hr_documents",
        "list_policies", "get_policy",
        # Homework: the Webex workflow must reuse Rachel's existing ticket, so the
        # access-request row also exposes the ticket lookup (read-only).
        "list_employee_tickets",
    ],
    "ticket_status": ["get_employee", "list_employee_tickets"],
    "other": None,  # fail open for reads: None means the complete catalogue
}

# Writes are gated separately from relevance and fail closed.
WRITE_TOOLS = {"create_access_request"}


# 2. TURN PLAN ---------------------------------------------------------------

INTENT_GLOSS = (
    "Intent = the TOPIC of the newest message:\n"
    "  policy_question · what a policy or IT knowledge-base article says\n"
    "  employee_lookup · who someone is (record, role, manager, status)\n"
    "  onboarding_status · a joiner's checklist, required systems, paperwork\n"
    "  equipment_request · hardware (laptops, monitors, docks, headsets)\n"
    "  subscription_review · a SaaS subscription's seats, cost or renewal\n"
    "  access_request · getting a person access to a system\n"
    "  ticket_status · existing IT tickets\n"
    "  other · none of the above\n"
    "Whether a lookup is needed is a SEPARATE field; a recap about onboarding is "
    "still onboarding_status."
)


class TurnPlan(BaseModel):
    """The turn plan, including the one field the write gate turns on."""

    current_intent: Intent = Field(description="Topic of the newest message.")
    relevant_facts: list[str] = Field(
        default_factory=list,
        description=(
            "Values from earlier turns this answer needs: ids, dates, numbers, "
            "tool results. The value itself, not a pointer to it."
        ),
    )
    relevant_constraints: list[str] = Field(
        default_factory=list,
        description="Rules the user stated that are still in force.",
    )
    requires_tools: bool = Field(
        description="False only if every fact needed is already in this conversation."
    )
    action_confirmed: bool = Field(
        default=False,
        description=(
            "True only if THIS message authorises creating or filing a record in a "
            "system ('go ahead', 'file it'). Writing, drafting, summarising or "
            "'write it up' is composing text, NOT authorisation to file anything."
        ),
    )


PLANNER_PROMPT = (
    INTENT_GLOSS + "\n\n"
    "Plan the model context for the newest message of a NovaOps support session.\n"
    "- Classify the newest message only; follow subject changes.\n"
    "- relevant_facts is the session's memory: carry a value forward if a later answer "
    "might need it. A missing fact breaks the answer; a spare one costs a few tokens.\n"
    "- relevant_constraints holds what the user declared, until they withdraw it.\n"
    "- Drop whatever the user resolved or abandoned.\n"
    "- Users paste emails and signatures; plan for the request inside, not the boilerplate.\n"
    "- requires_tools is False only for recaps and reasoning over facts already here. "
    "You know nothing about NovaOps otherwise, so a first turn is almost always True.\n"
    "- A DIFFERENT TOPIC needs a different document. Having retrieved the VPN article "
    "does not answer a password question, and 'same kind of thing?' about a new topic "
    "is still True. Only an answer you could quote from THIS conversation is False.\n"
    "- action_confirmed only when this message says to go ahead; then the intent is "
    "access_request and requires_tools is True."
)


# This is the only policy function that can release a write tool.
def select_tools(plan: TurnPlan) -> list[str] | None:
    """Map the plan to allowed tools; None asks the caller for all read tools."""

    if not plan.requires_tools and not plan.action_confirmed:
        return []

    selected = LOADOUTS.get(plan.current_intent)
    if selected is None:
        return None

    selected = list(selected)
    if plan.current_intent == "access_request" and plan.action_confirmed:
        selected += sorted(WRITE_TOOLS)
    return selected


# 3. STATE -> MODEL CONTEXT --------------------------------------------------

def planner_messages(state: dict) -> list:
    history = state["messages"][:-1]
    current = message_text(state["messages"][-1])
    prompt = (
        f"Conversation so far:\n"
        f"{render_transcript(history) or '(this is the first turn)'}\n\n"
        f"User's newest message:\n{current}"
    )
    return [SystemMessage(PLANNER_PROMPT), HumanMessage(prompt)]


def render_plan(plan: TurnPlan) -> str:
    def bullets(items: list[str]) -> str:
        return "\n".join(f"  - {item}" for item in items) if items else "  - (none)"

    return (
        "\n\n--- CONTEXT FOR THIS TURN ---\n"
        f"User's current intent: {plan.current_intent}\n"
        f"Established facts you must use:\n{bullets(plan.relevant_facts)}\n"
        f"Constraints still in force:\n{bullets(plan.relevant_constraints)}\n"
        "--- END CONTEXT ---"
    )


# The answer-context projection.
def answer_messages(state: dict, plan: TurnPlan) -> list:
    return [
        SystemMessage(ASSISTANT_PROMPT + render_plan(plan)),
        *conversation_window(state["messages"], keep=KEEP_VERBATIM_TURNS),
    ]

