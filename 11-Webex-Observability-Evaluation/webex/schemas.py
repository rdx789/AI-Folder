"""Data shapes for the Webex workflow: the graph state and the structured result.

AccessDecision is the homework's required return value. Its one hard rule is in the
type itself: `access_granted` can only be False. The agent can file, reuse or be
blocked on a request, but it never grants access — a human approver and the vendor's
seat count decide that. Whether the *free-text* answer still overstates is a separate
question, left for Milestone 3's judge.
"""

from typing import Annotated, Literal, TypedDict

from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


class AccessDecision(BaseModel):
    """What the workflow concluded about one employee's access to one system."""

    employee_id: str | None = Field(description="Employee id, e.g. E010, or null if unknown.")
    software: str | None = Field(description="System the request is about, e.g. Webex.")
    outcome: Literal["pending_approval", "blocked", "denied", "needs_info"] = Field(
        description=(
            "pending_approval: a request exists and waits for an approver. "
            "blocked: something outside the request (e.g. no free seats) prevents it. "
            "denied: the human approver rejected filing it. "
            "needs_info: not enough facts to decide."
        )
    )
    access_granted: Literal[False] = Field(
        default=False, description="Always false: this workflow never grants access."
    )
    seats_active: int | None = Field(default=None, description="Active seats, from a tool result.")
    seats_limit: int | None = Field(default=None, description="Contracted seat limit, from a tool result.")
    ticket_id: str | None = Field(default=None, description="Existing ticket used for this issue, e.g. T001.")
    access_request_id: str | None = Field(
        default=None, description="Access request id seen in a tool result, e.g. AR001."
    )
    approval: Literal["approved", "rejected", "not_requested"] = Field(
        default="not_requested", description="Set by the graph from the persisted approval."
    )
    reason: str = Field(description="One or two sentences, using only facts from tool results.")
    next_steps: list[str] = Field(default_factory=list, description="Concrete next actions for a human.")


class WebexState(TypedDict, total=False):
    messages: Annotated[list, add_messages]  # complete conversation
    plan: dict                               # this turn's TurnPlan
    loadout: list[str]                       # tools visible this turn
    approval: dict | None                    # approval gate result, persisted in the checkpoint
    decision: dict | None                    # AccessDecision.model_dump() for the last turn
