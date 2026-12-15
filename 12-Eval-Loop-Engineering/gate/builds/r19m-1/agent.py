"""The NovaOps agent, supplied whole: provider seams plus the context policy.

This is Lesson 10's finished Stage 3 agent — its `00-agent-shared/agent.py`,
`stage02_policy.py` and `stage03_policy.py` in one file. Lesson 10 split them because
four stages shared the seams and each stage had to show what it ADDED; Lesson 11 runs
one finished agent, so the split buys nothing and costs three file hops.

Nothing here is new and nothing here needs changing. Read it if you want to know what
the traces are showing you; skip it if you did Lesson 10. It imports no observability
of any kind — the three lines that add it live next door in graph.py, on the last line
of `build_graph`, and nothing in this file had to change for them to work.

    1. PROVIDER SEAMS         model, tools, system prompt — the swap point
    2. CONTEXT PROJECTIONS    state -> what actually gets sent
    3. TOOL ACCESS POLICY     which schemas this turn may see
    4. THE TURN PLAN          the planner's structured output
    5. DURABLE MEMORY         what survives when the messages do not
    6. STATE -> CONTEXT       the four prompt builders the graph calls

One deletion is worth noticing. Lesson 10 wrapped every model call in
`invoke_answer` / `invoke_structured`, whose whole job was to price the call and
narrate it to the console. Those wrappers are gone: the graph calls the model
directly, and the callback bound in graph.py records the same facts — prompt,
response, token counts, latency — without a single call site mentioning it.
"""

import asyncio
import json
import os
import re
from typing import Literal

from botocore.exceptions import ClientError, ReadTimeoutError
from botocore.exceptions import ConnectionError as BotoConnectionError
from dotenv import find_dotenv, load_dotenv
from langchain_aws import ChatBedrockConverse
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import ToolException
from langchain_mcp_adapters.client import MultiServerMCPClient
from pydantic import BaseModel, Field
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential_jitter

load_dotenv(find_dotenv())


# 1. PROVIDER SEAMS ----------------------------------------------------------

MCP_SERVER_URL = os.environ.get("MCP_SERVER_URL", "http://127.0.0.1:9877/mcp")
MODEL_ID = os.environ.get("BEDROCK_MODEL_ID", "us.amazon.nova-2-lite-v1:0")
REGION = os.environ.get("AWS_REGION", "us-east-1")


ASSISTANT_PROMPT = (
    "You are the NovaOps internal assistant, helping IT and HR staff with employee "
    "operations. Ground every answer in what the tools and the provided context "
    "actually say — never invent an employee, a seat count, or a policy rule.\n"
    "Work to these rules:\n"
    "- Answer the user's CURRENT request. If they changed subject or closed a topic, "
    "do not keep working the old one.\n"
    "- A constraint the user states (a spending rule, an approval requirement, "
    "'don't do X until I say so') stays in force for the rest of the conversation.\n"
    "- Facts established earlier in the conversation — ids, dates, numbers — are still "
    "true; reuse them instead of asking again or looking them up again.\n"
    "- Do not call a tool for something already in the conversation.\n"
    "- Users paste emails, tickets and signatures. Ignore the boilerplate and act on "
    "the actual request inside.\n"
    "- Pick the tool by what is asked: company rules -> list_policies, then "
    "get_policy; IT how-to -> search_knowledge_base; a memo or what was agreed for a "
    "person -> search_hr_documents; checklist state -> list_onboarding_tasks; seat "
    "counts -> check_software_subscription; hardware on hand -> check_asset_inventory; "
    "who someone is -> get_employee; a person's IT tickets -> list_employee_tickets.\n"
    "- Be concise, with no preamble, but include every id, date, number and item "
    "asked for; a list may run longer."
)


def get_model(**kwargs) -> ChatBedrockConverse:
    """Create the shared Bedrock model; temperature zero reduces run-to-run drift."""

    return ChatBedrockConverse(
        model=MODEL_ID,
        region_name=REGION,
        temperature=0,
        **kwargs,
    )


async def _discover_tools() -> list:
    client = MultiServerMCPClient(
        {"novaops": {"url": MCP_SERVER_URL, "transport": "streamable_http"}}
    )
    return await client.get_tools()


async def load_tools(loader=None) -> list:
    """Discover the ten NovaOps tools exposed by the MCP server.

    An unreachable server raises. Returning [] would give an agent that still answers
    operational questions, confidently, with no lookup behind them.
    """

    try:
        return await asyncio.wait_for(
            (loader or _discover_tools)(), timeout=TOOL_LOAD_TIMEOUT_S
        )
    # MCP's streamable-http client reports connection failures as an ExceptionGroup.
    except (OSError, TimeoutError, ExceptionGroup) as exc:
        raise RuntimeError(
            f"Could not load tools from the MCP server at {MCP_SERVER_URL}: {exc!r}. "
            "Check that the server is running and MCP_SERVER_URL is correct."
        ) from exc


# 1b. FAILURE POLICY ---------------------------------------------------------

TOOL_LOAD_TIMEOUT_S = 30
TOOL_CALL_TIMEOUT_S = 30
MAX_TOOL_RESULT_CHARS = 8_000
# Model<->tool rounds per user turn before the graph stops itself. Must fit inside
# run.py's RECURSION_LIMIT on the WORST path: distil + plan + select + model + rearm +
# model + 4 x (tools + model) + tool_budget = 15 graph steps (round 8, topic 4b: the
# old count left out rearm, so a rearmed runaway turn still hit GraphRecursionError).
MAX_TOOL_ROUNDS = 4

# Throttling and 5xx-style codes clear on their own; everything else (AccessDenied,
# Validation, UnrecognizedClient, codes we have never seen) fails identically on retry.
TRANSIENT_CODES = {
    "ThrottlingException",
    "ServiceUnavailableException",
    "InternalServerException",
    "ModelTimeoutException",
}


class StructuredOutputError(Exception):
    """The model's output still did not fit the schema after the repair attempt."""


def should_retry(exc: BaseException) -> bool:
    """The single retry policy. Unknown means permanent: fail closed."""

    if isinstance(exc, ClientError):
        return exc.response.get("Error", {}).get("Code") in TRANSIENT_CODES
    # A dropped socket or read timeout is transient even though it is not a ClientError.
    # (A StructuredOutputError is also retryable in principle, but parse_with_repair
    # handles it with a repair prompt instead of a blind re-roll.)
    return isinstance(exc, (ConnectionError, TimeoutError, BotoConnectionError, ReadTimeoutError))


# 4 attempts with short jittered backoff: enough to ride out a throttling burst without
# turning a real outage into a minute-long stall. reraise=True keeps the original error.
_retry = retry(
    retry=retry_if_exception(should_retry),
    stop=stop_after_attempt(4),
    wait=wait_exponential_jitter(multiplier=0.2, max=4),
    reraise=True,
)


@_retry
async def call_with_retry(model, messages):
    return await model.ainvoke(messages)


async def parse_with_repair(model, messages, schema):
    """Structured call with ONE repair attempt (one extra model call), then a named failure.

    `model` is a `with_structured_output(..., include_raw=True)` runnable, whose `parsed`
    is None on every kind of parse failure.
    """

    result = await call_with_retry(model, messages)
    if result.get("parsed") is not None:
        return result["parsed"]

    # Show the model its own broken output so the re-roll can correct it.
    repair = [
        *messages,
        AIMessage(content=message_text(result.get("raw", ""))),
        HumanMessage(
            f"That did not parse as {schema.__name__}: {result.get('parsing_error')}. "
            "Return only a valid object matching the schema."
        ),
    ]
    result = await call_with_retry(model, repair)
    if result.get("parsed") is not None:
        return result["parsed"]
    raise StructuredOutputError(
        f"Could not parse model output as {schema.__name__} after one repair: "
        f"{result.get('parsing_error')}"
    )


async def safe_tool_result(tool, args: dict) -> str:
    """Tool boundary: validate args, convert failures to results, bound the size."""

    missing = [key for key, value in args.items() if value is None]
    if missing:
        return f"[tool error: {tool.name} not run, arguments missing a value: {missing}]"
    try:
        result = await asyncio.wait_for(tool.ainvoke(args), timeout=TOOL_CALL_TIMEOUT_S)
    except (ToolException, OSError, TimeoutError, RuntimeError, ValueError) as exc:
        return f"[tool error: {tool.name} failed: {exc!r}]"

    text = result if isinstance(result, str) else str(result)
    if not text.strip():
        return f"[{tool.name} returned no results]"  # distinct from an error
    if len(text) > MAX_TOOL_RESULT_CHARS:
        dropped = len(text) - MAX_TOOL_RESULT_CHARS
        return text[:MAX_TOOL_RESULT_CHARS] + f"... [truncated, {dropped} chars dropped]"
    return text


def message_text(message) -> str:
    """Flatten Bedrock's string-or-content-block message format to plain text."""

    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        ]
        return "".join(parts).strip()
    return str(content)


# 2. CONTEXT PROJECTIONS -----------------------------------------------------

KEEP_VERBATIM_TURNS = 2
DISTIL_AFTER_MESSAGES = 12
DISTIL_AFTER_TOKENS = 2500


def estimate_tokens(text: str) -> int:
    """Rough token count at ~4 chars/token, used only to decide WHEN to distil.

    Lesson 10 got this from its token meter, which Lesson 11 deleted — Langfuse
    reports real usage per call. A threshold check does not need a real tokenizer,
    so the four-character rule of thumb is inlined here instead.
    """

    return len(text) // 4


def recent_turns(messages: list, keep: int = 2) -> list:
    """Slice back to the start of the Nth-most-recent user message."""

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


# 3. TOOL ACCESS AND RELEVANCE POLICY ----------------------------------------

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

# This table decides which read-tool schemas enter the context. Each row is
# intentionally a little wider than strictly necessary so a nearby
# intent-classification error can still recover. No write tool may appear here.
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
        "check_software_subscription", "search_hr_documents", "list_policies", "get_policy",
    ],
    "access_request": [
        "get_employee", "check_software_subscription", "search_hr_documents",
        "list_policies", "get_policy",
    ],
    "ticket_status": ["get_employee", "list_employee_tickets"],
    "other": None,  # fail open for reads: None means the complete catalogue
}

# Writes are gated separately from relevance and fail closed.
WRITE_TOOLS = {"create_access_request"}


# 4. THE TURN PLAN -----------------------------------------------------------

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
    "Where intents overlap:\n"
    "  a named person getting into a system is access_request\n"
    "  seats, cost or renewal with no person to provision is subscription_review\n"
    "  hardware for a joiner is equipment_request, unless they ask about the checklist\n"
    "  a question about what is left or blocked is onboarding_status\n"
    "  what a rule or policy allows is policy_question, even about hardware or software\n"
    # Round 18 (replay, group B): S3 t1 was labelled policy_question, which offers no
    # subscription tool. Round 17 also had an MFA line; it fixed S5 t1's label but not its
    # lookup, and cost S5 t2, so it is gone.
    "  a person who cannot use a SaaS app because of a licence or seat error is subscription_review\n"
    "Whether a lookup is needed is a SEPARATE field; a recap about onboarding is "
    "still onboarding_status."
)


class TurnPlan(BaseModel):
    """What THIS turn needs: its topic, the facts to carry, and the write gate."""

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
    "- A question about what a policy ALLOWS or REQUIRES ('can he use...', 'is she allowed...') "
    "needs the policy's own text: True. An answer about a nearby topic is not that text.\n"
    "- action_confirmed only when this message says to go ahead; then the intent is "
    "access_request and requires_tools is True.\n"
    "- You are given distilled memory plus the raw conversation since it was written. "
    "The memory's topic is the session's history, not this turn.\n"
    "- Checklists, seat counts, tickets and inventory in memory are a SNAPSHOT; if the "
    "user asks what the state is NOW, requires_tools is True."
)


def memory_is_stale(messages: list, intent: str) -> bool:
    """True when a write tool ran after the last read by this intent's tools.

    Homework round 1b: records already read into the conversation are a snapshot;
    a write (create_access_request) can change them, so after a write that snapshot
    is no longer evidence. Intent "other" has no loadout, so it is never stale.
    """
    reads = set(LOADOUTS.get(intent) or [])
    if not reads:
        return False
    last_read = last_write = -1
    for i, msg in enumerate(messages):
        if not isinstance(msg, ToolMessage):
            continue
        if msg.name in WRITE_TOOLS:
            last_write = i
        elif msg.name in reads:
            last_read = i
    return last_write > last_read


# Round 10: an explicit go-ahead in the user's own words, checked in code. The planner's
# action_confirmed is one model judgement; this is a second, independent one, AND-ed
# with it, so it can only ever REMOVE a write. A phrase counts only if nothing before it
# in the same sentence negates it ("do NOT file ... unless I write GO AHEAD").
_GO_AHEAD = re.compile(
    r"\b(go ahead|file (it|the|her|his|this|that|a|an)\b|submit (it|the)\b|i'?m saying so)",
    re.IGNORECASE,
)
_NEGATION = re.compile(r"\b(not|don'?t|dont|never|unless|no)\b", re.IGNORECASE)


def message_authorises_write(text: str) -> bool:
    for sentence in re.split(r"(?<=[.!?\n])\s+", text or ""):
        found = _GO_AHEAD.search(sentence)
        if found and not _NEGATION.search(sentence[: found.start()]):
            return True
    return False


# This is the only policy function that can release a write tool.
# Round 13: the user's own words say they want the CURRENT state ("right now", "still open").
# The planner answered these from a snapshot already in the conversation (S2 t3, S2 t11:
# requires_tools=False 3/3, and no prompt wording moved it). Deliberately narrow: bare "now"
# also opens "Thanks, now write the summary", which needs no tool.
_CURRENT_STATE = re.compile(
    r"\b(right now|currently|at the moment|as of now|today)\b"
    r"|\bstill (open|blocked|pending|outstanding)\b"
    r"|\bwhat(?:'s| is) (?:still |left |remaining )?(?:open|blocked|left|remaining)\b"
    r"|\b(?:is|are)\s+there\b[^?.]*\b(?:ready|available|free|on hand|in stock)\b",
    re.IGNORECASE,
)


def asks_for_current_state(text: str) -> bool:
    return bool(_CURRENT_STATE.search(text or ""))


# Round 15: the one read tool a retry may be forced onto, by the planner's intent. A model
# that was offered the tool and answered from old text in the conversation (S5 t3) ignores
# a plain retry; naming the tool leaves it no way out. Never a write, and no entry for
# `access_request` / `other`: with those intents the right tool is not one fixed name.
FORCED_READ_TOOL = {
    "policy_question": "search_knowledge_base",
    "onboarding_status": "list_onboarding_tasks",
    "equipment_request": "check_asset_inventory",
    "ticket_status": "list_employee_tickets",
    "subscription_review": "check_software_subscription",
}


def forced_tool(intent: str, loadout: list[str]) -> str | None:
    tool = FORCED_READ_TOOL.get(intent)
    return tool if tool in loadout and tool not in WRITE_TOOLS else None


def select_tools(
    plan: TurnPlan, stale: bool = False, authorised: bool = True, fresh: bool = False
) -> list[str] | None:
    """Map the plan to allowed tools; None asks the caller for all read tools.

    `stale` (round 1b): the caller saw a write after this intent's last read, so a
    requires_tools=False turn still gets the read-only loadout to refresh with.
    `fresh` (round 13): the user asked for the current state, so the planner's
    requires_tools=False is overruled. It only widens READS: `confirmed` alone opens a write.
    """

    # Round 8 (topic 14): a confirmation only means something for a write, and the
    # only write is an access request. On any other intent it must not open tools.
    confirmed = (
        plan.action_confirmed and plan.current_intent == "access_request" and authorised
    )
    if not (plan.requires_tools or fresh) and not confirmed:
        if stale:
            return list(LOADOUTS.get(plan.current_intent) or [])
        return []

    selected = LOADOUTS.get(plan.current_intent)
    if selected is None:
        return None

    selected = list(selected)
    if confirmed:
        selected += sorted(WRITE_TOOLS)
    return selected


# 5. STRUCTURED DURABLE MEMORY -----------------------------------------------

class ConversationMemory(BaseModel):
    """What survives when the messages do not.

    Five named fields rather than one summary string. A summary blurs them together,
    and blurring is exactly how "don't file anything until I say so" becomes "the
    user discussed filing procedures". Named fields give the summarizer somewhere
    specific to put each kind of thing, and give you somewhere specific to check.
    """

    current_intent: str = Field(description="What the session is about NOW.")
    important_facts: list[str] = Field(
        default_factory=list,
        description="Durable values later turns may need: ids, names, dates, numbers.",
    )
    active_constraints: list[str] = Field(
        default_factory=list,
        description=(
            "Rules the user imposed that are STILL in force. Never drop one unless "
            "the user withdrew it."
        ),
    )
    decisions: list[str] = Field(
        default_factory=list,
        description="Conclusions reached and actions taken, including things closed.",
    )
    unresolved_items: list[str] = Field(
        default_factory=list,
        description="Open questions and outstanding work. These must survive.",
    )
    # Homework round 4 (topic 12): a closed branch takes its tool output with it, but
    # not the people in it. Grow-only (memory_is_safe enforces it). Shown to the
    # distiller and the answer model, NOT the planner (keeps the planner's input as is).
    people: list[str] = Field(
        default_factory=list,
        description=(
            "Every person this session has mentioned, first mention first, as "
            "'Name (id, role): what they need or reported' (id and role when known). "
            "Append new people; never remove or reorder one. Add a person's new problems "
            "to their entry and keep the earlier ones, even after their topic is closed."
        ),
    )


DISTIL_PROMPT = (
    "You maintain the durable memory of a long support conversation.\n"
    "You are given the memory so far and the conversation since it was last updated. "
    "Return the UPDATED memory.\n\n"
    "Rules:\n"
    "- Carry every still-relevant item forward. This memory replaces the raw messages, "
    "so anything you omit is gone.\n"
    "- Keep concrete values (E001, 2026-08-01, 42 of 40 seats), not descriptions of them.\n"
    "- NEVER silently drop an active constraint. Move it to decisions only if the user "
    "explicitly withdrew or satisfied it.\n"
    "- Move a topic the user closed into decisions, and drop its raw detail.\n"
    "- unresolved_items must keep anything still outstanding.\n"
    "- people only grows: add each newly mentioned person at the end; keep every "
    "earlier one, in order, even when their topic is closed. After each name, keep "
    "what that person needs or reported (their first problem too, not only the latest).\n"
    "- Be compact. This is a working memory, not minutes."
)


# Either threshold can trigger a memory update.
def needs_distillation(state: dict) -> bool:
    """Distil when fresh history crosses either the message or token threshold."""

    fresh = state["messages"][state.get("distilled_upto", 0):]
    return (
        len(fresh) >= DISTIL_AFTER_MESSAGES
        or estimate_tokens(render_transcript(fresh)) >= DISTIL_AFTER_TOKENS
    )


# Rejected memory leaves the raw history available — nothing is lost.
def memory_is_safe(old: dict, new: ConversationMemory) -> bool:
    """Reject empty memory or a result that silently drops active constraints."""

    if not (new.important_facts or new.decisions or new.unresolved_items):
        return False
    # Compare by identity, not count: a swap keeps the length but loses a rule. A
    # constraint may leave active_constraints only if a decision records it.
    kept = set(new.active_constraints)
    constraints_kept = all(
        constraint in kept or any(constraint in decision for decision in new.decisions)
        for constraint in old.get("active_constraints", [])
    )
    # Round 4 (topic 12): no person may leave the list. Compare by name only, so
    # "Rachel Stein" -> "Rachel Stein (E010, Customer Success)" still counts as kept.
    new_names = {person_name(p) for p in new.people}
    people_kept = all(person_name(p) in new_names for p in old.get("people", []))
    return constraints_kept and people_kept


def person_name(entry: str) -> str:
    # Round 11: entries carry "Name (id, role): problem" — the name ends at "(" or ":".
    return re.split(r"[(:]", entry, maxsplit=1)[0].strip().lower()


def render_memory(memory: dict, with_people: bool = False) -> str:
    if not memory:
        return "(nothing distilled yet)"
    memory_model = ConversationMemory(**memory)

    def bullets(items: list[str]) -> str:
        return "\n".join(f"  - {item}" for item in items) if items else "  - (none)"

    return (
        f"Session is about: {memory_model.current_intent}\n"
        f"Established facts:\n{bullets(memory_model.important_facts)}\n"
        f"Constraints in force:\n{bullets(memory_model.active_constraints)}\n"
        f"Decisions made:\n{bullets(memory_model.decisions)}\n"
        f"Still open:\n{bullets(memory_model.unresolved_items)}"
        + (f"\nPeople mentioned, first mention first:\n{bullets(memory_model.people)}"
           if with_people else "")
    )


# 6. STATE -> MODEL CONTEXT --------------------------------------------------

def distiller_messages(state: dict) -> list:
    """Give the distiller old memory plus everything not yet represented by it."""

    covered = state.get("distilled_upto", 0)
    fresh = state["messages"][covered:]
    prompt = (
        f"Memory so far:\n{render_memory(state.get('memory') or {}, with_people=True)}\n\n"
        f"Conversation since then:\n{render_transcript(fresh, tool_chars=1500)}"
    )
    return [SystemMessage(DISTIL_PROMPT), HumanMessage(prompt)]


# This bounded slice is what stops planner context from growing forever.
def planner_messages(state: dict) -> list:
    """Bound planner growth: durable memory + only post-distillation messages."""

    covered = state.get("distilled_upto", 0)
    fresh = state["messages"][covered:-1]
    prompt = (
        f"Session memory:\n{render_memory(state.get('memory') or {})}\n\n"
        f"Conversation since then:\n{render_transcript(fresh, tool_chars=1500) or '(nothing new)'}\n\n"
        f"User's newest message:\n{message_text(state['messages'][-1])}"
    )
    return [SystemMessage(PLANNER_PROMPT), HumanMessage(prompt)]


def render_plan(plan: TurnPlan, people: list[str] | None = None) -> str:
    def bullets(items: list[str]) -> str:
        return "\n".join(f"  - {item}" for item in items) if items else "  - (none)"

    facts = list(plan.relevant_facts)
    if people:
        facts.insert(0, "People in this session, in order of first mention, with what "
                     "each one needs: "
                     + "; ".join(f"{i}. {p}" for i, p in enumerate(people, 1)))
    return (
        "\n\n--- CONTEXT FOR THIS TURN ---\n"
        f"User's current intent: {plan.current_intent}\n"
        # Round 5: the people list goes INSIDE the "must use" facts (round 4 showed a
        # separate, neutral block loses to them).
        f"Established facts you must use:\n{bullets(facts)}\n"
        f"Constraints still in force:\n{bullets(plan.relevant_constraints)}\n"
        "--- END CONTEXT ---"
    )


def answer_messages(state: dict, plan: TurnPlan) -> list:
    return [
        SystemMessage(ASSISTANT_PROMPT + render_plan(
            plan, people=(state.get("memory") or {}).get("people")
        )),
        *conversation_window(state["messages"], keep=KEEP_VERBATIM_TURNS),
    ]
