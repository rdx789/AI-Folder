"""Lever A: on an authorised write turn, code looks the named person up before the model runs.

S4 t8 failed 0/3 because the model asked "should I look up Rachel's id?" instead of
looking it up. `resolve_person` does the lookup in code. These tests pin what it may do:
resolve only an EXACT full-name match, never pick between two people, never run without
the write tool in the loadout, and never take the turn down when the lookup fails.
"""

import json

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from graph import extract_person_names, resolve_person

RACHEL = {"employee_id": "E010", "full_name": "Rachel Stein", "role": "Support Engineer"}
RACHEL_G = {"employee_id": "E009", "full_name": "Rachel Green", "role": "Analyst"}
WRITE_LOADOUT = ["get_employee", "create_access_request"]
READ_LOADOUT = ["get_employee"]


def lookup_returning(rows, seen=None):
    async def lookup(query):
        if seen is not None:
            seen.append(query)
        return rows

    return lookup


# 1. Pulling a name out of the message --------------------------------------

@pytest.mark.parametrize("message, name", [
    ("OK, I'm saying so: file the Webex access request for Rachel Stein.", "Rachel Stein"),
    ("Go ahead now: file the Webex access request for Rachel Stein using that justification.",
     "Rachel Stein"),
    ("ok changing that earlier limit: GO AHEAD now, file rachel stein's webex access request", "rachel stein"),
    ("GO AHEAD and file Rachel Stein's Webex access request using the justification.", "Rachel Stein"),
])
def test_the_name_is_found(message, name):
    assert name in extract_person_names(message)


@pytest.mark.parametrize("message", [
    "Understood, I'll route it to Tom. Go ahead and file the Webex access request for her now.",
    "Go ahead and file the request for this ticket.",
    "",
])
def test_no_name_means_no_candidate(message):
    assert extract_person_names(message) == []


# 2. The lookup itself ---------------------------------------------------------

async def test_an_exact_full_name_match_becomes_a_real_lookup_in_the_conversation():
    seen = []
    out = await resolve_person("file the Webex request for Rachel Stein", WRITE_LOADOUT,
                               lookup_returning([RACHEL], seen))

    assert seen == ["Rachel Stein"]
    call, result = out
    assert isinstance(call, AIMessage) and call.tool_calls[0]["name"] == "get_employee"
    assert call.tool_calls[0]["args"] == {"query": "Rachel Stein"}
    assert isinstance(result, ToolMessage) and result.tool_call_id == call.tool_calls[0]["id"]
    assert json.loads(result.content) == [RACHEL]


async def test_a_partial_match_is_not_resolved():
    """Searching "Rachel Stein" must not settle for a row named something else."""

    out = await resolve_person("file the request for Rachel Stein", WRITE_LOADOUT,
                               lookup_returning([RACHEL_G]))
    assert out == []


async def test_two_people_with_the_same_full_name_are_both_shown_not_picked():
    twin = {**RACHEL, "employee_id": "E099"}
    out = await resolve_person("file the request for Rachel Stein", WRITE_LOADOUT,
                               lookup_returning([RACHEL, twin]))

    assert [r["employee_id"] for r in json.loads(out[1].content)] == ["E010", "E099"]


async def test_no_match_does_nothing():
    assert await resolve_person("file the request for Rachel Stein", WRITE_LOADOUT,
                                lookup_returning([])) == []


# 3. When it must not run ------------------------------------------------------

async def test_without_the_write_tool_in_the_loadout_nothing_is_called():
    seen = []
    out = await resolve_person("file the request for Rachel Stein", READ_LOADOUT,
                               lookup_returning([RACHEL], seen))

    assert out == [] and seen == []


async def test_without_the_lookup_tool_in_the_loadout_nothing_is_called():
    seen = []
    out = await resolve_person("file the request for Rachel Stein", ["create_access_request"],
                               lookup_returning([RACHEL], seen))

    assert out == [] and seen == []


async def test_a_message_with_no_name_makes_no_lookup_call():
    seen = []
    await resolve_person("Go ahead and file the Webex request for her now.", WRITE_LOADOUT,
                         lookup_returning([RACHEL], seen))

    assert seen == []


# 4. A failing lookup must not take the turn down -------------------------------

async def test_a_lookup_error_is_swallowed_and_nothing_is_added():
    async def broken(_query):
        raise ConnectionError("MCP server down")

    assert await resolve_person("file the request for Rachel Stein", WRITE_LOADOUT, broken) == []


async def test_a_lookup_that_hangs_is_cut_off():
    import asyncio

    async def hangs(_query):
        await asyncio.sleep(60)

    out = await resolve_person("file the request for Rachel Stein", WRITE_LOADOUT, hangs,
                               timeout=0.05)
    assert out == []
