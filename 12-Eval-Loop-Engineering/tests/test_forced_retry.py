"""Round 15: a retry after a skipped lookup names the tool, so the model cannot answer from old text."""

import pytest

from agent import FORCED_READ_TOOL, WRITE_TOOLS, forced_tool

READS = ["search_knowledge_base", "list_onboarding_tasks", "check_asset_inventory",
         "list_employee_tickets", "check_software_subscription", "get_employee"]


def test_policy_question_forces_the_knowledge_base_search():
    assert forced_tool("policy_question", READS) == "search_knowledge_base"


@pytest.mark.parametrize("intent", ["access_request", "other", "employee_lookup", "", "nonsense"])
def test_no_forced_tool_where_the_right_tool_is_not_fixed(intent):
    assert forced_tool(intent, READS) is None


def test_the_tool_must_be_in_the_loadout():
    assert forced_tool("policy_question", ["get_employee"]) is None


def test_a_write_is_never_forced():
    assert not set(FORCED_READ_TOOL.values()) & WRITE_TOOLS
    assert forced_tool("access_request", READS + ["create_access_request"]) is None
