"""Shared seams for the Webex agent: model, tools, prompt.

Sources (copied, not redesigned):
  - load_tools()      the MCP client side of the client/server boundary. The agent only ever reaches the
                      NovaOps data through the MCP server running in its own process.
  - get_model()       shared agent seam (temperature=0 to reduce drift,
                      which matters once runs are scored).
  - ASSISTANT_PROMPT, message_text()   shared agent seams, verbatim —
                      webex/policy.py imports them.
"""

import os

from dotenv import find_dotenv, load_dotenv
from langchain_aws import ChatBedrockConverse
from langchain_mcp_adapters.client import MultiServerMCPClient

load_dotenv(find_dotenv())

# Lesson 11's 10-tool server (server/server.py). Start it in another terminal first.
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
    "- Answer in at most six sentences; no preamble."
)


def get_model(**kwargs) -> ChatBedrockConverse:
    """The one provider seam (Bedrock). Temperature zero reduces run-to-run drift."""
    return ChatBedrockConverse(model=MODEL_ID, region_name=REGION, temperature=0, **kwargs)


async def load_tools() -> list:
    """Discover the ten NovaOps tools from the MCP server as LangChain tools."""
    client = MultiServerMCPClient(
        {"novaops": {"url": MCP_SERVER_URL, "transport": "streamable_http"}}
    )
    return await client.get_tools()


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
