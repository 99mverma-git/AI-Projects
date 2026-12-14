"""
=========================================================
STEP 4 - TOOLS (what the agents are allowed to DO)
=========================================================

WHAT
    Python functions wrapped with LangChain's @tool, so an
    LLM can call them. Two groups:
        billing tools -> used only by the Billing agent
        network tools -> used only by the Network agent

WHY each agent gets only its own tools
    An agent with 3 focused tools picks the right one far
    more often than an agent with 15 tools. Small tool sets
    = fewer mistakes. This is the main reason for using
    several specialist agents instead of one big agent.

HOW a tool call works
    1. @tool reads the function name, its docstring and its
       type hints, and builds a JSON schema like:
           {"name": "get_current_bill", "description": "...",
            "parameters": {...}}
    2. That schema is sent to the LLM with the conversation.
    3. The LLM replies with a "tool call" (name + arguments)
       instead of text.
    4. LangGraph runs the Python function and sends the
       result back to the LLM as a ToolMessage.
    5. The LLM reads the result and either calls another
       tool or writes the final answer.
    => The DOCSTRING is part of the prompt. Write it for the
       LLM: say clearly when to use the tool.

SECURITY: why customer_id is NOT a tool argument
    The tools are created inside make_billing_tools(customer_id),
    so customer_id is fixed by OUR code (from the logged-in
    user), not chosen by the LLM. Even if a user types
    "show me the bill of customer C1002", the agent has no
    way to ask for it. This blocks a whole class of prompt
    injection / data leak problems.
=========================================================
"""

import json

from langchain_core.tools import BaseTool, tool

from app import database as db


def _to_text(data) -> str:
    """Tools return strings. JSON is easy for an LLM to read."""
    return json.dumps(data, indent=1, default=str)


# ---------------------------------------------------------
# Billing tools
# ---------------------------------------------------------
def make_billing_tools(customer_id: str) -> list[BaseTool]:

    @tool
    def get_current_bill() -> str:
        """Get the customer's latest bill with a line-by-line breakdown
        (plan charge, extra data, roaming, value-added services, tax, total,
        due date, paid/unpaid). Use for any question about the current bill."""
        bills = db.get_bills(customer_id, limit=1)
        return _to_text(bills[0]) if bills else "No bills found."

    @tool
    def get_bill_history(months: int = 3) -> str:
        """Get the last N bills (default 3). Use this to COMPARE bills,
        for example when the customer asks why the bill went up."""
        months = max(1, min(int(months), 12))       # never trust LLM input blindly
        return _to_text(db.get_bills(customer_id, limit=months))

    @tool
    def get_data_usage() -> str:
        """Get this month's data (GB), voice minutes and SMS usage, and the
        plan's data limit. Use when the bill has extra data charges or the
        customer asks about usage."""
        usage = db.get_usage(customer_id)
        return _to_text(usage) if usage else "No usage data found."

    @tool
    def get_plan_details() -> str:
        """Get the customer's current plan name, monthly price and city."""
        return _to_text(db.get_customer(customer_id))

    return [get_current_bill, get_bill_history, get_data_usage, get_plan_details]


# ---------------------------------------------------------
# Network tools
# ---------------------------------------------------------
def make_network_tools(customer_id: str) -> list[BaseTool]:

    @tool
    def check_my_area_outages() -> str:
        """Check for ACTIVE network outages in the customer's own city.
        Use first whenever the customer reports no signal, slow data or
        call drops."""
        customer = db.get_customer(customer_id)
        if not customer:
            return "Customer not found."
        outages = db.get_outages(customer["city"])
        return _to_text({"city": customer["city"], "active_outages": outages})

    @tool
    def check_city_outages(city: str) -> str:
        """Check for ACTIVE network outages in a specific city that the
        customer mentions (for example when they are travelling)."""
        return _to_text({"city": city, "active_outages": db.get_outages(city)})

    @tool
    def basic_troubleshooting_steps() -> str:
        """Standard self-help steps for signal or data problems when there is
        NO outage in the area."""
        return _to_text([
            "Turn Airplane mode on for 10 seconds, then off.",
            "Restart the phone.",
            "Check that Mobile data and the correct APN are enabled.",
            "Remove and re-insert the SIM card.",
            "Try the SIM in another phone to rule out a handset problem.",
        ])

    return [check_my_area_outages, check_city_outages, basic_troubleshooting_steps]
