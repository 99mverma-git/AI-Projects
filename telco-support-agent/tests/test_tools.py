"""Tools and database: correct data, and customers are isolated."""

import json

from app import database as db
from app.tools import make_billing_tools, make_network_tools


def tools_by_name(tools):
    return {t.name: t for t in tools}


def test_bill_total_includes_gst():
    bill = db.get_bills("C1001", limit=1)[0]
    assert bill["month"] == "2026-11"
    # (599 + 250 extra data + 49 VAS) * 1.18
    assert bill["total"] == round(898 * 1.18, 2)


def test_billing_tools_are_bound_to_one_customer():
    t = tools_by_name(make_billing_tools("C1002"))
    bill = json.loads(t["get_current_bill"].invoke({}))
    assert bill["customer_id"] == "C1002"
    assert bill["roaming"] == 1200.0


def test_customer_id_is_not_a_tool_argument():
    # The LLM cannot choose whose data to read: no tool accepts customer_id.
    for tool in make_billing_tools("C1001") + make_network_tools("C1001"):
        assert "customer_id" not in tool.args


def test_bill_history_clamps_bad_input():
    t = tools_by_name(make_billing_tools("C1001"))
    history = json.loads(t["get_bill_history"].invoke({"months": 500}))
    assert len(history) == 2          # clamped to 12, only 2 bills exist


def test_outage_found_for_customer_city():
    t = tools_by_name(make_network_tools("C1001"))   # C1001 lives in Noida
    result = json.loads(t["check_my_area_outages"].invoke({}))
    assert result["city"] == "Noida"
    assert result["active_outages"][0]["area"] == "Sector 62"


def test_resolved_outages_are_not_reported():
    t = tools_by_name(make_network_tools("C1003"))   # Delhi outage is RESOLVED
    result = json.loads(t["check_my_area_outages"].invoke({}))
    assert result["active_outages"] == []


def test_sql_injection_text_is_just_data():
    assert db.get_outages("Noida' OR '1'='1") == []
