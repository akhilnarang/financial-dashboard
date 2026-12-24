import datetime
import json

import pytest

from financial_dashboard.db import Account, Receivable, StatementUpload, Transaction
from financial_dashboard.db.enums import PaymentStatus
from financial_dashboard.services import settings as settings_service


async def rpc(client, method, params=None, request_id=1):
    """Send one JSON-RPC request to the MCP endpoint and return the reply body."""
    response = await client.post(
        "/api/mcp",
        json={
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
            "params": params or {},
        },
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    return response.json()


@pytest.mark.anyio
async def test_mcp_client_reads_rows_and_reports(client, session, monkeypatch):
    monkeypatch.setitem(
        settings_service._cache, "categorization.hidden_identifiers", "Holder"
    )
    food, rent = (
        Transaction(
            bank="testbank",
            email_type="test",
            direction="debit",
            amount=amount,
            counterparty=counterparty,
        )
        for amount, counterparty in ((250, "FOOD APP"), (9000, "PAT HOLDER RENT"))
    )
    card = Account(bank="testbank", type="credit_card", label="Holder card")
    session.add_all([food, rent, card, Receivable(person="Pat Holder", amount=500)])
    await session.flush()
    bill = StatementUpload(
        account_id=card.id,
        bank="testbank",
        filename="bill.pdf",
        file_path="bill.pdf",
        status="imported",
        due_date="25/08/2099",
        total_amount_due="1,000.00",
        payment_status=PaymentStatus.UNPAID,
        created_at=datetime.datetime(2099, 8, 1, 6, 0, tzinfo=datetime.UTC),
    )
    session.add(bill)
    await session.flush()
    session.add(
        Transaction(
            account_id=card.id,
            bank="testbank",
            email_type="testbank_cc_payment_alert",
            direction="credit",
            amount=400,
            counterparty="PAT HOLDER",
            transaction_date=datetime.date(2099, 8, 5),
        )
    )
    await session.flush()

    started = (await rpc(client, "initialize", {"protocolVersion": "2025-06-18"}))[
        "result"
    ]
    assert started["protocolVersion"] == "2025-06-18"
    assert started["capabilities"] == {"tools": {"listChanged": False}}
    assert started["serverInfo"]["name"] == "financial-dashboard"
    # A notification gets no reply body.
    notified = await client.post(
        "/api/mcp",
        json={"jsonrpc": "2.0", "method": "notifications/initialized"},
    )
    assert notified.status_code == 202

    tools = {
        tool["name"]: tool
        for tool in (await rpc(client, "tools/list"))["result"]["tools"]
    }
    assert len(tools) == 33
    assert {
        name for name, tool in tools.items() if not tool["annotations"]["readOnlyHint"]
    } == {
        "set_card_bill_status",
        "settle_card_payment",
        "pair_self_transfer",
        "create_account",
        "update_account",
        "delete_account",
        "add_card",
        "update_card",
        "delete_card",
        "create_fetch_rule",
        "update_fetch_rule",
        "delete_fetch_rule",
        "start_email_poll",
        "reparse_failed",
        "create_manual_item",
        "record_manual_value",
        "deactivate_manual_item",
        "edit_manual_value",
        "delete_manual_value",
        "delete_statement",
    }
    # No account tool takes the statement password through a model.
    assert (
        "statement_password" not in tools["update_account"]["inputSchema"]["properties"]
    )
    assert tools["delete_statement"]["annotations"]["destructiveHint"] is True
    # The tool name is the MCP tool, never one of its arguments.
    assert "name" not in tools["list_transactions"]["inputSchema"]["properties"]
    assert "search" in tools["list_transactions"]["inputSchema"]["properties"]

    read = (
        await rpc(
            client,
            "tools/call",
            {"name": "list_transactions", "arguments": {"search": "food"}},
        )
    )["result"]
    assert read["isError"] is False
    assert [row["id"] for row in read["structuredContent"]["items"]] == [food.id]
    # The row has null fields. A client checks the result against the output
    # schema, so every required field must be there, null or not.
    output_defs = tools["list_transactions"]["outputSchema"]["$defs"]
    required = set(output_defs["AssistantTransaction"]["required"])
    assert required <= read["structuredContent"]["items"][0].keys()

    owed = (
        await rpc(client, "tools/call", {"name": "list_receivables", "arguments": None})
    )["result"]
    assert [item["person"] for item in owed["structuredContent"]["items"]] == [
        "[redacted-name]"
    ]

    # A report is text for the user; through MCP it reaches a model, so a
    # configured name is hidden there too.
    report = (
        await rpc(
            client,
            "tools/call",
            {"name": "show_transactions", "arguments": {"search": "rent"}},
        )
    )["result"]
    assert "[redacted-name]" in report["content"][0]["text"]
    assert "HOLDER" not in report["content"][0]["text"].upper()
    # A link query could carry a name past the redaction, so there are none.
    assert "<" not in report["content"][0]["text"]

    # Bad arguments are a tool error that the model can fix, not a protocol error.
    bad = (
        await rpc(
            client,
            "tools/call",
            {"name": "list_transactions", "arguments": {"limit": 99}},
        )
    )["result"]
    assert bad["isError"] is True

    # A card bill without a payment alert can be marked paid.
    dues = (
        await rpc(
            client,
            "tools/call",
            {"name": "list_card_payments", "arguments": {"account_id": card.id}},
        )
    )["result"]
    due = json.loads(dues["content"][0]["text"])
    assert due["statement_id"] == bill.id
    # A payer name is hidden like any other row.
    assert [row["counterparty"] for row in due["settled"]] == ["[redacted-name]"]
    unknown = (
        await rpc(
            client,
            "tools/call",
            {
                "name": "settle_card_payment",
                "arguments": {"statement_id": bill.id, "sms_id": 999},
            },
        )
    )["result"]
    assert unknown["isError"] is True
    marked = (
        await rpc(
            client,
            "tools/call",
            {
                "name": "set_card_bill_status",
                "arguments": {"statement_id": bill.id, "status": "paid"},
            },
        )
    )["result"]
    assert marked["isError"] is False
    assert json.loads(marked["content"][0]["text"])["payment_status"] == "paid"
    added = (
        await rpc(
            client,
            "tools/call",
            {
                "name": "add_card",
                "arguments": {
                    "account_id": card.id,
                    "card_mask": "XX0009",
                    "label": "Pat Holder",
                },
            },
        )
    )["result"]
    shown = json.loads(added["content"][0]["text"])
    assert [shown["label"], *(c["label"] for c in shown["cards"])] == [
        "[redacted-name] card",
        "[redacted-name]",
    ]
    cleared = (
        await rpc(
            client,
            "tools/call",
            {
                "name": "update_account",
                "arguments": {"account_id": card.id, "bank": None},
            },
        )
    )["result"]
    assert cleared["isError"] is True
    kept = (
        await rpc(
            client,
            "tools/call",
            {"name": "delete_account", "arguments": {"account_id": card.id}},
        )
    )["result"]
    assert json.loads(kept["content"][0]["text"])["deleted"] is False
    assert await session.get(Account, card.id) is not None

    async def _rule_call(name, **arguments):
        reply = await rpc(client, "tools/call", {"name": name, "arguments": arguments})
        return json.loads(reply["result"]["content"][0]["text"])

    rule = await _rule_call("create_fetch_rule", bank="hdfc", sender="a@example.com")
    paused = await _rule_call("update_fetch_rule", rule_id=rule["id"], enabled=False)
    assert (paused["enabled"], paused["sender"]) == (False, "a@example.com")
    assert (await _rule_call("delete_fetch_rule", rule_id=rule["id"])) == {
        "deleted": False
    }
    assert [r["id"] for r in (await _rule_call("list_fetch_rules"))["items"]] == [
        rule["id"]
    ]

    async def _manual_call(name, **arguments):
        reply = await rpc(client, "tools/call", {"name": name, "arguments": arguments})
        return json.loads(reply["result"]["content"][0]["text"])

    loan = await _manual_call(
        "create_manual_item",
        item_name="Loan to Pat Holder",
        kind="asset",
        value="1500.50",
        as_of_date="2026-05-01",
        notes="Pat Holder\nPaid back in May",
    )
    assert (loan["name"], loan["notes"], loan["values"][0]["value"]) == (
        "Loan to [redacted-name]",
        "[redacted-name]\nPaid back in May",
        "1500.50",
    )
    # A JSON number can lose cents, so a value must be a decimal string.
    as_number = await rpc(
        client,
        "tools/call",
        {
            "name": "record_manual_value",
            "arguments": {
                "item_id": loan["id"],
                "value": 1500.5,
                "as_of_date": "2026-06-01",
            },
        },
    )
    assert as_number["result"]["isError"] is True
    snapshot_id = loan["values"][0]["snapshot_id"]
    assert await _manual_call("delete_manual_value", snapshot_id=snapshot_id) == {
        "deleted": False
    }
    listed = await _manual_call("list_manual_items")
    assert [len(item["values"]) for item in listed["items"]] == [1]
    # A delete is a dry run unless the call says otherwise.
    preview = (
        await rpc(
            client,
            "tools/call",
            {
                "name": "delete_statement",
                "arguments": {"kind": "cc", "statement_id": bill.id},
            },
        )
    )["result"]
    assert json.loads(preview["content"][0]["text"])["deleted"] is False
    assert await session.get(StatementUpload, bill.id) is not None
    assert (await rpc(client, "resources/list"))["error"]["code"] == -32601
    # A request id is never null, and a body must be one JSON-RPC object.
    for body in ({"jsonrpc": "2.0", "id": None, "method": "ping"}, [], "{"):
        refused = await client.post(
            "/api/mcp",
            headers={"Content-Type": "application/json"},
            content=body if isinstance(body, str) else json.dumps(body),
        )
        assert refused.status_code == 400
    stream = await client.get("/api/mcp")
    assert (stream.status_code, stream.headers["allow"]) == (405, "POST")
    # The test app runs no fetch service, so no poll starts.
    poll = (
        await rpc(client, "tools/call", {"name": "start_email_poll", "arguments": {}})
    )["result"]
    assert json.loads(poll["content"][0]["text"]) == {"started": False}
    reparsed = (
        await rpc(
            client,
            "tools/call",
            {"name": "reparse_failed", "arguments": {"source": "sms"}},
        )
    )["result"]
    assert json.loads(reparsed["content"][0]["text"])["processed"] == 0


@pytest.mark.anyio
async def test_mcp_refuses_a_browser_origin(client):
    response = await client.post(
        "/api/mcp",
        headers={"Origin": "http://evil.example"},
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
    )

    assert response.status_code == 403
