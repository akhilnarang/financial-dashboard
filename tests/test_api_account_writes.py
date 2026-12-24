from decimal import Decimal

import pytest

from financial_dashboard.config import get_fernet
from financial_dashboard.db import Account, StatementUpload, Transaction

pytestmark = pytest.mark.anyio


async def test_api_account_and_card_writes_match_the_web_forms(client, session):
    orphan = Transaction(
        bank="synthbank",
        email_type="synthbank_cc_debit",
        direction="debit",
        amount=Decimal("10.00"),
        card_mask="XX0001",
    )
    session.add(orphan)
    await session.commit()

    created = await client.post(
        "/api/accounts",
        json={
            "bank": "synthbank",
            "label": "Synthetic card",
            "type": "credit_card",
            "account_number": "XX0001",
        },
    )
    assert created.status_code == 201, created.text
    account_id = created.json()["id"]
    # A credit card with a number gets a primary card, and the orphan row links.
    assert [c["is_primary"] for c in created.json()["cards"]] == [True]
    await session.refresh(orphan)
    assert orphan.account_id == account_id

    # A partial update keeps every field it does not send.
    renamed = await client.patch(
        f"/api/accounts/{account_id}",
        json={"label": "Renamed card", "statement_password": "pw-123"},
    )
    assert renamed.status_code == 200, renamed.text
    assert (renamed.json()["label"], renamed.json()["bank"]) == (
        "Renamed card",
        "synthbank",
    )
    assert "pw-123" not in renamed.text
    stored = await session.get(Account, account_id)
    await session.refresh(stored)
    assert get_fernet().decrypt(stored.statement_password.encode()) == b"pw-123"
    # A password of only spaces keeps the stored one, as the web form does.
    await client.patch(f"/api/accounts/{account_id}", json={"statement_password": " "})
    await session.refresh(stored)
    assert get_fernet().decrypt(stored.statement_password.encode()) == b"pw-123"
    # A refused write never echoes the password.
    for bad in (
        {"bank": None, "statement_password": "pw-456"},
        {"bank": "   ", "statement_password": "pw-456"},
        {"type": "savings", "statement_password": "pw-456"},
        {"statement_password": ["pw-456"]},
        "pw-456",
    ):
        refused = await client.patch(f"/api/accounts/{account_id}", json=bad)
        assert refused.status_code == 422
        assert "pw-456" not in refused.text

    card = await client.post(
        f"/api/accounts/{account_id}/cards",
        json={"card_mask": "XX0002", "label": "Second"},
    )
    assert card.status_code == 201, card.text
    second = next(c for c in card.json()["cards"] if c["label"] == "Second")
    duplicate = await client.post(
        f"/api/accounts/{account_id}/cards", json={"card_mask": "XX0002"}
    )
    assert duplicate.status_code == 409
    flagged = await client.patch(
        f"/api/accounts/{account_id}/cards/{second['id']}",
        json={"is_primary": True},
    )
    assert next(c for c in flagged.json()["cards"] if c["id"] == second["id"])[
        "is_primary"
    ]

    # A delete is a dry run by default. The rows stay after a real delete.
    card_rows = [
        Transaction(
            bank="synthbank",
            email_type="synthbank_cc_debit",
            direction="debit",
            amount=Decimal("5.00"),
            card_id=card_id,
        )
        for card_id in (second["id"], created.json()["cards"][0]["id"])
    ]
    session.add_all(card_rows)
    await session.commit()
    card_path = f"/api/accounts/{account_id}/cards/{second['id']}"
    assert (await client.delete(card_path)).json()["unlinked_transactions"] == 1
    await client.delete(card_path, params={"dry_run": "false"})
    await session.refresh(card_rows[0])
    assert card_rows[0].card_id is None
    path = f"/api/accounts/{account_id}"
    statement = StatementUpload(
        account_id=account_id, bank="synthbank", filename="s.pdf", file_path="s.pdf"
    )
    session.add(statement)
    await session.commit()
    preview = await client.delete(path)
    # The orphan row links to the account, the other row only to its card.
    assert preview.json() == {
        "dry_run": True,
        "deleted": False,
        "unlinked_transactions": 2,
        "statements": 1,
        "bank_statements": 0,
        "balance_snapshots": 0,
    }
    # A statement keeps the account, because its bill would stay behind.
    refused = await client.delete(path, params={"dry_run": "false"})
    assert refused.status_code == 409
    assert (await client.get(path)).status_code == 200
    await session.delete(statement)
    await session.commit()
    gone = await client.delete(path, params={"dry_run": "false"})
    assert gone.json()["deleted"] is True
    assert gone.headers["cache-control"] == "no-store"
    await session.refresh(orphan)
    await session.refresh(card_rows[1])
    assert (orphan.account_id, card_rows[1].card_id) == (None, None)
    assert (await client.delete(path)).status_code == 404
