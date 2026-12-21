from decimal import Decimal

import pytest

from financial_dashboard.config import get_fernet
from financial_dashboard.db import Account, Transaction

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
    refused = await client.patch(f"/api/accounts/{account_id}", json={"bank": None})
    assert refused.status_code == 422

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
    path = f"/api/accounts/{account_id}"
    preview = await client.delete(path)
    assert preview.json() == {
        "dry_run": True,
        "deleted": False,
        "unlinked_transactions": 1,
    }
    assert (await client.get(path)).status_code == 200
    gone = await client.delete(path, params={"dry_run": "false"})
    assert gone.json()["deleted"] is True
    assert gone.headers["cache-control"] == "no-store"
    await session.refresh(orphan)
    assert orphan.account_id is None
    assert (await client.delete(path)).status_code == 404
