import datetime
from decimal import Decimal

import pytest
from sqlalchemy import delete, insert, null, select

from financial_dashboard.db import (
    Account,
    Card,
    Email,
    SmsMessage,
    StatementUpload,
    Transaction,
    TransactionTag,
)
from financial_dashboard.services.transaction_references import move_references
from financial_dashboard.services.transaction_tags import MAX_TAGS_PER_TRANSACTION

pytestmark = pytest.mark.anyio


async def _seed_transaction(session, *, amount: str = "42.15"):
    account = Account(
        bank="SyntheticBank",
        label="Synthetic checking",
        type="credit_card",
        account_number="123456789012",
    )
    session.add(account)
    await session.flush()
    card = Card(
        account_id=account.id,
        card_mask="4111111111119876",
        label="Synthetic card",
        is_primary=True,
        active=True,
    )
    email = Email(
        provider="synthetic",
        message_id="synthetic-message",
        status="parsed",
        received_at=datetime.datetime(2030, 1, 2, 10, 0),
    )
    sms = SmsMessage(
        bank="SyntheticBank",
        sender="SYNTH",
        body="Synthetic message body",
        received_at=datetime.datetime(2030, 1, 2, 10, 0, 5),
        status="enriched",
    )
    statement = StatementUpload(
        account_id=account.id,
        bank="SyntheticBank",
        filename="synthetic.pdf",
        file_path="/private/synthetic.pdf",
        status="parsed",
    )
    session.add_all([card, email, sms, statement])
    await session.flush()
    transaction = Transaction(
        account_id=account.id,
        card_id=card.id,
        email_id=email.id,
        sms_message_id=sms.id,
        statement_upload_id=statement.id,
        bank="SyntheticBank",
        email_type="synthetic_cc_payment_alert",
        direction="credit",
        amount=Decimal(amount),
        currency="INR",
        transaction_date=datetime.date(2030, 1, 2),
        transaction_time=datetime.time(10, 0, 3),
        counterparty="Synthetic Merchant",
        card_mask="4111111111119876",
        account_mask="123456789012",
        reference_number="SYNTHETIC-REF-001",
        channel="online",
        balance=Decimal("900.00"),
        raw_description="Synthetic raw description",
        note="Synthetic note",
        source="sms+email",
        notified_channel="sms",
        category="synthetic_category",
        category_method="manual",
        category_confidence=0.95,
        category_model="synthetic-model",
        category_input_hash="synthetic-hash",
        category_vocab_version=2,
        categorized_at=datetime.datetime(2030, 1, 2, 11, 0),
        review_status="reviewed",
        review_reason="Synthetic review",
        notify_attempts=1,
    )
    session.add(transaction)
    await session.flush()
    sms.transaction_id = transaction.id
    await session.commit()
    return transaction, account, card, email, sms, statement


async def test_transaction_list_is_bounded_filtered_stable_and_redacted(
    client, session
):
    first, account, card, email, sms, statement = await _seed_transaction(session)
    first.note = "n" * 1_500
    second = Transaction(
        bank="OtherBank",
        email_type="other_alert",
        direction="debit",
        amount=Decimal("5.00"),
        transaction_date=datetime.date(2030, 1, 3),
    )
    session.add(second)
    await session.commit()

    response = await client.get(
        "/api/transactions",
        params={
            "account_id": account.id,
            "card_id": card.id,
            "email_id": email.id,
            "sms_message_id": sms.id,
            "statement_upload_id": statement.id,
            "date_from": "2030-01-01",
            "date_to": "2030-01-02",
            "direction": "credit",
            "amount": "42.15",
            "bank": "syntheticbank",
            "email_type": "synthetic_cc_payment_alert",
            "source": "sms+email",
            "category": "synthetic_category",
            "review_status": "reviewed",
            "reference_number": "SYNTHETIC-REF-001",
        },
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["returned_count"] == 1
    assert body["total_count"] == 1
    assert [item["id"] for item in body["items"]] == [first.id]
    item = body["items"][0]
    assert item["card_mask"] == "XXXX9876"
    assert item["account_mask"] == "XXXX9012"
    assert item["reference_number"] == "SYNTHETIC-REF-001"
    assert "4111111111119876" not in response.text
    assert "123456789012" not in response.text
    assert item["raw_description"] == "Synthetic raw description"
    assert item["note"] == "n" * 1_000
    assert item["note_truncated"] is True
    assert "/private/synthetic.pdf" not in response.text


async def test_transaction_list_text_category_and_exclusion_filters(client, session):
    """``q`` searches the row text and treats wildcard characters as literal
    text.
    ``category`` repeats as an OR. ``exclude_from_cashflow`` narrows the rows."""

    def _row(**fields):
        return Transaction(
            bank=fields.pop("bank", "SyntheticBank"),
            email_type="synthetic_alert",
            direction="debit",
            amount=Decimal("1.00"),
            **fields,
        )

    rows = {
        "counterparty": _row(counterparty="Alpha Store", category="dining"),
        "description": _row(
            raw_description="upi to ALPHA",
            category="groceries",
            exclude_from_cashflow=True,
        ),
        "note": _row(note="alpha refund", category="shopping"),
        "other": _row(counterparty="Beta", category="dining"),
    }
    session.add_all(rows.values())
    await session.commit()
    name_by_id = {row.id: name for name, row in rows.items()}

    async def _names(params):
        response = await client.get("/api/transactions", params=params)
        assert response.status_code == 200, response.text
        return {name_by_id[item["id"]] for item in response.json()["items"]}

    assert await _names({"q": "Alpha"}) == {"counterparty", "description", "note"}
    assert await _names({"q": "Alph_"}) == set()
    assert await _names({"counterparty_search": "alpha"}) == {"counterparty"}
    assert await _names({"counterparty_search": "ALPHA ST"}) == {"counterparty"}
    assert await _names({"counterparty_search": "%"}) == set()
    assert await _names({"counterparty_search": "_"}) == set()
    assert await _names({"category": ["dining", "groceries"]}) == {
        "counterparty",
        "description",
        "other",
    }
    assert await _names(
        {
            "q": "alpha",
            "category": ["dining", "groceries"],
            "exclude_from_cashflow": "false",
        }
    ) == {"counterparty"}


async def test_transaction_list_currency_filter(client, session):
    rows = {
        "inr": Transaction(
            bank="synthetic",
            email_type="synthetic",
            direction="debit",
            amount=Decimal("1.00"),
            currency="INR",
        ),
        "null": Transaction(
            bank="synthetic",
            email_type="synthetic",
            direction="debit",
            amount=Decimal("2.00"),
            currency=null(),
        ),
        "usd": Transaction(
            bank="synthetic",
            email_type="synthetic",
            direction="debit",
            amount=Decimal("3.00"),
            currency="USD",
        ),
        "eur": Transaction(
            bank="synthetic",
            email_type="synthetic",
            direction="debit",
            amount=Decimal("4.00"),
            currency="EUR",
        ),
        "sgd": Transaction(
            bank="synthetic",
            email_type="synthetic",
            direction="debit",
            amount=Decimal("5.00"),
            currency="SGD",
        ),
    }
    session.add_all(rows.values())
    await session.commit()
    name_by_id = {row.id: name for name, row in rows.items()}

    async def _names(currency):
        response = await client.get("/api/transactions", params={"currency": currency})
        assert response.status_code == 200, response.text
        return {name_by_id[item["id"]] for item in response.json()["items"]}

    assert await _names("INR") == {"inr", "null"}
    assert await _names("inr") == {"inr", "null"}
    assert await _names("USD") == {"usd"}
    assert await _names("EUR") == {"eur"}
    assert await _names("SGD") == {"sgd"}


async def test_transaction_tags_crud_bulk_and_filter(client, session):
    session.add_all(
        [
            Transaction(
                bank="synthetic",
                email_type="synthetic",
                direction="debit",
                amount=Decimal(amount),
            )
            for amount in ("42.15", "43.15", "44.15")
        ]
    )
    await session.commit()
    first, second, third = (
        await session.scalars(select(Transaction).order_by(Transaction.id))
    ).all()
    first_id, second_id, third_id = first.id, second.id, third.id

    tagged = await client.post(
        f"/api/transactions/{first_id}/tags",
        json={"tags": ["#2026-Trip", " Reimbursable ", "2026-trip"]},
    )
    assert tagged.status_code == 200, tagged.text
    assert tagged.json()["tags"] == ["2026-trip", "reimbursable"]

    invalid = await client.post(
        f"/api/transactions/{first_id}/tags", json={"tags": ["bad/tag"]}
    )
    assert invalid.status_code == 400

    missing = await client.post(
        "/api/transactions/999999/tags", json={"tags": ["2026-trip"]}
    )
    assert missing.status_code == 404

    added = await client.post(
        "/api/transactions/tags/bulk-add",
        json={"ids": [first_id, second_id, 999999], "tag": "2026-trip"},
    )
    assert added.status_code == 200, added.text
    assert added.json()["updated_count"] == 1

    repeat = await client.post(
        "/api/transactions/tags/bulk-add",
        json={"ids": [first_id, second_id], "tag": "2026-trip"},
    )
    assert repeat.status_code == 200, repeat.text
    assert repeat.json()["updated_count"] == 0

    listed = await client.get("/api/transactions", params={"tag": "2026-trip"})
    assert listed.status_code == 200, listed.text
    items = listed.json()["items"]
    assert {item["id"] for item in items} == {first_id, second_id}
    assert all("2026-trip" in item["tags"] for item in items)

    detail = await client.get(f"/api/transactions/{first_id}")
    assert detail.status_code == 200, detail.text
    assert detail.json()["tags"] == ["2026-trip", "reimbursable"]

    removed = await client.post(
        "/api/transactions/tags/bulk-remove",
        json={"ids": [first_id], "tag": "2026-trip"},
    )
    assert removed.status_code == 200, removed.text
    remaining = await client.get("/api/transactions", params={"tag": "2026-trip"})
    assert remaining.status_code == 200, remaining.text
    assert [item["id"] for item in remaining.json()["items"]] == [second_id]
    assert third_id not in {item["id"] for item in remaining.json()["items"]}

    # Another save wrote tags after this session read the tags of the row.
    await session.refresh(second, ["tags"])
    await session.execute(
        insert(TransactionTag),
        [{"transaction_id": second_id, "tag": tag} for tag in ("late", "old")],
    )
    await session.commit()
    raced = await client.post(
        f"/api/transactions/{second_id}/tags", json={"tags": ["late", "extra"]}
    )
    assert raced.status_code == 200, raced.text
    stored = await client.get(f"/api/transactions/{second_id}")
    assert stored.json()["tags"] == ["extra", "late"]

    # A merge moves tags that the session holds loaded. A delete removes tags
    # that the session does not hold.
    session.expire_all()
    await session.refresh(first, ["tags"])
    await move_references(session, first_id, third_id)
    for row in (first, second):
        await session.delete(row)
    await session.commit()
    tag_rows = await session.execute(
        select(TransactionTag.transaction_id, TransactionTag.tag)
    )
    assert tag_rows.all() == [(third_id, "reimbursable")]


async def test_transaction_list_orders_newest_first_and_paginates(client, session):
    rows = [
        Transaction(
            bank="synthetic",
            email_type="synthetic",
            direction="debit",
            amount=Decimal(str(index)),
        )
        for index in range(1, 4)
    ]
    session.add_all(rows)
    await session.commit()

    response = await client.get("/api/transactions", params={"limit": 2, "offset": 1})

    assert response.status_code == 200
    body = response.json()
    assert body["total_count"] == 3
    assert [item["id"] for item in body["items"]] == [rows[1].id, rows[0].id]


async def test_transaction_detail_returns_provenance_without_file_paths(
    client, session
):
    transaction, account, card, email, sms, statement = await _seed_transaction(session)

    response = await client.get(f"/api/transactions/{transaction.id}")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["account"] == {
        "id": account.id,
        "bank": "SyntheticBank",
        "label": "Synthetic checking",
        "type": "credit_card",
    }
    assert body["card"] == {
        "id": card.id,
        "label": "Synthetic card",
        "card_mask": "XXXX9876",
        "is_primary": True,
    }
    assert body["email"] == {
        "id": email.id,
        "status": "parsed",
        "timestamp": "2030-01-02T10:00:00",
    }
    assert body["sms"] == {
        "id": sms.id,
        "status": "enriched",
        "timestamp": "2030-01-02T10:00:05",
    }
    assert body["statement"] == {
        "id": statement.id,
        "kind": "cc",
        "status": "parsed",
        "account_id": account.id,
    }
    assert body["raw_description"] == "Synthetic raw description"
    assert body["note"] == "Synthetic note"
    assert body["category_model"] == "synthetic-model"
    assert body["may_affect_cc_payment_state"] is True
    assert "/private/synthetic.pdf" not in response.text

    transaction.raw_description = "R" * 50_001
    transaction.note = "N" * 50_001
    await session.commit()
    body = (await client.get(f"/api/transactions/{transaction.id}")).json()
    assert len(body["raw_description"]) == 50_000
    assert body["raw_description_truncated"] is True
    assert len(body["note"]) == 50_000
    assert body["note_truncated"] is True

    assert (await client.get("/api/transactions/999999")).status_code == 404


async def test_transaction_batch_preserves_requested_order_and_missing_ids(
    client, session
):
    first = Transaction(
        bank="synthetic",
        email_type="synthetic",
        direction="debit",
        amount=Decimal("1.00"),
    )
    second = Transaction(
        bank="synthetic",
        email_type="synthetic",
        direction="debit",
        amount=Decimal("2.00"),
    )
    session.add_all([first, second])
    await session.commit()

    response = await client.post(
        "/api/transactions/batch",
        json={"ids": [second.id, 999999, first.id]},
    )

    assert response.status_code == 200, response.text
    assert [item["id"] for item in response.json()["items"]] == [second.id, first.id]
    assert response.json()["missing_ids"] == [999999]


@pytest.mark.parametrize(
    ("path", "method", "payload"),
    [
        ("/api/transactions?limit=101", "get", None),
        (
            "/api/transactions?date_from=2030-01-03&date_to=2030-01-02",
            "get",
            None,
        ),
        ("/api/transactions/batch", "post", {"ids": [1, 1]}),
        (
            "/api/transactions/1/tags",
            "post",
            {"tags": [f"t-{n}" for n in range(MAX_TAGS_PER_TRANSACTION + 1)]},
        ),
    ],
)
async def test_transaction_reads_validate_bounds(client, path, method, payload):
    response = await client.request(method, path, json=payload)
    assert response.status_code == 422


async def test_tag_limit_holds_for_add_replace_and_merge(client, session):
    rows = [
        Transaction(
            bank="synthetic", email_type="synthetic", direction="debit", amount=amount
        )
        for amount in (Decimal("42.15"), Decimal("43.15"))
    ]
    session.add_all(rows)
    await session.commit()
    full, empty = (row.id for row in rows)
    old_tags = sorted(f"old-{n:02}" for n in range(MAX_TAGS_PER_TRANSACTION))
    await session.execute(
        insert(TransactionTag),
        [{"transaction_id": full, "tag": tag} for tag in old_tags],
    )
    await session.commit()

    async def tags_of(txn_id):
        response = await client.get(f"/api/transactions/{txn_id}")
        assert response.status_code == 200, response.text
        return response.json()["tags"]

    added = await client.post(
        "/api/transactions/tags/bulk-add", json={"ids": [full, empty], "tag": "trip"}
    )
    assert added.status_code == 200, added.text
    assert added.json()["updated_count"] == 1
    assert await tags_of(full) == old_tags
    assert await tags_of(empty) == ["trip"]

    new_tags = sorted(f"new-{n:02}" for n in range(MAX_TAGS_PER_TRANSACTION))
    replaced = await client.post(
        f"/api/transactions/{full}/tags", json={"tags": new_tags}
    )
    assert replaced.status_code == 200, replaced.text
    assert replaced.json()["tags"] == new_tags
    assert await tags_of(full) == new_tags

    # The merge moves only the tags that fit and drops the rest.
    await session.execute(
        insert(TransactionTag),
        [{"transaction_id": empty, "tag": tag} for tag in ("aa", "zz")],
    )
    await session.commit()
    await session.execute(
        delete(TransactionTag).where(
            TransactionTag.transaction_id == full, TransactionTag.tag == "new-49"
        )
    )
    await session.commit()
    moved = await move_references(session, empty, full)
    await session.commit()
    assert moved["transaction_tags"] == 1
    assert moved["transaction_tags.over_limit"] == 2
    assert await tags_of(full) == sorted([*new_tags[:-1], "aa"])
