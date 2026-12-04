"""Tests settlement logic for credit card statement rows.

Verifies merging statement rows into stored alert transactions. Covers stale responses
and validation errors.
"""

import datetime
import json
from decimal import Decimal

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from financial_dashboard.db import (
    Account,
    Card,
    PaymentStatus,
    SmsMessage,
    StatementUpload,
    Transaction,
)
from financial_dashboard.db.models import (
    AuditInteraction,
    Receivable,
    ReceivableLink,
    TelegramConversation,
    TelegramMessageContext,
)
from financial_dashboard.services.statement_settlement import (
    HeldRow,
    MatchedRow,
    Reconciliation,
    SettlementError,
    answer,
    row_digest,
)
from financial_dashboard.services.assistant.contracts import (
    ApplyTransactionChanges,
    LinkReceivable,
    PendingChain,
    ScreenshotTransaction,
    ScreenshotTransactionConfirmation,
    VoidTransaction,
    AssistantWriteConfirmation,
    StoredConfirmation,
    TransactionChangesConfirmation,
)
from financial_dashboard.services.assistant.intent_policy import POLICY_VERSION
from tests.conftest import new_test_engine

pytestmark = pytest.mark.anyio

ACCOUNT_ID = 1
AUTHORISED = "2500.00"
SETTLED = "2,529.00"
NARRATION = "MW SAMPLE FUEL STATION Pune"


@pytest.fixture
async def maker():
    engine, holder = new_test_engine()
    yield async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    await engine.dispose()
    holder.close()


def _row(
    *,
    stmt_idx: int = 0,
    amount: str = SETTLED,
    candidates: tuple[int, ...] = (1,),
    recorded: int = 2,
    person: str = "ADDON HOLDER",
) -> HeldRow:
    """Returns a test dictionary for an ambiguous imported statement row."""
    return {
        "stmt_idx": stmt_idx,
        "date": "07/04/2026",
        "amount": amount,
        "direction": "debit",
        "narration": NARRATION,
        "card_number": None,
        "person": person,
        "imported": True,
        "imported_txn_id": recorded,
        "ambiguous": True,
        "candidate_transaction_ids": list(candidates),
    }


def _recon(
    rows: list[HeldRow] | None = None, matched: list[MatchedRow] | None = None
) -> Reconciliation:
    return {"matched": matched or [], "missing": rows or [_row()]}


async def _seed(
    maker,
    *,
    stored: tuple[str, ...] = (AUTHORISED,),
    recon: Reconciliation | None = None,
) -> int:
    """Populates the test database with an account, statement upload, and transactions.

    Returns the generated statement upload ID.
    """
    payload = recon or _recon()
    async with maker() as session:
        session.add(Account(id=ACCOUNT_ID, bank="hdfc", label="CC", type="credit_card"))
        for amount in stored:
            session.add(
                Transaction(
                    account_id=ACCOUNT_ID,
                    bank="hdfc",
                    email_type="transaction",
                    direction="debit",
                    amount=Decimal(amount),
                    currency="INR",
                    transaction_date=datetime.date(2026, 4, 7),
                    counterparty="SAMPLE FUEL STATION",
                    channel="card",
                    card_mask="9012",
                )
            )
        upload = StatementUpload(
            account_id=ACCOUNT_ID,
            bank="hdfc",
            filename="statement.pdf",
            file_path="/nonexistent/statement.pdf",
            status="imported",
            due_date="20/04/2026",
            reconciliation_data=json.dumps(payload),
        )
        session.add(upload)
        await session.flush()

        for entry in payload["missing"]:
            session.add(
                Transaction(
                    id=entry["imported_txn_id"],
                    statement_upload_id=upload.id,
                    account_id=ACCOUNT_ID,
                    bank="hdfc",
                    email_type="cc_statement",
                    direction=entry["direction"],
                    amount=Decimal(entry["amount"].replace(",", "")),
                    currency="INR",
                    transaction_date=datetime.date(2026, 4, 7),
                    counterparty=entry["narration"],
                    channel="cc_statement",
                )
            )
        await session.commit()
        return upload.id


async def _rows(maker) -> list[Transaction]:
    async with maker() as session:
        return list(
            (await session.scalars(select(Transaction).order_by(Transaction.id))).all()
        )


def _link_confirmation(
    transaction_id: int, *, void: bool = False, chained: int | None = None
) -> str:
    """Return a valid stored confirmation that links this row to receivable 1.

    With ``void``, the confirmation voids the row instead. With ``chained``, a
    chained change of that row follows it.
    """
    return StoredConfirmation(
        action=AssistantWriteConfirmation(
            kind="receivable_write",
            request=VoidTransaction(
                name="void_transaction", transaction_id=transaction_id
            )
            if void
            else LinkReceivable(
                name="link_receivable",
                receivable_id=1,
                transaction_id=transaction_id,
                role="charge",
            ),
        ),
        chain=PendingChain(
            calls=[
                ApplyTransactionChanges(
                    name="apply_transaction_changes",
                    transaction_id=chained,
                    changes={"note": {"op": "set", "value": "lunch"}},
                )
            ],
            message="link it, and note lunch",
        )
        if chained is not None
        else None,
        policy_version=POLICY_VERSION,
    ).model_dump_json()


async def test_a_fold_states_what_the_statement_states(maker):
    """Verifies that merging overwrites stored transaction fields with statement data.

    Without this merge, stored records retain outdated amounts, dates, and merchant
    descriptions. An add-on number takes the label of the account's card.
    """
    addon = _row(person="ADDON 0000") | {"counterparty": "SAMPLE FUEL STATION"}
    upload_id = await _seed(maker, recon=_recon([addon]))
    async with maker() as session:
        session.add(
            Card(account_id=ACCOUNT_ID, card_mask="XXXX0000", label="Sample Person")
        )
        alert = await session.get(Transaction, 1)
        alert.transaction_date = datetime.date(2026, 4, 6)
        recorded = await session.get(Transaction, 2)
        recorded.attachment_path = "receipt.jpg"
        # A late SMS enriched the held row before the answer.
        sms = SmsMessage(
            bank="hdfc",
            sender="AD-SAMPLE",
            body="Synthetic card alert",
            received_at=datetime.datetime(2026, 4, 7, 5, 0, tzinfo=datetime.UTC),
            status="enriched",
            transaction_id=2,
        )
        session.add(sms)
        await session.flush()
        recorded.sms_message_id = sms.id
        session.add(
            TelegramMessageContext(
                chat_id=7,
                message_id=1,
                transaction_id=2,
                context_kind="transaction_notification",
            )
        )
        session.add(
            AuditInteraction(
                inbound_chat_id=7, trigger="reply", status="claimed", transaction_id=2
            )
        )
        session.add(
            TelegramConversation(
                chat_id=7,
                started_by="reply",
                transaction_id=2,
                pending_confirmation_json=json.dumps(
                    {"action": {"kind": "merchant_rule", "transaction_id": 2}}
                ),
                pending_confirmation_kind="merchant_rule",
            )
        )
        # A pending link of the folded row goes. One of the survivor stays.
        session.add_all(
            TelegramConversation(
                chat_id=7,
                started_by="ask",
                pending_confirmation_json=_link_confirmation(transaction_id),
                pending_confirmation_kind="receivable_write",
            )
            for transaction_id in (2, 1)
        )
        session.add(
            TelegramConversation(
                chat_id=7,
                started_by="reply",
                pending_confirmation_json=_link_confirmation(2, void=True),
                pending_confirmation_kind="receivable_write",
            )
        )
        # So does a screenshot attach offer for the folded row.
        session.add(
            TelegramConversation(
                chat_id=7,
                started_by="screenshot",
                pending_confirmation_json=StoredConfirmation(
                    action=ScreenshotTransactionConfirmation(
                        kind="screenshot_transaction",
                        read=ScreenshotTransaction.model_validate(
                            {
                                "status": "success",
                                "direction": "debit",
                                "amount": "2529.00",
                                "counterparty": "Friend A",
                                "vpa": None,
                                "utr": "123456789012",
                                "occurred_at": "2026-04-07T10:00:00",
                                "app": "gpay",
                                "account_hint": None,
                            }
                        ),
                        attachment_path="shot.png",
                        media_type="image/png",
                        missing=[],
                        duplicate_of=2,
                    ),
                    policy_version=POLICY_VERSION,
                ).model_dump_json(),
                pending_confirmation_kind="screenshot_transaction",
            )
        )
        # A chained change of the folded row goes too.
        session.add(
            TelegramConversation(
                chat_id=7,
                started_by="reply",
                pending_confirmation_json=_link_confirmation(1, chained=2),
                pending_confirmation_kind="receivable_write",
            )
        )
        # So does a found-row question that offers the folded row.
        session.add(
            TelegramConversation(
                chat_id=7,
                started_by="reply",
                pending_confirmation_json=StoredConfirmation(
                    action=TransactionChangesConfirmation(
                        kind="transaction_changes",
                        requests=[
                            {
                                "name": "apply_transaction_changes",
                                "transaction_id": 1,
                                "changes": {
                                    "exclude_from_cashflow": {
                                        "op": "set",
                                        "value": True,
                                    }
                                },
                            }
                        ],
                        choose=0,
                        candidates=[1, 2],
                    ),
                    policy_version=POLICY_VERSION,
                ).model_dump_json(),
                pending_confirmation_kind="transaction_changes",
            )
        )
        session.add(
            Receivable(
                kind="payable",
                person="Friend A",
                amount=Decimal("2529.00"),
                links=[ReceivableLink(transaction_id=2, role="payment")],
            )
        )
        await session.commit()

    async with maker() as session:
        result = await answer(session, upload_id, 0, row_digest(addon), 1)

    assert result.outcome == "merged"
    [row] = await _rows(maker)
    assert (
        row.id,
        row.amount,
        row.transaction_date,
        row.counterparty,
        row.card_holder,
    ) == (
        1,
        Decimal("2529.00"),
        datetime.date(2026, 4, 7),
        "SAMPLE FUEL STATION",
        "Sample Person",
    )
    # SQLite can reuse id 2. A reply to the old message must reach the survivor.
    async with maker() as session:
        context = await session.scalar(select(TelegramMessageContext))
        queued = await session.scalar(select(AuditInteraction))
        conversations = (await session.scalars(select(TelegramConversation))).all()
        link = await session.scalar(select(ReceivableLink.transaction_id))
        payable = await session.scalar(select(Receivable))
        sms = await session.scalar(select(SmsMessage))
    assert (
        context.transaction_id,
        queued.transaction_id,
        link,
        row.attachment_path,
        sms.transaction_id,
        row.sms_message_id,
    ) == (1, 1, 1, "receipt.jpg", 1, sms.id)
    # The folded amount pays the payable in full, so the merge settles it.
    assert payable.status == "settled"
    # The statement links the survivor only.
    async with maker() as session:
        upload = await session.get(StatementUpload, upload_id)
    assert upload.imported_count == 1
    # A later "yes" must not apply an action that names the deleted id.
    assert [c.pending_confirmation_json for c in conversations] == [
        None,
        None,
        _link_confirmation(1),
        None,
        None,
        None,
        None,
    ]


async def test_only_the_row_the_prompt_showed_is_folded_once(maker):
    """Verifies that a fold applies only to the row the prompt showed, and only once.

    Without this check, a tap can fold a changed row, or fold one row twice. A
    row of another holder is a changed row. Another held row stops offering
    the folded row.
    """
    other = _row(stmt_idx=1, recorded=3, candidates=(1, 2))
    upload_id = await _seed(maker, recon=_recon([_row(), other]))

    async with maker() as session:
        changed = await answer(
            session, upload_id, 0, row_digest(_row(amount="9,999.00")), 1
        )
    async with maker() as session:
        other_holder = await answer(
            session, upload_id, 0, row_digest(_row(person="PRIMARY HOLDER")), 1
        )
    async with maker() as session:
        first = await answer(session, upload_id, 0, row_digest(_row()), 1)
    async with maker() as session:
        second = await answer(session, upload_id, 0, row_digest(_row()), 1)

    assert (
        changed.outcome,
        other_holder.outcome,
        first.outcome,
        second.outcome,
    ) == ("stale", "stale", "merged", "stale")
    assert [row.id for row in await _rows(maker)] == [1, 3]
    async with maker() as session:
        upload = await session.get(StatementUpload, upload_id)
    recon = json.loads(upload.reconciliation_data)
    assert recon["missing"][1]["candidate_transaction_ids"] == [1]


async def test_a_fold_that_lowers_a_payment_reopens_its_payable(maker):
    """Verifies that a fold to a lower statement amount reopens a settled payable.

    Without this check, the payable stays settled with money outstanding.
    """
    upload_id = await _seed(maker, stored=("2600.00",))
    async with maker() as session:
        session.add(
            Receivable(
                kind="payable",
                person="Friend A",
                amount=Decimal("2600.00"),
                status="settled",
                closed_at=datetime.datetime(2026, 4, 8, tzinfo=datetime.UTC),
                links=[ReceivableLink(transaction_id=1, role="payment")],
            )
        )
        await session.commit()

    async with maker() as session:
        result = await answer(session, upload_id, 0, row_digest(_row()), 1)
    async with maker() as session:
        payable = await session.scalar(select(Receivable))

    assert result.outcome == "merged"
    assert (payable.status, payable.closed_at) == ("open", None)


async def test_folding_a_held_payment_credit_recomputes_the_paid_amount(maker):
    """Verifies that a fold into a payment alert recomputes the paid amount.

    The statement already netted that credit into its total due. Without the
    recompute, the alert stays counted as paid and the remaining due reads low.
    """
    held = _row()
    held["direction"] = "credit"
    upload_id = await _seed(maker, recon=_recon([held]))
    async with maker() as session:
        alert = await session.get(Transaction, 1)
        alert.direction = "credit"
        alert.email_type = "hdfc_cc_payment_alert"
        upload = await session.get(StatementUpload, upload_id)
        upload.created_at = datetime.datetime(2026, 4, 1, tzinfo=datetime.UTC)
        upload.total_amount_due = "10,000.00"
        upload.payment_status = PaymentStatus.PARTIALLY_PAID
        upload.payment_paid_amount = Decimal(AUTHORISED)
        upload.is_active = True
        await session.commit()

    async with maker() as session:
        result = await answer(session, upload_id, 0, row_digest(held), 1)
    async with maker() as session:
        upload = await session.get(StatementUpload, upload_id)

    assert result.outcome == "merged"
    assert (upload.payment_paid_amount, upload.payment_status) == (
        Decimal("0.00"),
        PaymentStatus.UNPAID,
    )


async def test_a_row_another_statement_row_holds_is_refused(maker):
    """Verifies that settlement rejects transactions already claimed by other statement
    rows.

    Without this check, two distinct purchases collapse into one record.
    """
    claimed = _recon(matched=[{"stmt_idx": 1, "db_txn_id": 1}])
    upload_id = await _seed(maker, recon=claimed)

    async with maker() as session:
        with pytest.raises(SettlementError):
            await answer(session, upload_id, 0, row_digest(_row()), 1)

    assert [row.amount for row in await _rows(maker)] == [
        Decimal(AUTHORISED),
        Decimal("2529.00"),
    ]


async def test_a_row_the_prompt_did_not_offer_is_refused(maker):
    """Verifies that settlement rejects target transactions not offered as candidates.

    Without this guard, forged or invalid callback requests can corrupt transaction
    history.
    """
    upload_id = await _seed(
        maker, stored=(AUTHORISED, "2512.00"), recon=_recon([_row(recorded=3)])
    )

    async with maker() as session:
        with pytest.raises(SettlementError):
            await answer(session, upload_id, 0, row_digest(_row(recorded=3)), 2)

    assert [row.amount for row in await _rows(maker)] == [
        Decimal(AUTHORISED),
        Decimal("2512.00"),
        Decimal("2529.00"),
    ]
