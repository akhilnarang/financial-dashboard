"""UPI screenshots become provisional rows. All names, amounts and UTRs are synthetic."""

import base64
import datetime
import json
from collections.abc import AsyncIterator, Sequence
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, NamedTuple
from unittest.mock import AsyncMock, MagicMock

import pytest
from bank_statement_parser.models import BankTransaction, ParsedBankStatement
from cc_parser.parsers.models import Transaction as CcTransaction
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import financial_dashboard.db as db_package
from financial_dashboard.db.models import (
    Account,
    AuditInteraction,
    Card,
    Category,
    Setting,
    TelegramConversation,
    TelegramOutboundDelivery,
    Transaction,
)
from financial_dashboard.services import screenshot_transactions, telegram
from financial_dashboard.services import settings as settings_service
from financial_dashboard.services import transaction_attachments
from financial_dashboard.services.assistant.contracts import (
    ScreenshotTransaction,
    UpiParty,
)
from financial_dashboard.services.assistant.message_context import resolve_reply
from financial_dashboard.services.assistant.mutations import MutationRejected
from financial_dashboard.services.assistant.orchestrator import (
    _process_screenshot_interaction,
    _process_text_interaction,
    run_pending_confirmation,
)
from financial_dashboard.services.categorization import openai_provider
from financial_dashboard.services.categorization.engine import categorize_one
from financial_dashboard.services.statements import bank as bank_statements
from financial_dashboard.services.statements import cc as cc_statements
from financial_dashboard.services.txn_merge import find_match, merge_transaction
from tests.conftest import new_test_engine

pytestmark = pytest.mark.anyio

CHAT = 77
UTR = "123456789012"
NEFT_UTR = "N123456789012345"
PNG = b"\x89PNG\r\n\x1a\nsynthetic"
REAL_DISPATCH = telegram.dispatch_saved_delivery


class Shot(NamedTuple):
    maker: async_sessionmaker[AsyncSession]
    root: Path
    vision_calls: list[dict[str, str | bytes]]


class Asked(NamedTuple):
    conversation_id: int
    text: str
    buttons: list[str]


def _read(**fields: str | Decimal | datetime.datetime | None) -> ScreenshotTransaction:
    base: dict[str, str | Decimal | datetime.datetime | None] = {
        "status": "success",
        "direction": "debit",
        "amount": Decimal("250.00"),
        "counterparty": "Test Merchant",
        "vpa": "merchant@testbank",
        "utr": UTR,
        "occurred_at": datetime.datetime(2026, 10, 20, 14, 5),
        "app": "gpay",
        "account_hint": "SBI 4321",
    }
    return ScreenshotTransaction.model_validate(base | fields)


@pytest.fixture
async def shot(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> AsyncIterator[Shot]:
    """Two SBI accounts, Telegram on, and a vision call that records its input."""
    engine, holder = new_test_engine()
    maker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    for module in (
        db_package,
        telegram,
        screenshot_transactions,
        bank_statements,
        cc_statements,
    ):
        monkeypatch.setattr(module, "async_session", maker)
    monkeypatch.setattr(
        "financial_dashboard.config.settings.transaction_attachment_root",
        str(tmp_path),
    )
    settings_service._cache.update(
        {
            "telegram.enabled": "true",
            "telegram.bot_token": "token",
            "telegram.chat_id": str(CHAT),
            "telegram.assistant_enabled": "true",
        }
    )
    async with maker() as s:
        s.add_all(
            [
                Setting(key="telegram.chat_id", value=str(CHAT)),
                Category(slug="self_transfer", active=True),
                Account(
                    id=1,
                    bank="sbi",
                    label="SBI savings",
                    type="bank_account",
                    account_number="XXXXXX4321",
                ),
                Account(
                    id=2,
                    bank="sbi",
                    label="SBI other",
                    type="bank_account",
                    account_number="XXXXXX9999",
                ),
            ]
        )
        await s.commit()

    async def no_dispatch(delivery_id: int) -> bool:
        return True

    monkeypatch.setattr(telegram, "dispatch_saved_delivery", no_dispatch)
    yield Shot(maker, tmp_path, [])
    await engine.dispose()
    holder.close()


async def _send(
    shot: Shot,
    monkeypatch: pytest.MonkeyPatch,
    read: ScreenshotTransaction,
    caption: str | None = None,
) -> Asked:
    """Send one screenshot through the bot and return the question it asks."""

    async def fake_download(
        url: str, *, transaction_id: int, declared_size: int | None
    ) -> transaction_attachments.StoredAttachment:
        path = shot.root / "shot.png"
        path.write_bytes(PNG)
        return transaction_attachments.StoredAttachment("shot.png", path, "image/png")

    async def fake_vision(
        *,
        image: bytes,
        media_type: str,
        api_key: str,
        model: str,
        base_url: str,
        notes: Sequence[str] = (),
        current: ScreenshotTransaction | None = None,
    ) -> ScreenshotTransaction:
        shot.vision_calls.append({"image": image, "model": model, "notes": notes})
        return current or read

    async def get_file(file_id: str) -> SimpleNamespace:
        return SimpleNamespace(file_path="https://api.telegram.org/file/botT/p")

    monkeypatch.setattr(transaction_attachments, "download_attachment", fake_download)
    monkeypatch.setattr(openai_provider, "read_screenshot", fake_vision)
    async with shot.maker() as s:
        conversation = TelegramConversation(
            chat_id=CHAT,
            started_by="screenshot",
            status="active",
            expires_at=datetime.datetime.now(datetime.UTC)
            + datetime.timedelta(hours=1),
        )
        s.add(conversation)
        await s.flush()
        interaction = AuditInteraction(
            inbound_chat_id=CHAT,
            trigger="screenshot",
            status="processing",
            worker_token="worker",
            conversation_id=conversation.id,
        )
        s.add(interaction)
        await s.commit()
    await _process_screenshot_interaction(
        bot=SimpleNamespace(get_file=get_file),
        interaction_id=interaction.id,
        worker_token="worker",
        conversation_id=conversation.id,
        recipient_chat_id=CHAT,
        file_id="file-id",
        declared_size=len(PNG),
        caption=caption,
    )
    return await _asked(shot, conversation.id, interaction.id)


async def _asked(shot: Shot, conversation_id: int, interaction_id: int) -> Asked:
    async with shot.maker() as s:
        delivery = await s.scalar(
            select(TelegramOutboundDelivery).where(
                TelegramOutboundDelivery.interaction_id == interaction_id
            )
        )
    assert delivery is not None
    rows = json.loads(delivery.reply_markup_json or "[]")
    return Asked(
        conversation_id, delivery.text, [b["text"] for row in rows for b in row]
    )


async def _yes(shot: Shot, conversation_id: int) -> str:
    async with shot.maker() as s:
        conversation = await s.get(TelegramConversation, conversation_id)
        assert conversation is not None
        result = await run_pending_confirmation(
            s,
            conversation_id=conversation_id,
            state_hash=conversation.pending_confirmation_state_hash or "",
            user_message="yes",
            replied_to_interaction_id=(
                conversation.pending_confirmation_source_interaction_id or 0
            ),
            authorized_chat_id=CHAT,
        )
        await s.commit()
    assert isinstance(result, str)
    return result


async def _reply(shot: Shot, conversation_id: int, text: str) -> Asked:
    """Reply to the pending screenshot question and return the next question."""
    async with shot.maker() as s:
        conversation = await s.get(TelegramConversation, conversation_id)
        assert conversation is not None
        source = conversation.pending_confirmation_source_interaction_id
        reply = AuditInteraction(
            inbound_chat_id=CHAT,
            trigger="reply",
            status="processing",
            worker_token="reply-worker",
            conversation_id=conversation_id,
        )
        s.add(reply)
        await s.commit()
    await _process_text_interaction(
        interaction_id=reply.id,
        worker_token="reply-worker",
        conversation_id=conversation_id,
        transaction_id=None,
        user_text=text,
        replied_to_interaction_id=source,
        recipient_chat_id=CHAT,
    )
    return await _asked(shot, conversation_id, reply.id)


async def _rows(shot: Shot) -> list[Transaction]:
    async with shot.maker() as s:
        return list(
            (await s.scalars(select(Transaction).order_by(Transaction.id))).all()
        )


async def test_failed_screenshot_is_refused(
    shot: Shot, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = await _send(shot, monkeypatch, _read(status="failed"))

    assert shot.vision_calls == [{"image": PNG, "model": "gpt-6-luna", "notes": []}]
    assert "failed payment" in asked.text
    assert "saved nothing" in asked.text
    assert asked.buttons == []
    assert not (shot.root / "shot.png").exists()
    assert await _rows(shot) == []

    pending = await _send(shot, monkeypatch, _read(status="pending"))
    assert "pending payment" in pending.text
    assert "saved nothing" in pending.text
    assert pending.buttons == []
    assert await _rows(shot) == []

    async def reads_failed(
        *,
        image: bytes,
        media_type: str,
        api_key: str,
        model: str,
        base_url: str,
        notes: Sequence[str] = (),
        current: ScreenshotTransaction | None = None,
    ) -> ScreenshotTransaction:
        assert current is not None
        return current.model_copy(update={"status": "failed"})

    # A reply that shows the payment failed drops the earlier Save question.
    ready = await _send(shot, monkeypatch, _read())
    assert "Save this as a provisional transaction?" in ready.text
    monkeypatch.setattr(openai_provider, "read_screenshot", reads_failed)
    refused = await _reply(shot, ready.conversation_id, "this one failed")
    assert "failed payment" in refused.text
    async with shot.maker() as s:
        conversation = await s.get(TelegramConversation, ready.conversation_id)
    assert conversation is not None
    assert conversation.pending_confirmation_json is None
    assert await _rows(shot) == []

    async def raise_empty_value_error(
        *,
        image: bytes,
        media_type: str,
        api_key: str,
        model: str,
        base_url: str,
        notes: Sequence[str] = (),
        current: ScreenshotTransaction | None = None,
    ) -> ScreenshotTransaction:
        raise ValueError(
            "https://api.telegram.org/file/botSECRET_BOT_TOKEN/photos/1.jpg"
        )

    monkeypatch.setattr(openai_provider, "read_screenshot", raise_empty_value_error)
    async with shot.maker() as s:
        interaction = AuditInteraction(
            inbound_chat_id=CHAT,
            trigger="screenshot",
            status="processing",
            worker_token="worker-err",
            conversation_id=asked.conversation_id,
        )
        s.add(interaction)
        await s.commit()

    async def get_file(file_id: str) -> SimpleNamespace:
        return SimpleNamespace(file_path="https://api.telegram.org/file/botT/p")

    await _process_screenshot_interaction(
        bot=SimpleNamespace(get_file=get_file),
        interaction_id=interaction.id,
        worker_token="worker-err",
        conversation_id=asked.conversation_id,
        recipient_chat_id=CHAT,
        file_id="file-id",
        declared_size=len(PNG),
        caption=None,
    )
    async with shot.maker() as s:
        stored_interaction = await s.get(AuditInteraction, interaction.id)
    assert stored_interaction is not None
    assert stored_interaction.error_code == "screenshot_unreadable"
    assert stored_interaction.model == "gpt-6-luna"
    assert stored_interaction.error_detail is not None
    assert "Traceback" in stored_interaction.error_detail
    assert "ValueError" in stored_interaction.error_detail
    assert "bot[REDACTED]" in stored_interaction.error_detail
    assert "SECRET_BOT_TOKEN" not in stored_interaction.error_detail


def _card_read(**fields: str | Decimal | None) -> ScreenshotTransaction:
    """Build one card notification read, with synthetic values."""
    base: dict[str, str | Decimal | None] = {
        "status": "reversed",
        "direction": "debit",
        "channel": "card",
        "app": "other",
        "amount": Decimal("100.00"),
        "counterparty": "Example Merchant",
        "vpa": None,
        "utr": "",
        "account_hint": "OneCard · Groceries",
    }
    return _read(**(base | fields))


async def test_card_reversal_screenshot_saves_refund_and_merges_with_alert(
    shot: Shot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies that a card refund screenshot saves a refund row and merges its alert.

    Without this path, a card refund has no row. The row must name the card
    account, carry the refund category, and enrich with the later alert. The
    same refund on the card statement must confirm the row, not duplicate it.
    """
    async with shot.maker() as s:
        s.add(Account(id=3, bank="OneCard", label="OneCard CC", type="credit_card"))
        s.add(Card(id=1, account_id=3, card_mask="XX9999", is_primary=True))
        await s.commit()

    # A card spend or bill payment has its own alert, so only a refund saves.
    spend = await _send(shot, monkeypatch, _card_read(status="success"))
    assert "not a refund" in spend.text
    assert spend.buttons == []

    asked = await _send(shot, monkeypatch, _card_read())

    assert asked.text.startswith("Card refund: ₹100.00 from")
    assert "UTR" not in asked.text
    assert asked.buttons == ["Yes", "Skip"]
    assert (await _yes(shot, asked.conversation_id)).startswith("Saved #")
    [row] = await _rows(shot)
    assert (
        row.account_id,
        row.account_mask,
        row.card_id,
        row.card_mask,
        row.bank,
        row.direction,
        row.channel,
        row.email_type,
        row.category,
        row.category_method,
        row.category_confidence,
        row.source,
        row.reference_number,
    ) == (
        3,
        None,
        1,
        "XX9999",
        "onecard",
        "credit",
        "card",
        "card_refund_screenshot",
        None,
        None,
        None,
        "screenshot",
        None,
    )

    # The rule pass names a refund screenshot before any model call.
    async with shot.maker() as s:
        txn = await s.get(Transaction, row.id)
        assert await categorize_one(s, txn, use_llm=False) == "rule"
        await s.commit()
    [row] = await _rows(shot)
    assert (row.category, row.category_method) == ("refund", "rule")

    # The same screenshot again offers the stored row, not a second row.
    again = await _send(shot, monkeypatch, _card_read())
    assert f"may already be recorded as #{row.id}" in again.text
    assert len(await _rows(shot)) == 1

    # The alert for the same refund enriches the screenshot row.
    async with shot.maker() as s:
        outcome, matched, _ = await merge_transaction(s, "sms", _alert("100.00"))
        # Another amount is another refund, so it becomes a new row.
        other, _, _ = await merge_transaction(s, "email", _alert("200.00"))
        repeat, _, _ = await merge_transaction(s, "sms", _alert("100.00"))
        await s.commit()
    assert (outcome, matched.id if matched else None) == ("enriched", row.id)
    assert matched is not None and matched.source == "screenshot+sms"
    assert other == "created"
    assert repeat == "enriched"
    assert len(await _rows(shot)) == 2

    statement = SimpleNamespace(
        bank="onecard",
        transactions=[],
        payments_refunds=[
            CcTransaction(
                date="20/10/2026",
                narration="EXAMPLE MERCHANT REFUND",
                amount="100.00",
                card_number="XX9999",
                person=None,
                transaction_type="credit",
            )
        ],
        payments_refunds_total="100.00",
        card_summaries=[],
        possible_adjustment_pairs=[],
        overall_total="0.00",
        overall_reward_points="0",
    )
    async with shot.maker() as s:
        masks = await cc_statements.load_account_card_masks(s, 3)
    recon = cc_statements.reconcile_statement(statement, await _rows(shot), 3, masks)
    # A line that could be one of several rows confirms none of them.
    [entry] = recon["matched"]
    await cc_statements.enrich_matched_transactions(
        {"matched": [entry | {"candidate_count": 2}]}
    )
    assert (await _rows(shot))[0].source == "screenshot+sms"
    await cc_statements.enrich_matched_transactions(recon)
    assert [entry["db_txn_id"] for entry in recon["matched"]] == [row.id]
    assert recon["missing"] == []
    stored, _ = await _rows(shot)
    assert stored.source == "screenshot+sms+cc_statement"

    # A bank account credit of the same amount is not the card refund.
    async with shot.maker() as s:
        savings = await find_match(
            s, _alert("100.00") | {"account_mask": "XX1234"}, "sms"
        )
    assert savings.action == "insert"

    # A row with no stored card takes only an alert that names no card.
    async with shot.maker() as s:
        bare = await s.get(Transaction, row.id)
        assert bare is not None
        bare.card_mask = None
        await s.flush()
        debit_card = await find_match(
            s, _alert("100.00") | {"card_mask": "XX5555"}, "sms"
        )
        await s.rollback()
    assert debit_card.action == "insert"

    # An alert on another card is another refund, even on the same account.
    async with shot.maker() as s:
        wrong_card, _, _ = await merge_transaction(
            s, "sms", _alert("100.00") | {"card_mask": "XX1111"}
        )
        await s.commit()
    assert wrong_card == "created"


async def test_card_hint_without_digits_asks_for_the_card_when_ambiguous(
    shot: Shot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies that an ambiguous card hint asks for the card and saves nothing.

    Without the guard, a refund can land on the wrong card account.
    """
    async with shot.maker() as s:
        s.add_all(
            [
                Account(id=3, bank="onecard", label="OneCard A", type="credit_card"),
                Account(id=4, bank="onecard", label="OneCard B", type="credit_card"),
                Card(id=1, account_id=3, card_mask="XX9999", is_primary=True),
                Card(id=2, account_id=4, card_mask="XX8888", is_primary=True),
            ]
        )
        await s.commit()

    asked = await _send(shot, monkeypatch, _card_read(account_hint="OneCard"))

    assert "Missing or not valid: card" in asked.text
    assert "Which card: OneCard A 9999, OneCard B 8888?" in asked.text
    assert 'for example "card 1234, amount 100"' in asked.text
    assert asked.buttons == ["Skip"]
    with pytest.raises(MutationRejected):
        await _yes(shot, asked.conversation_id)
    assert await _rows(shot) == []

    # Replying with the card last 4 resolves the card and lets Yes save.
    proposed = await _reply(shot, asked.conversation_id, "card 9999")
    assert "Save this as a provisional transaction?" in proposed.text
    assert (await _yes(shot, asked.conversation_id)).startswith("Saved #")
    [saved] = await _rows(shot)
    assert (saved.account_id, saved.card_id) == (3, 1)


@pytest.mark.parametrize("amount", [Decimal("0.001"), Decimal("1e30")])
async def test_missing_fields_ask_and_a_reply_fills_them_before_yes_saves(
    shot: Shot, monkeypatch: pytest.MonkeyPatch, amount: Decimal
) -> None:
    asked = await _send(
        shot,
        monkeypatch,
        _read(amount=amount, utr="12345678901", account_hint="SBI 4321XXXX"),
    )

    # An amount below one paisa, or too large to store, is not valid.
    assert "amount, UTR (12 digits), account (last 4 digits or bank)" in asked.text
    assert asked.buttons == ["Skip"]
    with pytest.raises(MutationRejected):
        await _yes(shot, asked.conversation_id)

    # A name over the length limit, a negative amount and an amount below one
    # paisa are dropped. A comma inside an amount groups its digits.
    proposed = await _reply(
        shot,
        asked.conversation_id,
        f"utr {UTR}, account 4321, amount is Rs. 1,250.00., amount -950, it was ₹950.001, "
        "it was ₹1,250.001, "
        f"name {'x' * 250}",
    )
    assert "Save this as a provisional transaction?" in proposed.text
    assert proposed.buttons == ["Yes", "Skip"]

    assert (await _yes(shot, asked.conversation_id)).startswith("Saved #")
    [row] = await _rows(shot)
    assert (
        row.account_id,
        row.account_mask,
        row.bank,
        row.source,
        row.email_type,
        row.channel,
        row.direction,
        row.amount,
        row.reference_number,
        row.counterparty,
        row.raw_description,
        row.transaction_date,
        row.transaction_time,
        row.attachment_path,
    ) == (
        1,
        "XX4321",
        "sbi",
        "screenshot",
        "upi_screenshot",
        "upi",
        "debit",
        Decimal("1250.00"),
        UTR,
        "Test Merchant",
        "merchant@testbank",
        datetime.date(2026, 10, 20),
        datetime.time(14, 5),
        "shot.png",
    )
    assert (shot.root / "shot.png").read_bytes() == PNG


async def test_payee_receipt_saves_a_credit_on_the_named_bank(
    shot: Shot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies that a receipt paid to the owner saves a credit on the named bank.

    Without the From and To blocks, a receipt paid to the owner reads as a
    payment the owner made.
    """
    real_read_screenshot = openai_provider.read_screenshot
    settings_service._cache["categorization.self_identifiers"] = (
        "JANE DOE, jane@testyes"
    )
    paid_at = (
        datetime.datetime.now(screenshot_transactions.IST) - datetime.timedelta(days=1)
    ).replace(hour=18, minute=16, second=0, microsecond=0, tzinfo=None)
    receipt = _read(
        direction="debit",
        amount=Decimal("1234.00"),
        counterparty="JANE DOE",
        vpa="jane@testyes",
        utr=None,
        occurred_at=paid_at,
        app="supermoney",
        account_hint=None,
        payer=UpiParty(name="ALEX SMITH", vpa="test0000@upi", bank_text=None),
        payee=UpiParty(
            name="JANE DOE", vpa="jane@testyes", bank_text="State Bank of India"
        ),
    )

    # With two active SBI accounts, a bank name alone is ambiguous.
    ambiguous = await _send(shot, monkeypatch, receipt)
    assert "received ₹1,234.00 from ALEX SMITH (test0000@upi)" in ambiguous.text
    assert "UTR (12 digits), account (last 4 digits or bank)" in ambiguous.text
    assert "Which account: SBI savings 4321, SBI other 9999?" in ambiguous.text

    # Any identifier marks its side: a name word, or a handle in the VPA.
    assert screenshot_transactions.orient_read(receipt, ("DOE",)).direction == "credit"
    handle_only = receipt.model_copy(
        update={"payee": UpiParty(vpa="janedoe408@testyes")}
    )
    assert (
        screenshot_transactions.orient_read(handle_only, ("Jane Doe",)).direction
        == "credit"
    )
    owner = ("JANE DOE", "jane@testyes")
    # A refund to the owner stays a credit, and shown last 4 digits stay.
    refund = receipt.model_copy(
        update={"status": "reversed", "payer": receipt.payee, "payee": receipt.payer}
    )
    assert screenshot_transactions.orient_read(refund, owner).direction == "credit"
    with_last4 = receipt.model_copy(update={"account_hint": "SBI 4321"})
    oriented = screenshot_transactions.orient_read(with_last4, owner)
    assert oriented.account_hint == "SBI 4321"
    sender_digits = with_last4.model_copy(
        update={"payer": UpiParty(name="ALEX SMITH", bank_text="HDFC 4321")}
    )
    assert screenshot_transactions.orient_read(sender_digits, owner).account_hint == (
        "State Bank of India"
    )
    # A sender's bank never names the owner's account, and a partial block
    # keeps the name already read.
    sender_bank = receipt.model_copy(
        update={
            "account_hint": "HDFC",
            "counterparty": "ALEX SMITH",
            "payer": UpiParty(bank_text="HDFC"),
            "payee": UpiParty(name="JANE DOE", vpa="jane@testyes"),
        }
    )
    oriented = screenshot_transactions.orient_read(sender_bank, owner)
    assert (oriented.account_hint, oriented.counterparty) == (None, "ALEX SMITH")
    masked = sender_bank.model_copy(
        update={
            "account_hint": "HDFC Bank",
            "payer": UpiParty(bank_text="HDFC XX1234"),
        }
    )
    assert screenshot_transactions.orient_read(masked, owner).account_hint is None
    # A free 12-digit number never replaces a valid UTR.
    kept = screenshot_transactions.apply_corrections(
        receipt.model_copy(update={"utr": UTR}), "my account number is 999999999999"
    )
    assert kept.utr == UTR
    typed = screenshot_transactions.apply_corrections(
        receipt, f"utr {UTR}; my account number is 999999999999"
    )
    assert typed.utr == UTR
    account_number = screenshot_transactions.apply_corrections(
        receipt, "my account number is 999999999999"
    )
    assert account_number.utr is None
    assert (
        screenshot_transactions.apply_corrections(receipt, f"UPI ref ID is {UTR}").utr
        == UTR
    )

    # With one active SBI account, "State Bank of India" resolves the account.
    async with shot.maker() as s:
        other = await s.get(Account, 2)
        assert other is not None
        other.active = False
        await s.commit()

    caption = "Sent you payment via UPI. Let me know when you get it"
    asked = await _send(shot, monkeypatch, receipt, caption)
    assert shot.vision_calls[-1]["notes"] == [caption]
    assert (
        "UPI screenshot (supermoney): received ₹1,234.00 from ALEX SMITH (test0000@upi)"
        in asked.text
    )
    assert f"{paid_at:%Y-%m-%d %H:%M} · SBI savings" in asked.text
    assert "Missing or not valid: UTR (12 digits)." in asked.text

    async def vision_down(
        *,
        image: bytes,
        media_type: str,
        api_key: str,
        model: str,
        base_url: str,
        notes: Sequence[str] = (),
        current: ScreenshotTransaction | None = None,
    ) -> ScreenshotTransaction:
        raise ValueError("vision model down")

    # When the model fails, the reply still gets the strict parser.
    monkeypatch.setattr(openai_provider, "read_screenshot", vision_down)
    unchanged = await _reply(shot, asked.conversation_id, "thanks")
    assert unchanged.text.startswith("I found no new value in your reply.\n")

    # A plain-language reply goes to the model with the image and current read.
    current = screenshot_transactions.orient_read(receipt, owner)
    answer = current.model_copy(
        update={"utr": UTR, "counterparty": "ALEX S SMITH", "account_hint": "HDFC"}
    ).model_dump_json()
    create = AsyncMock(
        return_value=MagicMock(choices=[MagicMock(message=MagicMock(content=answer))])
    )
    client = MagicMock()
    client.chat.completions.create = create
    monkeypatch.setattr(openai_provider, "read_screenshot", real_read_screenshot)
    monkeypatch.setattr(openai_provider, "AsyncOpenAI", MagicMock(return_value=client))
    note = "The UPI ref ID is printed below. The sender is ALEX S SMITH."
    proposed = await _reply(shot, asked.conversation_id, note)
    [first, *earlier, previous, reply] = create.call_args.kwargs["messages"]
    [_, image] = first["content"]
    assert earlier == [
        {"role": "user", "content": caption},
        {"role": "user", "content": "thanks"},
    ]
    assert previous == {"role": "assistant", "content": current.model_dump_json()}
    assert reply == {"role": "user", "content": note}
    assert image["image_url"]["url"] == (
        f"data:image/png;base64,{base64.b64encode(PNG).decode()}"
    )
    assert "Save this as a provisional transaction?" in proposed.text
    assert "from ALEX S SMITH" in proposed.text

    # A reread that shows the owner on both blocks is a self transfer. The
    # direction of the read holds, and the owner is not asked.
    both = current.model_copy(
        update={"utr": UTR, "payer": UpiParty(name="JANE DOE", vpa="test0000@upi")}
    )
    create.return_value.choices[0].message.content = both.model_dump_json()
    own = await _reply(shot, asked.conversation_id, "ok")
    assert "received ₹1,234.00 from" in own.text
    assert "Did you receive or pay this?" not in own.text
    assert "Save this as a provisional transaction?" in own.text

    # A phone in Bangkok shows a time that is still to come in India. The read
    # takes the current time, so the owner can save it.
    now = datetime.datetime.now(screenshot_transactions.IST).replace(tzinfo=None)
    abroad = both.model_copy(
        update={"occurred_at": now + datetime.timedelta(minutes=90)}
    )
    create.return_value.choices[0].message.content = abroad.model_dump_json()
    ahead = await _reply(shot, asked.conversation_id, "ok")
    assert "Missing or not valid" not in ahead.text
    assert "Save this as a provisional transaction?" in ahead.text

    # A reread that flips the receipt back to the owner's payment is
    # oriented again by the receipt blocks.
    flipped = receipt.model_copy(update={"utr": UTR, "account_hint": "SBI savings"})
    create.return_value.choices[0].message.content = flipped.model_dump_json()
    proposed = await _reply(shot, asked.conversation_id, "ok")
    assert "received ₹1,234.00 from ALEX SMITH (test0000@upi)" in proposed.text
    assert (await _yes(shot, asked.conversation_id)).startswith("Saved #")
    [row] = await _rows(shot)
    assert (
        row.account_id,
        row.direction,
        row.amount,
        row.reference_number,
        row.counterparty,
        row.raw_description,
        row.transaction_date,
        row.transaction_time,
        row.category,
    ) == (
        1,
        "credit",
        Decimal("1234.00"),
        UTR,
        "ALEX SMITH",
        "test0000@upi",
        paid_at.date(),
        datetime.time(18, 16),
        None,
    )

    # When neither block is the owner, Yes waits for received or paid, and
    # the answer holds when a later reread says debit.
    settings_service._cache["categorization.self_identifiers"] = "CHRIS TEST"
    async with shot.maker() as s:
        s.add(
            Account(
                id=3,
                bank="hdfc",
                label="HDFC savings",
                type="bank_account",
                account_number="XXXXXX5555",
            )
        )
        await s.commit()
    second = receipt.model_copy(
        update={
            "utr": "210987654321",
            "amount": Decimal("777.00"),
            "account_hint": "HDFC Bank",
            "payer": UpiParty(
                name="ALEX SMITH", vpa="test0000@upi", bank_text="HDFC Bank"
            ),
            "payee": UpiParty(name="JANE DOE", vpa="jane@testyes"),
        }
    )
    unclear = await _send(shot, monkeypatch, second)
    assert 'Did you receive or pay this? Reply "received" or "paid".' in unclear.text
    assert "received or paid" in unclear.text.partition("Missing or not valid:")[2]

    async def reread(
        *,
        image: bytes,
        media_type: str,
        api_key: str,
        model: str,
        base_url: str,
        notes: Sequence[str] = (),
        current: ScreenshotTransaction | None = None,
    ) -> ScreenshotTransaction:
        assert current is not None
        blocks = {"payer": second.payer, "payee": second.payee}
        match notes[-1]:
            case "utr 210987654321":
                return current.model_copy(
                    update={
                        "payer": None,
                        "payee": None,
                        "counterparty": None,
                        "vpa": None,
                    }
                )
            case "name Paid Ventures":
                return current.model_copy(
                    update=blocks | {"direction": "debit", "account_hint": "HDFC Bank"}
                )
            case _:
                return current.model_copy(update=blocks)

    monkeypatch.setattr(openai_provider, "read_screenshot", reread)
    with pytest.raises(MutationRejected, match="received or paid"):
        await _yes(shot, unclear.conversation_id)
    assert len(await _rows(shot)) == 1
    # A reread without the blocks does not settle the open question, and the
    # name it drops stays.
    still = await _reply(shot, unclear.conversation_id, "utr 210987654321")
    assert "Did you receive or pay this?" in still.text
    assert "paid ₹777.00 to JANE DOE (jane@testyes)" in still.text
    answered = await _reply(shot, unclear.conversation_id, "received")
    assert "received ₹777.00 from ALEX SMITH (test0000@upi)" in answered.text
    # The owner's block shows no bank, so the sender's bank never stays.
    assert "account (last 4 digits or bank)" in answered.text
    answered = await _reply(shot, unclear.conversation_id, "account SBI 4321")
    # The answer takes the owner's bank, not the sender's. A later reread
    # keeps the answer and that bank, and a typed name still applies.
    again = await _reply(shot, unclear.conversation_id, "name Paid Ventures")
    assert "received ₹777.00 from Paid Ventures" in again.text
    assert (await _yes(shot, unclear.conversation_id)).startswith("Saved #")
    [new] = [r for r in await _rows(shot) if r.reference_number == "210987654321"]
    assert (new.direction, new.account_id, new.counterparty) == (
        "credit",
        1,
        "Paid Ventures",
    )

    # An open question also holds back attaching to a voided row.
    async with shot.maker() as s:
        voided = Transaction(
            bank="sbi",
            account_id=1,
            email_type="sbi_upi_alert",
            direction="debit",
            amount=Decimal("555.00"),
            transaction_date=paid_at.date(),
            reference_number="310987654321",
            voided=True,
        )
        s.add(voided)
        await s.commit()
    third = second.model_copy(
        update={"utr": "310987654321", "amount": Decimal("555.00")}
    )
    held = await _send(shot, monkeypatch, third)
    assert "Did you receive or pay this?" in held.text
    assert "Attach" not in held.text
    with pytest.raises(MutationRejected, match="received or paid"):
        await _yes(shot, held.conversation_id)
    async with shot.maker() as s:
        row = await s.get(Transaction, voided.id)
    assert row is not None
    assert (row.voided, row.attachment_path) == (True, None)
    # An answer that changes only the open question is a new value.
    paid = await _reply(shot, held.conversation_id, "paid")
    assert "I found no new value" not in paid.text
    assert f"This is recorded as #{voided.id}, which is voided." in paid.text
    # A "self transfer" reply keeps the direction of the read, so the
    # screenshot goes to the stored row.
    own = await _reply(shot, held.conversation_id, "Self transfer")
    assert "Did you receive or pay this?" not in own.text
    assert f"This is recorded as #{voided.id}, which is voided." in own.text
    await _yes(shot, held.conversation_id)
    async with shot.maker() as s:
        row = await s.get(Transaction, voided.id)
    assert row is not None
    assert (row.voided, row.attachment_path) == (False, "shot.png")

    # A self transfer whose debit leg is stored records the missing credit
    # leg on the account that the owner names, never on the debit's account.
    # A new read of the screen as a debit does not undo that.
    settings_service._cache["categorization.self_identifiers"] = "JANE DOE"
    async with shot.maker() as s:
        debit = Transaction(
            bank="hdfc",
            account_id=3,
            email_type="hdfc_upi_alert",
            direction="debit",
            amount=Decimal("600.00"),
            transaction_date=paid_at.date(),
            reference_number="410987654321",
            source="sms",
        )
        s.add(debit)
        await s.commit()
    own_screen = second.model_copy(
        update={
            "utr": "410987654321",
            "amount": Decimal("600.00"),
            "counterparty": "JANE DOE",
            "vpa": None,
            "account_hint": "HDFC 5555",
            "payer": UpiParty(name="JANE DOE", bank_text="HDFC"),
            "payee": UpiParty(name="JANE DOE"),
        }
    )
    leg = await _send(shot, monkeypatch, own_screen)
    assert "received ₹600.00 from JANE DOE" in leg.text
    assert (
        f"Self transfer: the debit is already #{debit.id}. I will record the "
        "credit. Which account received it?"
    ) in leg.text
    assert "account (last 4 digits or bank)" in leg.text
    assert "Attach" not in leg.text

    async def screen_again(
        *,
        image: bytes,
        media_type: str,
        api_key: str,
        model: str,
        base_url: str,
        notes: Sequence[str] = (),
        current: ScreenshotTransaction | None = None,
    ) -> ScreenshotTransaction:
        return own_screen

    monkeypatch.setattr(openai_provider, "read_screenshot", screen_again)
    # A reply that only contains a bank name does not name an account.
    card = await _reply(shot, leg.conversation_id, "SBI card")
    assert "Which account received it?" in card.text
    named = await _reply(shot, leg.conversation_id, "SBI Bank")
    assert "received ₹600.00 from JANE DOE" in named.text
    assert "Save this as a provisional transaction?" in named.text
    assert (await _yes(shot, leg.conversation_id)).startswith("Saved #")
    legs = [r for r in await _rows(shot) if r.reference_number == "410987654321"]
    assert [
        (r.id, r.account_id, r.direction, r.amount, r.attachment_path, r.category)
        for r in legs
    ] == [
        (debit.id, 3, "debit", Decimal("600.00"), None, None),
        (legs[1].id, 1, "credit", Decimal("600.00"), "shot.png", "self_transfer"),
    ]
    # With both legs stored, the same screenshot only attaches to its leg.
    both_legs = await _send(shot, monkeypatch, own_screen)
    assert f"This is already recorded as #{debit.id}." in both_legs.text

    # A UPI narration's IFSC names the receiving account, so the credit leg
    # needs no question. Its branch digits are not account digits.
    async with shot.maker() as s:
        s.add_all(
            [
                Account(
                    id=4,
                    bank="axis",
                    label="Axis savings",
                    type="bank_account",
                    account_number="XXXXXX1111",
                ),
                Transaction(
                    bank="hdfc",
                    account_id=3,
                    email_type="hdfc_upi_alert",
                    direction="debit",
                    amount=Decimal("700.00"),
                    transaction_date=paid_at.date(),
                    reference_number="510987654321",
                    source="sms",
                ),
            ]
        )
        await s.commit()
    coded = own_screen.model_copy(
        update={
            "utr": "510987654321",
            "amount": Decimal("700.00"),
            "payee": UpiParty(name="JANE DOE", bank_text="UTIB0004321"),
        }
    )
    known = await _send(shot, monkeypatch, coded)
    assert "I will record the credit on Axis savings." in known.text
    assert "Save this as a provisional transaction?" in known.text
    # A bare bank reply names the account only while the account is missing.
    kept = await _reply(shot, known.conversation_id, "SBI")
    assert "I will record the credit on Axis savings." in kept.text


@pytest.mark.parametrize(
    "case",
    [
        "same_utr",
        "voided_utr",
        "voided_since",
        "other_utr",
        "credit_leg",
        "other_side",
        "other_side_voided",
        "other_side_neft",
        "maybe_new",
        "maybe_moved",
        "maybe_no_utr",
        "card_bill",
        "card_bill_no_row",
        "corrupt",
    ],
)
async def test_duplicate_utr_offers_to_attach_instead(
    shot: Shot, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    async with shot.maker() as s:
        # The same account, amount and day, but another UTR: another payment.
        other = Transaction(
            bank="sbi",
            account_id=1,
            email_type="sbi_upi_alert",
            direction="debit",
            amount=Decimal("250.00"),
            reference_number="210987654321",
            transaction_date=datetime.date(2026, 10, 20),
            source="sms",
        )
        # The credit leg of a self-transfer carries the same UTR.
        existing = Transaction(
            bank="sbi",
            email_type="sbi_upi_alert",
            direction="credit"
            if case.startswith(("credit_leg", "other_side"))
            else "debit",
            amount=Decimal("250.00"),
            # A NEFT UTR matches whatever its letter case.
            reference_number=NEFT_UTR.lower() if case == "other_side_neft" else UTR,
            source="sms",
            voided=case in ("voided_utr", "other_side_voided"),
        )
        # A failed attempt the same day is voided; the guess skips it.
        failed = Transaction(
            bank="sbi",
            account_id=1,
            email_type="sbi_upi_alert",
            direction="debit",
            amount=Decimal("250.00"),
            transaction_date=datetime.date(2026, 10, 20),
            source="sms",
            voided=True,
        )
        # The same account, amount and day, and no UTR: maybe the same payment.
        maybe = Transaction(
            bank="sbi",
            account_id=1,
            email_type="sbi_upi_alert",
            direction="debit",
            amount=Decimal("250.00"),
            counterparty="TEST MERCHANT",
            transaction_date=datetime.date(2026, 10, 20),
            source="sms",
        )
        # A payment to the owner's card bill, from a friend's receipt.
        card_bill = Transaction(
            bank="idfc",
            account_id=5,
            card_id=5,
            email_type="idfc_cc_payment_received_alert",
            direction="credit",
            amount=Decimal("250.00"),
            transaction_date=datetime.date(2026, 10, 20),
            source="sms",
        )
        if case.startswith("card_bill"):
            s.add(Account(id=5, bank="idfc", label="IDFC CC", type="credit_card"))
            s.add(Card(id=5, account_id=5, card_mask="XX7777", is_primary=True))
            await s.flush()
        s.add_all(
            {
                "card_bill": [other, card_bill],
                "card_bill_no_row": [other],
                "other_utr": [other],
                "maybe_new": [other, failed, maybe],
                "maybe_moved": [other, failed, maybe],
                "maybe_no_utr": [other, failed, maybe],
            }.get(case, [other, existing])
        )
        await s.commit()

    asked = await _send(
        shot,
        monkeypatch,
        _read(utr=None)
        if case == "maybe_no_utr"
        else _read(direction="credit", account_hint="IDFC Bank 7777", utr=None)
        if case.startswith("card_bill")
        # The payer's receipt from an account the owner does not hold.
        else _read(
            account_hint="ICICI 1111", channel="neft", app="bank", utr=NEFT_UTR.lower()
        )
        if case == "other_side_neft"
        else _read(account_hint="ICICI 1111", channel="imps", app="bank")
        if case.startswith("other_side")
        else _read(),
    )

    if case.startswith("maybe"):
        assert f"may already be recorded as #{maybe.id}" in asked.text
        assert asked.buttons == [f"Attach to #{maybe.id}", "Skip"]
    if case == "maybe_no_utr":
        return
    if case == "card_bill_no_row":
        # A transfer saves no new row on a card.
        assert "account (last 4 digits or bank)" in asked.text
        assert asked.buttons == ["Skip"]
        return
    if case == "card_bill":
        assert f"may already be recorded as #{card_bill.id}" in asked.text
        assert await _yes(shot, asked.conversation_id) == (
            f"Attached the screenshot to #{card_bill.id}."
        )
        return
    if case == "corrupt":
        # A reply to a question whose stored action no longer parses still
        # gets an answer, and the action is gone.
        async with shot.maker() as s:
            conversation = await s.get(TelegramConversation, asked.conversation_id)
            assert conversation is not None
            conversation.pending_confirmation_json = (
                '{"action":{"kind":"screenshot_transaction"}}'
            )
            await s.commit()
        answered = await _reply(shot, asked.conversation_id, "new")
        assert "no longer valid" in answered.text
        async with shot.maker() as s:
            conversation = await s.get(TelegramConversation, asked.conversation_id)
            assert conversation is not None
            assert conversation.pending_confirmation_json is None
        return
    if case == "maybe_moved":
        # The row changes before the Yes, so it no longer matches.
        async with shot.maker() as s:
            row = await s.get(Transaction, maybe.id)
            assert row is not None
            row.amount = Decimal("260.00")
            await s.commit()
        with pytest.raises(MutationRejected, match="no longer matches"):
            await _yes(shot, asked.conversation_id)
        return
    if case == "maybe_new":
        asked = await _reply(shot, asked.conversation_id, "new")
        assert asked.buttons == ["Yes", "Skip"]
        assert (await _yes(shot, asked.conversation_id)).startswith("Saved #")
        assert len(await _rows(shot)) == 4
        return
    if case == "voided_since":
        # The row is voided after the question, so the old tap must not un-void it.
        async with shot.maker() as s:
            row = await s.get(Transaction, existing.id)
            assert row is not None
            row.voided = True
            await s.commit()
        with pytest.raises(MutationRejected, match="no longer matches"):
            await _yes(shot, asked.conversation_id)
        return
    if case.startswith("other_side"):
        # The read names the transfer mode, and a voided row says so, because
        # the attach un-voids it.
        mode = "NEFT" if case == "other_side_neft" else "IMPS"
        assert asked.text.startswith(f"{mode} screenshot (bank): paid ₹250.00")
        voided = case == "other_side_voided"
        assert (
            f"This is the other side of #{existing.id}, the credit on your account"
            + (
                ", which is voided. Attach the screenshot and un-void it?"
                if voided
                else ". Attach"
            )
        ) in asked.text
        assert asked.buttons == [f"Attach to #{existing.id}", "Skip"]
        assert await _yes(shot, asked.conversation_id) == (
            f"Attached the screenshot to #{existing.id}"
            + (" and un-voided it." if voided else ".")
        )
        stored = {
            row.id: (row.attachment_path, row.voided) for row in await _rows(shot)
        }
        assert stored == {other.id: (None, False), existing.id: ("shot.png", False)}
        return
    if case not in ("same_utr", "voided_utr"):
        assert "Save this as a provisional transaction?" in asked.text
        return

    # A voided row with the screenshot's UTR is the same payment, which the
    # success screenshot shows did go through.
    voided = case == "voided_utr"
    assert (
        f"recorded as #{existing.id}, which is voided"
        if voided
        else f"already recorded as #{existing.id}"
    ) in asked.text
    assert asked.buttons == [f"Attach to #{existing.id}", "Skip"]
    assert await _yes(shot, asked.conversation_id) == (
        f"Attached the screenshot to #{existing.id}"
        + (" and un-voided it." if voided else ".")
    )
    stored = {row.id: (row.attachment_path, row.voided) for row in await _rows(shot)}
    assert stored == {other.id: (None, False), existing.id: ("shot.png", False)}


@pytest.mark.parametrize(
    ("stored", "read_overrides", "transfer", "expected"),
    [
        pytest.param(
            {"reference_number": "N12345"},
            {},
            None,
            {
                "reference_number": NEFT_UTR,
                "counterparty": "Test Merchant",
                "raw_description": "merchant@testbank",
                "transaction_time": datetime.time(14, 5),
                "transaction_time_is_received_time": False,
                "channel": "neft",
                "category_method": "pending_llm",
            },
            id="enrich",
        ),
        pytest.param(
            {
                "reference_number": "456789012345",
                "counterparty": "Test Vendor",
                "raw_description": "Stored bank narration",
                "transaction_time_is_received_time": False,
                "channel": "neft",
            },
            {},
            None,
            {
                "reference_number": "456789012345",
                "counterparty": "Test Vendor",
                "raw_description": "Stored bank narration",
                "transaction_time": datetime.time(14, 6),
                "category_method": "llm",
            },
            id="keep-details",
        ),
        pytest.param(
            {},
            {"utr": "12AB", "occurred_at": datetime.datetime(2026, 10, 21, 0, 1)},
            None,
            {
                "reference_number": None,
                "transaction_date": datetime.date(2026, 10, 20),
                "transaction_time": datetime.time(14, 6),
                "transaction_time_is_received_time": True,
                "counterparty": "Test Merchant",
            },
            id="invalid-reference-and-cross-midnight",
        ),
        pytest.param(
            {},
            {},
            "pair",
            {"reference_number": NEFT_UTR, "category": "self_transfer"},
            id="self-transfer-pair",
        ),
        pytest.param(
            {
                "category": "shopping",
                "category_method": "manual",
                "counterparty": "My Saved Payee",
                "counterparty_source": "user_alias",
            },
            {},
            "confirm",
            {
                "category": "shopping",
                "category_method": "manual",
                "counterparty": "Test Merchant",
                "counterparty_source": "bank",
            },
            id="manual-category-and-saved-payee",
        ),
    ],
)
async def test_screenshot_attachment_enriches_existing_transaction(
    session: AsyncSession,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stored: dict[str, str | bool],
    read_overrides: dict[str, str | datetime.datetime],
    transfer: Literal["pair", "confirm"] | None,
    expected: dict[str, str | bool | datetime.date | datetime.time | None],
) -> None:
    """Check stored details and category after a duplicate screenshot attaches.

    Args:
        session: The test database session.
        tmp_path: The receipt directory.
        monkeypatch: The temporary receipt directory override.
        stored: Overrides for the details on the stored row.
        read_overrides: Overrides for the details on the receipt.
        transfer: The kind of self transfer to confirm, if any.
        expected: The details the row must hold after confirmation.

    Returns:
        None.
    """
    monkeypatch.setattr(
        "financial_dashboard.config.settings.transaction_attachment_root", str(tmp_path)
    )
    (tmp_path / "receipt.png").write_bytes(PNG)
    session.add_all(
        [
            Account(id=1, bank="sbi", label="Test savings", type="bank_account"),
            Category(slug="self_transfer", active=True),
        ]
    )
    details = {
        "counterparty": "BIL*NEFT*IN12",
        "transaction_time_is_received_time": True,
        "category": "unknown",
        "category_method": "llm",
    }
    row = Transaction(
        account_id=1,
        bank="sbi",
        source="sms+email",
        email_type="test_neft_alert",
        direction="debit",
        amount=Decimal("250.00"),
        transaction_date=datetime.date(2026, 10, 20),
        transaction_time=datetime.time(14, 6),
        **(details | stored),
    )
    session.add(row)
    await session.commit()

    read = _read(
        account_hint="SBI",
        channel="neft",
        app="bank",
        **({"utr": NEFT_UTR} | read_overrides),
    )
    review = await screenshot_transactions.review_screenshot(
        session,
        read,
        attachment_path="receipt.png",
        media_type="image/png",
        not_duplicates=[],
        notes=[],
        direction_settled=True,
        self_transfer=transfer is not None,
    )
    assert review.action is not None
    opposite = None
    if transfer == "pair":
        # The credit alert arrives after the owner receives the attach prompt.
        session.add(
            Account(id=2, bank="hdfc", label="Test current", type="bank_account")
        )
        opposite = Transaction(
            account_id=2,
            bank="hdfc",
            source="sms",
            email_type="test_neft_alert",
            direction="credit",
            amount=Decimal("250.00"),
            transaction_date=datetime.date(2026, 10, 20),
            reference_number=NEFT_UTR,
        )
        session.add(opposite)
        await session.commit()

    assert (
        await screenshot_transactions.save_screenshot_transaction(
            session, review.action, interaction_id=None
        )
        == f"Attached the screenshot to #{row.id}."
    )
    await session.commit()
    await session.refresh(row)

    assert row.attachment_path == "receipt.png"
    assert {field: getattr(row, field) for field in expected} == expected
    if opposite is not None:
        await session.refresh(opposite)
        assert opposite.category == "self_transfer"


def _alert(amount: str) -> dict:
    """Build one OneCard refund alert for the merge checks."""
    return {
        "bank": "onecard",
        "email_type": "onecard_cc_refund",
        "direction": "credit",
        "amount": Decimal(amount),
        "currency": "INR",
        "transaction_date": datetime.date(2026, 10, 20),
        "transaction_time": datetime.time(14, 6),
        "counterparty": None,
        "channel": "card",
    }


def _screenshot_row() -> Transaction:
    return Transaction(
        bank="sbi",
        account_id=1,
        source="screenshot",
        email_type="upi_screenshot",
        channel="upi",
        direction="debit",
        amount=Decimal("250.00"),
        currency="INR",
        reference_number=UTR,
        counterparty="Test Merchant",
        transaction_date=datetime.date(2026, 10, 20),
        transaction_time=datetime.time(14, 5),
    )


# A NEFT UTR has another form than the 12-digit UPI reference.
@pytest.mark.parametrize(
    ("ref", "other_ref"),
    [(UTR, "210987654321"), (NEFT_UTR, "N543210987654321")],
    ids=["upi", "neft"],
)
async def test_alert_with_the_same_utr_enriches_the_screenshot_row(
    shot: Shot, ref: str, other_ref: str
) -> None:
    async with shot.maker() as s:
        row = _screenshot_row()
        row.reference_number = ref
        s.add(row)
        await s.flush()
        # An alert a minute later with another UTR is another payment.
        other, _, _ = await merge_transaction(
            s,
            "sms",
            {
                "bank": "sbi",
                "email_type": "sbi_upi_alert",
                "direction": "debit",
                "amount": Decimal("250.00"),
                "currency": "INR",
                "reference_number": other_ref,
                "transaction_date": datetime.date(2026, 10, 20),
                "transaction_time": datetime.time(14, 6),
                "counterparty": None,
                "balance": Decimal("750.00"),
                "channel": "upi",
            },
        )
        outcome, row, _ = await merge_transaction(
            s,
            "sms",
            {
                "bank": "sbi",
                "email_type": "sbi_upi_alert",
                "direction": "debit",
                "amount": Decimal("250.00"),
                "currency": "INR",
                "reference_number": ref,
                "transaction_date": datetime.date(2026, 10, 20),
                "transaction_time": datetime.time(14, 6),
                "counterparty": None,
                "balance": Decimal("1000.00"),
                "channel": "upi",
            },
        )
        # The email copy of the same alert keeps the screenshot source.
        await merge_transaction(
            s,
            "email",
            {
                "bank": "sbi",
                "email_type": "sbi_upi_alert",
                "direction": "debit",
                "amount": Decimal("250.00"),
                "currency": "INR",
                "reference_number": ref,
                "transaction_date": datetime.date(2026, 10, 20),
                "transaction_time": datetime.time(14, 6),
                "counterparty": None,
                "channel": "upi",
            },
        )
        await s.commit()

    assert (other, outcome) == ("created", "enriched")
    stored, _ = await _rows(shot)
    assert (stored.id, stored.source, stored.balance) == (
        row.id if row else None,
        "screenshot+sms+email",
        Decimal("1000.00"),
    )


@pytest.mark.parametrize("utr", [UTR, "210987654321"])
async def test_statement_line_with_the_utr_confirms_the_screenshot_row(
    shot: Shot, utr: str
) -> None:
    async with shot.maker() as s:
        s.add(_screenshot_row())
        await s.commit()
    # A line the same day to the same payee with another UTR is another payment.
    statement = ParsedBankStatement(
        file="synthetic.pdf",
        bank="sbi",
        transactions=[
            BankTransaction(
                date="21/10/2026" if utr == UTR else "20/10/2026",
                narration=f"UPI/DR/{utr}/TEST MERCHANT",
                amount="250.00",
                transaction_type="debit",
                reference_number=utr,
                channel="upi",
            )
        ],
    )

    recon = bank_statements.reconcile_bank_statement(statement, await _rows(shot), 1)
    await bank_statements.enrich_matched_transactions(recon)
    if utr != UTR:
        assert recon["matched"] == []
        assert [row.source for row in await _rows(shot)] == ["screenshot"]
        return

    assert [entry["db_txn_id"] for entry in recon["matched"]] == [1]
    assert recon["missing"] == []
    [stored] = await _rows(shot)
    assert stored.source == "screenshot+bank_statement"


async def test_flag_sweep_asks_once_and_a_reply_targets_the_row(
    shot: Shot, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list[str] = []

    async def fake_send(
        app: object, *, chat_id: int, text: str, **_: object
    ) -> SimpleNamespace:
        sent.append(text)
        return SimpleNamespace(message_id=500 + len(sent))

    monkeypatch.setattr(telegram, "tg_app", object())
    monkeypatch.setattr(telegram, "_send_with_retry", fake_send)
    monkeypatch.setattr(telegram, "dispatch_saved_delivery", REAL_DISPATCH)
    today = datetime.date.today()
    async with shot.maker() as s:
        old = _screenshot_row()
        old.transaction_date = today - datetime.timedelta(days=61)
        recent = _screenshot_row()
        recent.reference_number = "210987654321"
        recent.transaction_date = today - datetime.timedelta(days=30)
        s.add_all([old, recent])
        await s.commit()

    assert await screenshot_transactions.run_screenshot_flag_sweep() == 1
    assert await screenshot_transactions.run_screenshot_flag_sweep() == 0
    assert len(sent) == 1 and sent[0].startswith(f"#{old.id} ₹250.00 to Test Merchant")

    assert "What happened? Reply to this message.\n\nRef: " in sent[0]
    async with shot.maker() as s:
        delivery = await s.scalar(select(TelegramOutboundDelivery))
        context = await resolve_reply(s, chat_id=CHAT, message_id=501)
    assert delivery is not None and delivery.reply_markup_json is None
    assert context is not None and context.transaction_id == old.id
