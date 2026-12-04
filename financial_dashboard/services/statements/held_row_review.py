"""The owner's decision on each row that a statement held for review.

A statement that does not reconcile holds its new rows. The owner imports a
held row, ignores it, or undoes an ignore. An import creates the row as the
statement import does. An ignore is stored on the upload, so a later reparse
neither holds nor imports the row again.
"""

import json
from typing import Literal, NamedTuple

from sqlalchemy.ext.asyncio import AsyncSession

from financial_dashboard.db import (
    Account,
    BankStatementUpload,
    StatementUpload,
    Transaction,
)
from financial_dashboard.exceptions import ConflictException, NotFoundException
from financial_dashboard.services.linker import LinkContext, build_link_context
from financial_dashboard.services.reminders import track_or_resync_payment
from financial_dashboard.services.statement_settlement import ask_about_held_rows
from financial_dashboard.services.snapshots import emit_bank_snapshot, emit_cc_snapshot
from financial_dashboard.services.statements.bank import import_bank_row
from financial_dashboard.services.statements.cc import (
    import_cc_row,
    statement_card_holder,
)
from financial_dashboard.services.statements.held_rows import (
    HeldRowAction,
    IgnoredRows,
    hold_row,
    ignore_row,
    load_ignored,
    lock_statement_upload,
    row_digest,
)
from financial_dashboard.services.statements.skip_summary import import_skip_summary
from financial_dashboard.services.statements.upload_counts import refresh_upload_counts

type StatementKind = Literal["cc", "bank"]
type HeldRowState = Literal["held", "ignored", "imported"]

_STATE_AFTER: dict[HeldRowAction, HeldRowState] = {
    "import": "imported",
    "ignore": "ignored",
    "unhold": "held",
}


class HeldRowChoice(NamedTuple):
    """One decision on one held row."""

    key: str
    action: HeldRowAction


class HeldRowReview(NamedTuple):
    """The stored reconciliation after the decisions, and the new rows."""

    recon: dict
    imported_ids: list[int]


async def _import_row(
    session: AsyncSession,
    upload: StatementUpload | BankStatementUpload,
    entry: dict,
    link_ctx: LinkContext,
) -> Transaction | None:
    """Create a held row through the import path of its statement kind."""
    account = await session.get(Account, upload.account_id)
    match upload:
        case StatementUpload():
            holder = await statement_card_holder(
                session, upload.account_id, entry.get("person")
            )
            return await import_cc_row(
                session, upload, upload.bank, account, entry, link_ctx, holder
            )
        case BankStatementUpload():
            if account is None:
                raise NotFoundException(detail="Bank account not found")
            return await import_bank_row(
                session,
                upload,
                upload.bank or account.bank,
                upload.account_number,
                account,
                entry,
                link_ctx,
            )


def held_row_state(entry: dict) -> HeldRowState | None:
    """Return the review state of a missing entry.

    Args:
        entry: A ``recon["missing"]`` entry.

    Returns:
        ``held`` while the owner must decide it, ``ignored`` or ``imported``
        after a decision, and None for a row outside the review.
    """
    if entry.get("imported"):
        return "imported"
    if entry.get("ignored"):
        return "ignored"
    if entry.get("held_unreconciled"):
        return "held"
    return None


async def _apply(
    session: AsyncSession,
    upload: StatementUpload | BankStatementUpload,
    choice: HeldRowChoice,
    entry: dict,
    ignored: IgnoredRows,
    link_ctx: LinkContext,
) -> Transaction | None:
    """Apply one decision to one entry and the stored ignored rows.

    Returns the new transaction of an import. A decision already in effect
    does nothing. Raises ``ConflictException`` when the row state does not
    allow the action.
    """
    state = held_row_state(entry)
    if state == _STATE_AFTER[choice.action]:
        return None
    if state != ("ignored" if choice.action == "unhold" else "held"):
        raise ConflictException(
            detail=f"Row {choice.key} is {state or 'not held'}; cannot {choice.action}"
        )
    digest = row_digest(entry)
    match choice.action:
        case "import":
            entry.pop("held_unreconciled", None)
            entry["import_error"] = None
            return await _import_row(session, upload, entry, link_ctx)
        case "ignore":
            ignored.counts[digest] = ignored.counts.get(digest, 0) + 1
            ignore_row(entry)
        case "unhold":
            if (left := ignored.counts.get(digest, 0) - 1) > 0:
                ignored.counts[digest] = left
            else:
                ignored.counts.pop(digest, None)
            hold_row(entry)
    return None


async def _record_review(
    session: AsyncSession,
    upload: StatementUpload | BankStatementUpload,
    recon: dict,
    ignored: IgnoredRows,
) -> None:
    """Store the decisions and update counts, status, error and snapshot."""
    upload.ignored_rows = ignored.model_dump_json()
    upload.error = import_skip_summary(recon).error_message
    upload.reconciliation_data = json.dumps(recon)
    await refresh_upload_counts(session, upload)
    match upload:
        case StatementUpload():
            await emit_cc_snapshot(session, upload)
        case BankStatementUpload():
            await emit_bank_snapshot(session, upload)


async def review_held_rows(
    session: AsyncSession,
    kind: StatementKind,
    upload_id: int,
    choices: list[HeldRowChoice],
) -> HeldRowReview:
    """Apply the owner's decisions to the held rows of one statement.

    The decisions apply together or not at all. A decision that is already
    in effect does nothing, so a repeated import does not create a second
    row. The upload counts, status, error and snapshot are updated as after
    an import. A card statement then updates its payment tracking, and asks
    about each imported row that may repeat a stored row.

    Args:
        session: A request session with no open transaction work yet.
        kind: ``cc`` or ``bank``.
        upload_id: The statement upload.
        choices: The decisions, applied in order.

    Returns:
        The stored reconciliation after the decisions and the ids of the new
        transactions.

    Raises:
        NotFoundException: The statement or a row key does not exist.
        ConflictException: A row is not in a state that allows the action.
    """
    model = StatementUpload if kind == "cc" else BankStatementUpload
    imported_ids: list[int] = []
    to_settle: set[int] = set()
    async with session.begin():
        upload = await lock_statement_upload(session, model, upload_id)
        if upload is None or not upload.reconciliation_data:
            raise NotFoundException(detail="Statement not found")
        recon = json.loads(upload.reconciliation_data)
        by_key = {e["row_key"]: e for e in recon["missing"] if "row_key" in e}
        if unknown := [c.key for c in choices if c.key not in by_key]:
            raise NotFoundException(detail=f"Row not found: {unknown[0]}")
        ignored = load_ignored(upload.ignored_rows)
        link_ctx = await build_link_context(session)
        for choice in choices:
            txn = await _apply(
                session, upload, choice, by_key[choice.key], ignored, link_ctx
            )
            if txn is not None:
                imported_ids.append(txn.id)
                if by_key[choice.key].get("ambiguous"):
                    to_settle.add(by_key[choice.key]["stmt_idx"])
        await _record_review(session, upload, recon, ignored)
    if kind == "cc" and imported_ids:
        await track_or_resync_payment(upload_id)
    if to_settle:
        await ask_about_held_rows(upload_id, to_settle)
    return HeldRowReview(recon, imported_ids)


async def stored_reconciliation(
    session: AsyncSession, kind: StatementKind, upload_id: int
) -> dict:
    """Return the stored reconciliation of one statement.

    Args:
        session: Open async session.
        kind: ``cc`` or ``bank``.
        upload_id: The statement upload.

    Returns:
        The reconciliation dict.

    Raises:
        NotFoundException: The statement or its reconciliation does not exist.
    """
    model = StatementUpload if kind == "cc" else BankStatementUpload
    upload = await session.get(model, upload_id)
    if upload is None or not upload.reconciliation_data:
        raise NotFoundException(detail="Statement not found")
    return json.loads(upload.reconciliation_data)
