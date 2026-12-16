"""Move the references to a transaction that goes away."""

import json
from typing import cast

from sqlalchemy import CursorResult, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from financial_dashboard.db import (
    AuditAction,
    AuditInteraction,
    BankStatementUpload,
    CategoryReviewDecision,
    SmsMessage,
    StatementUpload,
)
from financial_dashboard.services.assistant.message_context import (
    move_transaction_references,
)
from financial_dashboard.services.categorization.decision_lifecycle import (
    supersede_active_decisions,
)
from financial_dashboard.services.receivables import move_receivable_links
from financial_dashboard.services.statements.upload_counts import refresh_upload_counts
from financial_dashboard.services.transaction_tags import move_tags

_REFERRING_MODELS = (
    SmsMessage,
    AuditInteraction,
    AuditAction,
    CategoryReviewDecision,
)


def _repoint_reconciliation(recon: dict, old_id: int, new_id: int | None) -> bool:
    """Replace ``old_id`` with ``new_id`` in stored statement reconciliation data.

    ``None`` drops each entry that names ``old_id`` as its row. Return whether
    anything changed.
    """
    changed = False
    for group in ("matched", "missing"):
        kept = []
        for entry in recon.get(group, []):
            named = False
            for key in ("db_txn_id", "imported_txn_id"):
                if entry.get(key) == old_id:
                    entry[key] = new_id
                    changed = named = True
            candidates = entry.get("candidate_transaction_ids") or []
            if old_id in candidates:
                replaced = (new_id if i == old_id else i for i in candidates)
                entry["candidate_transaction_ids"] = list(
                    dict.fromkeys(i for i in replaced if i is not None)
                )
                changed = True
            if new_id is not None or not named:
                kept.append(entry)
        if group in recon:
            recon[group] = kept
    return changed


async def move_references(
    session: AsyncSession, old_id: int, new_id: int | None
) -> dict[str, int]:
    """Point every row that names ``old_id`` at ``new_id``.

    ``None`` cleans the references of a deleted row. A category review row
    only expires, because its link cannot be empty. An audit row keeps its
    target id as history. A stored statement reconciliation forgets the row.
    The tags of a deleted row go with the row: the ORM delete removes them.

    Args:
        session: The session that deletes ``old_id``.
        old_id: The row that goes away.
        new_id: The row that keeps the data, or ``None`` for a plain delete.

    Returns:
        The changed row count per table. Telegram rows change too but are not
        counted.
    """
    moved = {}
    await supersede_active_decisions(session, old_id)
    await move_transaction_references(session, old_id, new_id)
    if new_id is not None:
        moved.update(await move_tags(session, old_id, new_id))
    moved.update(await move_receivable_links(session, old_id, new_id))
    for model in _REFERRING_MODELS:
        if new_id is None and model is CategoryReviewDecision:
            continue
        result = await session.execute(
            update(model)
            .where(model.transaction_id == old_id)
            .values(transaction_id=new_id)
        )
        if rowcount := cast(CursorResult, result).rowcount:
            moved[model.__tablename__] = rowcount

    if new_id is not None:
        await session.execute(
            update(AuditAction)
            .where(
                AuditAction.target_type == "transaction",
                AuditAction.target_id == old_id,
            )
            .values(target_id=new_id)
        )

    for model in (StatementUpload, BankStatementUpload):
        uploads = await session.scalars(
            select(model).where(model.reconciliation_data.contains(str(old_id)))
        )
        for upload in uploads:
            assert upload.reconciliation_data is not None
            recon = json.loads(upload.reconciliation_data)
            if _repoint_reconciliation(recon, old_id, new_id):
                upload.reconciliation_data = json.dumps(recon)
                await refresh_upload_counts(session, upload)
                key = f"{model.__tablename__}.reconciliation_data"
                moved[key] = moved.get(key, 0) + 1
    return moved
