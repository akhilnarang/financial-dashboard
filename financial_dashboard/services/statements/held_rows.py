"""Keys and stored review decisions for statement rows held for review.

A statement that does not reconcile holds its new rows. The owner then
imports or ignores each row. A row key is the row digest and the position of
the row among the missing rows with the same digest. Identical rows share a
digest and cannot be told apart, so the stored decision counts the ignored
copies of each digest.
"""

import hashlib
import json
from collections import Counter
from collections.abc import Mapping
from typing import Literal

from pydantic import BaseModel
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from financial_dashboard.db import BankStatementUpload, StatementUpload
from financial_dashboard.services.statements.skip_summary import (
    UNRECONCILED_HOLD_ERROR,
)

HeldRowAction = Literal["import", "ignore", "unhold"]


class IgnoredRows(BaseModel):
    """Count of ignored copies for each row digest of one statement."""

    counts: dict[str, int] = {}


def row_digest(entry: Mapping[str, object]) -> str:
    """Return a stable hash of the identity fields of a statement row.

    A reparse of the same PDF gives the same digest. Telegram callbacks carry
    it to detect a changed row.

    Args:
        entry: A reconciliation entry of a card or bank statement.

    Returns:
        The first 12 hex digits of the SHA-256 of the identity fields.
    """
    payload = json.dumps(
        [
            entry["date"],
            entry["amount"],
            entry["direction"],
            entry.get("narration") or "",
            entry.get("card_number") or "",
            entry.get("person") or "",
        ]
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def assign_row_keys(missing: list[dict]) -> None:
    """Write a ``row_key`` on each missing entry.

    Args:
        missing: The ``recon["missing"]`` entries, in statement order. Mutated
            in place.
    """
    seen: Counter[str] = Counter()
    for entry in missing:
        digest = row_digest(entry)
        entry["row_key"] = f"{digest}-{seen[digest]}"
        seen[digest] += 1


def load_ignored(raw: str | None) -> IgnoredRows:
    """Parse the stored ignored rows of an upload.

    Args:
        raw: The ``ignored_rows`` column, or None.

    Returns:
        The stored decisions. Empty when nothing is stored.
    """
    return IgnoredRows.model_validate_json(raw) if raw else IgnoredRows()


def hold_row(entry: dict) -> None:
    """Mark a missing entry as held until the owner decides it.

    Args:
        entry: The missing entry of a reconciliation. The function changes it in place.
    """
    entry.pop("ignored", None)
    entry["held_unreconciled"] = True
    entry["import_error"] = UNRECONCILED_HOLD_ERROR


def ignore_row(entry: dict) -> None:
    """Mark a missing entry as reviewed and not a real transaction.

    Args:
        entry: The missing entry of a reconciliation. The function changes it in place.
    """
    entry.pop("held_unreconciled", None)
    entry["ignored"] = True
    entry["import_error"] = None


def take_ignored(entry: dict, left: Counter[str]) -> bool:
    """Mark the entry ignored when its digest still has an ignored copy.

    Args:
        entry: A missing entry that would be held or imported.
        left: Ignored copies not yet given to a row, by digest. Mutated in
            place.

    Returns:
        True when the entry is ignored and must not be held or imported.
    """
    digest = row_digest(entry)
    if left[digest] <= 0:
        return False
    left[digest] -= 1
    ignore_row(entry)
    return True


async def lock_statement_upload[U: StatementUpload | BankStatementUpload](
    session: AsyncSession, model: type[U], upload_id: int
) -> U | None:
    """Lock one statement upload row for an update of its reconciliation.

    SQLite has no row lock, so the write transaction starts at once. Two
    concurrent answers then cannot both act on the same stored row.

    Args:
        session: A session with no open transaction work yet.
        model: ``StatementUpload`` or ``BankStatementUpload``.
        upload_id: The upload to lock.

    Returns:
        The locked upload, or None when it does not exist.
    """
    if session.get_bind().dialect.name == "sqlite":
        await session.execute(text("BEGIN IMMEDIATE"))
    return (
        await session.scalars(
            select(model).where(model.id == upload_id).with_for_update()
        )
    ).one_or_none()
