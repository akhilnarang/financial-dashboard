"""Keep exactly one active CC statement per account.

The active statement is the latest by due date. A due-date tie goes to the
newer upload. A statement without a parseable due date is never active.

The active statement is the card's current bill. When no newer statement
comes within NOTHING_DUE_AFTER_DAYS of it, the bank skipped a cycle, and
the card has nothing due.
"""

from datetime import date, datetime, timedelta

from sqlalchemy import Connection, select, update

from financial_dashboard.db.models import StatementUpload

NOTHING_DUE_AFTER_DAYS = 32


def parse_due_date(text: str | None) -> date | None:
    """Return a statement's due date, or None when it is not a real date.

    Args:
        text: The stored due date text.

    Returns:
        The due date, or None.
    """
    if not text:
        return None
    # Not core.dates.parse_statement_date: core imports the db package.
    try:
        return datetime.strptime(text.strip(), "%d/%m/%Y").date()
    except ValueError:
        return None


def statement_issued_on(upload: StatementUpload) -> date | None:
    """Return the date the bank issued a statement.

    The upload date stands for the issue date. The bank issues a statement
    before its due date, so a later upload, such as a backfill of an old
    cycle, counts from its due date.

    Args:
        upload: The CC statement.

    Returns:
        The issue date, or None when the statement has neither date.
    """
    due = parse_due_date(upload.due_date)
    created = upload.created_at.date() if upload.created_at else None
    return min((d for d in (due, created) if d is not None), default=None)


def nothing_due_from(upload: StatementUpload) -> date | None:
    """Return the first day on which a statement leaves the card nothing due.

    Args:
        upload: The CC statement.

    Returns:
        The day after the NOTHING_DUE_AFTER_DAYS window of the bill, or None
        when the statement has neither date.
    """
    if (issued := statement_issued_on(upload)) is None:
        return None
    return issued + timedelta(days=NOTHING_DUE_AFTER_DAYS + 1)


def no_statement_since(upload: StatementUpload, today: date) -> date | None:
    """Tell whether the bank skipped a cycle after the current bill.

    Args:
        upload: The card's active statement.
        today: The date to check on.

    Returns:
        The issue date of the bill when it is more than
        NOTHING_DUE_AFTER_DAYS old, so the card has nothing due. None while
        the bill is current.
    """
    issued = statement_issued_on(upload)
    if issued is None or today - issued <= timedelta(days=NOTHING_DUE_AFTER_DAYS):
        return None
    return issued


def set_active_statement(conn: Connection, account_id: int) -> int | None:
    """Mark the latest statement of ``account_id`` active and clear the rest.

    Args:
        conn: A sync connection inside the caller's transaction.
        account_id: The account to refresh.

    Returns:
        The id of the active statement, or None when no statement has a
        parseable due date.
    """
    ranked = []
    for row in conn.execute(
        select(StatementUpload.id, StatementUpload.due_date).where(
            StatementUpload.account_id == account_id
        )
    ):
        if (due := parse_due_date(row.due_date)) is not None:
            ranked.append((due, row.id))
    active_id = max(ranked)[1] if ranked else None

    # Clear first: the unique index allows one active row at any moment.
    conn.execute(
        update(StatementUpload)
        .where(
            StatementUpload.account_id == account_id,
            StatementUpload.is_active.is_(True),
            StatementUpload.id != active_id,
        )
        .values(is_active=False)
    )
    if active_id is not None:
        conn.execute(
            update(StatementUpload)
            .where(StatementUpload.id == active_id)
            .values(is_active=True)
        )
    return active_id
