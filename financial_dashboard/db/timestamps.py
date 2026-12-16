"""UTC timestamp helpers for the ORM models."""

import datetime


def utc_now() -> datetime.datetime:
    """Give the current time in UTC.

    The models use this as the default of their timestamp columns.

    Returns:
        The current time as a timezone-aware UTC datetime.
    """
    return datetime.datetime.now(datetime.UTC)


def as_utc(value: datetime.datetime) -> datetime.datetime:
    """Restore UTC awareness lost by SQLite's timezone-naive DateTime adapter.

    Args:
        value: A datetime read from the database, or an aware datetime.

    Returns:
        The same instant as a timezone-aware UTC datetime. A naive value is
        taken as UTC.
    """
    if value.tzinfo is None:
        return value.replace(tzinfo=datetime.UTC)
    return value.astimezone(datetime.UTC)
