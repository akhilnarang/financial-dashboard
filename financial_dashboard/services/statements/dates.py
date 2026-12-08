"""Statement date helpers."""

from datetime import date
from typing import NamedTuple

from bank_statement_parser.models import ParsedBankStatement
from cc_parser.parsers.models import ParsedStatement

from financial_dashboard.core.dates import parse_statement_date


class StatementDateRange(NamedTuple):
    """The first and the last date that a statement covers."""

    start: date
    end: date


def cc_stmt_date_range(parsed: ParsedStatement) -> StatementDateRange | None:
    """Find the first and the last transaction date of a credit card statement.

    The purchases and the payments and refunds both count. A row whose date
    cannot be read is skipped.

    Args:
        parsed: The parsed statement.

    Returns:
        The date range, or None when no row has a date that can be read.
    """
    dates: list[date] = []
    for txn in (parsed.transactions or []) + (parsed.payments_refunds or []):
        try:
            parsed_value = parse_statement_date(txn.date)
        except TypeError, ValueError:
            parsed_value = None
        if parsed_value is not None:
            dates.append(parsed_value)
    return StatementDateRange(min(dates), max(dates)) if dates else None


def bank_stmt_date_range(parsed: ParsedBankStatement) -> StatementDateRange | None:
    """Find the period that a bank statement covers.

    Use the printed statement period when it can be read. Otherwise use the
    first and the last transaction date.

    Args:
        parsed: The parsed statement.

    Returns:
        The date range, or None when the statement has no date that can be
        read.
    """
    if parsed.statement_period_start and parsed.statement_period_end:
        try:
            start = parse_statement_date(parsed.statement_period_start)
            end = parse_statement_date(parsed.statement_period_end)
        except TypeError, ValueError:
            start = end = None
        if start and end:
            return StatementDateRange(start, end)

    dates: list[date] = []
    for txn in parsed.transactions or []:
        try:
            parsed_value = parse_statement_date(txn.date)
        except TypeError, ValueError:
            parsed_value = None
        if parsed_value is not None:
            dates.append(parsed_value)
    return StatementDateRange(min(dates), max(dates)) if dates else None
