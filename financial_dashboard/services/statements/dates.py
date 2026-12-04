"""Statement date helpers."""

from datetime import date

from financial_dashboard.core.dates import parse_statement_date


def cc_stmt_date_range(parsed) -> tuple[date, date] | None:
    dates: list[date] = []
    for txn in (parsed.transactions or []) + (parsed.payments_refunds or []):
        try:
            parsed_value = parse_statement_date(txn.date)
        except TypeError, ValueError:
            parsed_value = None
        if parsed_value is not None:
            dates.append(parsed_value)
    return (min(dates), max(dates)) if dates else None


def bank_stmt_date_range(parsed) -> tuple[date, date] | None:
    if parsed.statement_period_start and parsed.statement_period_end:
        try:
            start = parse_statement_date(parsed.statement_period_start)
            end = parse_statement_date(parsed.statement_period_end)
        except TypeError, ValueError:
            start = end = None
        if start and end:
            return start, end

    dates: list[date] = []
    for txn in parsed.transactions or []:
        try:
            parsed_value = parse_statement_date(txn.date)
        except TypeError, ValueError:
            parsed_value = None
        if parsed_value is not None:
            dates.append(parsed_value)
    return (min(dates), max(dates)) if dates else None
