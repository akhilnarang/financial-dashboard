"""Jinja templating helpers."""

from decimal import ROUND_HALF_UP, Decimal
from functools import lru_cache
from pathlib import Path

from fastapi.templating import Jinja2Templates


def currency_symbol(code: str | None) -> str:
    """Return a safe amount prefix without mislabelling foreign currencies.

    Args:
        code: The ISO currency code. None or blank means INR.

    Returns:
        The symbol for INR and USD. For any other currency, the code and a space.
    """
    normalized = (code or "").strip().upper() or "INR"
    if normalized == "INR":
        return "₹"
    if normalized == "USD":
        return "$"
    return f"{normalized} "


def format_inr_compact(value: Decimal | float | None) -> str:
    """Render a rupee amount in a short form for cards and charts.

    The function scales the amount to thousands (K), lakhs (L) or crores (Cr). An amount
    below one thousand shows in full with two decimals.

    Args:
        value: The amount. None counts as zero.

    Returns:
        The text, such as ``₹1.5L`` or ``₹12.3Cr``.
    """
    amount = value or 0
    sign = "-" if amount < 0 else ""
    abs_amount = abs(float(amount))
    if abs_amount >= 1_00_00_000:
        scaled, suffix = abs_amount / 1_00_00_000, "Cr"
    elif abs_amount >= 1_00_000:
        scaled, suffix = abs_amount / 1_00_000, "L"
    elif abs_amount >= 1_000:
        scaled, suffix = abs_amount / 1_000, "K"
    else:
        return f"{sign}₹{abs_amount:,.2f}"
    decimals = 1 if scaled >= 10 else 2
    formatted = f"{scaled:.{decimals}f}".rstrip("0").rstrip(".")
    return f"{sign}₹{formatted}{suffix}"


def format_inr_exact(value: Decimal | int | None) -> str:
    """Render an exact rupee amount with Indian digit grouping: ``₹12,34,567.89``.

    The last three integer digits form one group and everything above them is
    grouped in twos, which is how rupee figures are read here — Python's own
    ``{:,}`` would render the same number as ``1,234,567.89``.

    ``float`` is deliberately not accepted, and money must not be one. The
    rendering is exact and rounds half-up, and a float cannot hold most amounts
    exactly: 2.675 is really 2.67499999999999982..., so the "half" the rounding
    is supposed to round up is not there by the time this function sees it, and
    the rendered paisa comes out a unit low. Passing a float would make the
    output silently wrong rather than merely imprecise, so it is a type error.

    Args:
        value: The amount. None counts as zero. A float raises ``TypeError``.

    Returns:
        The text with two decimals and a leading minus sign for a negative amount.
    """
    if isinstance(value, float):
        raise TypeError(
            f"format_inr_exact takes Decimal or int, not float ({value!r}); "
            "a float cannot hold most rupee amounts exactly and would render "
            "a paisa low. Convert at the source, not here."
        )
    amount = Decimal(value or 0).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    sign = "-" if amount < 0 else ""
    digits, _, fraction = format(abs(amount), "f").partition(".")
    if len(digits) > 3:
        head, tail = digits[:-3], digits[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        groups.insert(0, head)
        groups.append(tail)
        digits = ",".join(groups)
    return f"{sign}₹{digits}.{fraction}"


def format_money_exact(value: Decimal | int | None, code: str | None) -> str:
    """Render an exact amount in its currency.

    Args:
        value: The amount. None counts as zero.
        code: The ISO currency code. None or blank means INR.

    Returns:
        The rupee text of ``format_inr_exact`` for INR. For another currency,
        the prefix of ``currency_symbol`` and the amount with two decimals.
    """
    prefix = currency_symbol(code)
    if prefix == "₹":
        return format_inr_exact(value)
    amount = Decimal(value or 0).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    sign = "-" if amount < 0 else ""
    return f"{sign}{prefix}{abs(amount):,.2f}"


@lru_cache
def get_templates() -> Jinja2Templates:
    """Return the shared Jinja template environment.

    The environment reads the ``templates`` directory of the package and has the money
    filters. The function builds it once.

    Returns:
        The template environment.
    """
    templates = Jinja2Templates(
        directory=Path(__file__).resolve().parent.parent / "templates"
    )
    templates.env.filters["inr_compact"] = format_inr_compact
    templates.env.filters["inr_exact"] = format_inr_exact
    templates.env.filters["money_exact"] = format_money_exact
    templates.env.filters["currency_symbol"] = currency_symbol
    return templates
