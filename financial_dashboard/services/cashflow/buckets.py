"""Slug -> report-bucket map for the cashflow report.

Derived from the categorization direction guard's slug sets with four re-homings,
so the map can never silently drift from the guard. This is a *reporting*
statement (income/investment/expense/transfers_in/internal), not a direction
guard: it answers "which line of the cashflow report does this slug belong on",
which is a different question from "can this slug occur on a debit".

One slug's bucket depends on the account scope the figure is drawn over, and
only one: a ``credit_card_payment``. Over the bank, it is the moment cash
actually leaves — the card bill — and so it is *expense*. Over every account at
once it is internal churn, because the swipes it settles are themselves in
scope and counting both would charge the same rupee twice. Scope therefore
enters as an argument to ``bucket_for_slug``; the map itself is not re-derived
per scope, and the direction guard is left alone, since none of this says a
thing about which direction a slug may occur on.
"""

import logging

from financial_dashboard.services.cashflow.scope import Scope
from financial_dashboard.services.categorization.polarity import (
    EXPENSE_SLUGS,
    INCOME_SLUGS,
    USER_EXPENSE_SLUGS,
    USER_INCOME_SLUGS,
)
from financial_dashboard.services.categorization.slugs import (
    CREDIT_CARD_PAYMENT_SLUG,
    FAMILY_SLUG,
    REPAYMENT_SLUG,
    UNKNOWN_SLUG,
)

logger = logging.getLogger(__name__)

# The slug itself is shared, not re-spelled: this module's whole job is to stay
# in step with the categorization vocabulary, so it must not carry its own copy
# of a slug that vocabulary already names.
TRANSFERS_IN_SLUG = REPAYMENT_SLUG
SELF_TRANSFER_SLUG = "self_transfer"
# Money that enters and leaves on behalf of someone else. It is not the owner's.
PASSTHROUGH_SLUG = "passthrough"
# A loan from a person, and the owner paying it back. It moves debt, not wealth.
PERSONAL_LOAN_SLUG = "personal_loan"
# A gift the owner gives is spend. A gift the owner receives is income.
GIFT_SLUG = "gift"
# Credits that reduce spend rather than count as income.
CONTRA_EXPENSE_SLUGS = frozenset({"refund", "cashback_rewards", "reimbursement"})
INTERNAL_SLUGS = frozenset(
    {
        SELF_TRANSFER_SLUG,
        PASSTHROUGH_SLUG,
        PERSONAL_LOAN_SLUG,
        CREDIT_CARD_PAYMENT_SLUG,
    }
)
# Over the bank, a card bill is spend, so the only movements left that are
# internal to the perimeter are self-transfers, passthrough money and personal loans.
BANK_INTERNAL_SLUGS = frozenset(
    {SELF_TRANSFER_SLUG, PASSTHROUGH_SLUG, PERSONAL_LOAN_SLUG}
)

# Re-homings out of the income guard, so the report shows earnings rather than
# every credit: refund and cashback_rewards are money back on a purchase, so they
# net against spend (contra-expense); investment_redemption is a portfolio
# movement, not earnings; repayment is somebody handing money back and gets its
# own line so it never inflates income.
INCOME_BUCKET = frozenset(
    INCOME_SLUGS - CONTRA_EXPENSE_SLUGS - {"investment_redemption", TRANSFERS_IN_SLUG}
)
# cash_withdrawal is already an expense-guard slug; misc is neutral there. Both
# are unioned in explicitly so the expense line is complete regardless.
EXPENSE_BUCKET = frozenset(
    EXPENSE_SLUGS | CONTRA_EXPENSE_SLUGS | {"cash_withdrawal", "misc"}
)
INVESTMENT_BUCKET = frozenset({"investment", "investment_redemption"})

BUCKET_BY_SLUG: dict[str, str] = {
    **{s: "income" for s in INCOME_BUCKET},
    **{s: "expense" for s in EXPENSE_BUCKET},
    **{s: "investment" for s in INVESTMENT_BUCKET},
    **{s: "internal" for s in INTERNAL_SLUGS},
    TRANSFERS_IN_SLUG: "transfers_in",
    FAMILY_SLUG: "family",
}

LABEL_OVERRIDES = {
    # The line is the bank's side of the slug — the bill, the day the money left —
    # and "Credit Card Payment" reads as the swipe it settles rather than as the
    # payment of a bill. Naming it for what the bank did is what keeps the expense
    # tile legible as cash out.
    CREDIT_CARD_PAYMENT_SLUG: "Card bills",
    "emi_loan": "EMI / Loan",
    "cash_withdrawal": "Cash Withdrawal",
    "cashback_rewards": "Cashback Rewards",
    "fees_charges": "Fees & Charges",
    "charity_gift": "Charity & Gifts",
}


def bucket_for_slug(
    slug: str | None, *, scope: Scope | None = None, direction: str | None = None
) -> str:
    """Name the report bucket a category slug belongs on, under an account scope.

    Returns one of ``income``, ``expense``, ``investment``, ``transfers_in``,
    ``family``, ``internal`` or ``uncategorized``. Every slug resolves to a
    bucket — there is no failure mode, because a row the report cannot place must
    still be shown:

    * ``None``, the empty string and the ``unknown`` sentinel are the *expected*
      absence of a category, so they short-circuit to ``uncategorized`` before
      the map is consulted and never look like drift.
    * A user-created category is not in the map. It takes its stored bucket,
      ``expense`` or ``income``. The map always wins for a built-in slug.
    * A slug the map has never heard of and that stores no bucket also lands
      in ``uncategorized``, but is logged as a warning first: money must never
      vanish from the report just because a slug is new.

    ``scope="bank"`` moves ``credit_card_payment`` — and nothing else — out of
    ``internal`` and into ``expense``: over the bank, paying the card bill is
    the moment the money is gone. The default is every account, where the same
    slug stays internal so it cannot double-count the swipes it settles.

    A ``gift`` credit is income. Without the direction, ``gift`` is expense.

    Args:
        slug: The category slug of the row, or None.
        scope: The account scope of the report. None means all accounts.
        direction: The direction of the row. Only a ``gift`` depends on it.

    Returns:
        The name of the bucket.
    """
    if not slug or slug == UNKNOWN_SLUG:
        return "uncategorized"
    if scope == "bank" and slug == CREDIT_CARD_PAYMENT_SLUG:
        return "expense"
    if slug == GIFT_SLUG and direction == "credit":
        return "income"
    if (bucket := BUCKET_BY_SLUG.get(slug)) is not None:
        return bucket
    if slug in USER_EXPENSE_SLUGS:
        return "expense"
    if slug in USER_INCOME_SLUGS:
        return "income"
    logger.warning("cashflow: unmapped category slug %r -> uncategorized", slug)
    return "uncategorized"


def internal_slugs_for_scope(scope: Scope | None = None) -> frozenset[str]:
    """The slugs whose rows an account scope counts as internal movement.

    The footnote that counts them and the ``/transactions`` filter that lists
    them read the same set, so the number on the page and the rows behind the
    link cannot come to mean different things.

    Args:
        scope: The account scope of the report. None means all accounts.

    Returns:
        The internal slugs of the scope. The bank scope does not include the
        credit card payment slug.
    """
    return BANK_INTERNAL_SLUGS if scope == "bank" else INTERNAL_SLUGS


def label_for_slug(slug: str | None) -> str:
    """Render a category slug as the label a report line shows.

    A known slug becomes its override, or its title-cased words. The two members
    of the uncategorized line get placeholders instead, because neither has a
    name of its own: ``None`` (a row carrying no category at all) reads as
    ``(uncategorized)``, and a slug no bucket maps reads as ``unmapped: <slug>``
    so an unrecognized slug is legible on the page rather than silently ordinary.

    Args:
        slug: The category slug, or None.

    Returns:
        The label to show.
    """
    if slug is None:
        return "(uncategorized)"
    if slug in LABEL_OVERRIDES:
        return LABEL_OVERRIDES[slug]
    if (
        slug not in BUCKET_BY_SLUG
        and slug not in USER_EXPENSE_SLUGS
        and slug not in USER_INCOME_SLUGS
        and slug != UNKNOWN_SLUG
    ):
        return f"unmapped: {slug}"
    return slug.replace("_", " ").title()
