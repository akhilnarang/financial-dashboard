"""Web router aggregation."""

from fastapi import APIRouter

from financial_dashboard.web import (
    accounts,
    audit,
    auth,
    bank_statements,
    cas,
    cashflow,
    dashboard,
    emails,
    polling,
    receivables,
    rules,
    settings,
    sms,
    sources,
    statements,
    transactions,
    transfer_pairs,
    networth,
)


def get_router() -> APIRouter:
    """Build the router of the HTML pages.

    The order of the sub-routers matters. The bank statement routes must come before the
    generic statement routes.

    Returns:
        The combined router. The application mounts it once.
    """
    router = APIRouter()
    router.include_router(auth.router)
    router.include_router(dashboard.router)
    router.include_router(audit.router)
    router.include_router(transactions.router)
    router.include_router(cashflow.router)
    router.include_router(emails.router)
    router.include_router(accounts.router)
    router.include_router(networth.router)
    router.include_router(receivables.router)
    router.include_router(transfer_pairs.router)
    router.include_router(cas.router)
    router.include_router(sources.router)
    router.include_router(rules.router)
    router.include_router(settings.router)
    router.include_router(sms.router)
    # Preserve route ordering: bank statement detail paths must precede the
    # generic statement detail route.
    router.include_router(bank_statements.router)
    router.include_router(statements.router)
    router.include_router(polling.router)
    return router


__all__ = ["get_router"]
