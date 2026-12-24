"""HTML view to confirm the other leg of an unpaired self-transfer."""

from urllib.parse import urlencode

from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from financial_dashboard.core.deps import get_session
from financial_dashboard.core.templating import get_templates
from financial_dashboard.db.models import Account
from financial_dashboard.services.transfer_pairs import (
    confirm_transfer_pair,
    suggest_transfer_pairs,
)

router = APIRouter()
templates = get_templates()


@router.get("/transfer-pairs", response_class=HTMLResponse)
async def transfer_pairs_page(
    request: Request, session: AsyncSession = Depends(get_session)
) -> Response:
    """Show each unpaired self-transfer leg with the rows that can pair it.

    Args:
        request: The page request.
        session: The request session.

    Returns:
        The rendered page.
    """
    return templates.TemplateResponse(
        request,
        "transfer_pairs.html",
        {
            "active_page": "transfer_pairs",
            "suggestions": await suggest_transfer_pairs(session),
            "accounts": {a.id: a.label for a in await session.scalars(select(Account))},
            "error": request.query_params.get("error"),
        },
    )


@router.post("/transfer-pairs/{leg_id}/{candidate_id}")
async def transfer_pair_confirm(
    leg_id: int, candidate_id: int, session: AsyncSession = Depends(get_session)
) -> RedirectResponse:
    """Make one candidate the other leg of an unpaired self-transfer.

    Args:
        leg_id: The id of the unpaired self-transfer leg.
        candidate_id: The id of the chosen candidate.
        session: The request session.

    Returns:
        A redirect to the page. It carries the error when the confirm refuses.
    """
    result = await confirm_transfer_pair(session, leg_id, candidate_id)
    query = f"?{urlencode({'error': result.error})}" if result.error else ""
    return RedirectResponse(url=f"/transfer-pairs{query}", status_code=303)
