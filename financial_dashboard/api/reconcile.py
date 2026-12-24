"""Bank reconciliation endpoints and the self-transfer pair confirm."""

import datetime
from typing import Annotated

from fastapi import APIRouter, Path

from financial_dashboard.api.query import validate_date_range
from financial_dashboard.core.deps import AsyncSessionDep
from financial_dashboard.exceptions import ConflictException, NotFoundException
from financial_dashboard.schemas.common import DatabaseId
from financial_dashboard.schemas.reconcile import (
    ReconcileReport,
    TransferPairConfirmed,
    TransferPairSuggestion,
)
from financial_dashboard.services.reconcile import reconcile
from financial_dashboard.services.transfer_pairs import (
    confirm_transfer_pair,
    suggest_transfer_pairs,
)

router = APIRouter()


@router.get("/reconcile")
async def get_reconcile(
    session: AsyncSessionDep,
    date_from: datetime.date,
    date_to: datetime.date,
) -> ReconcileReport:
    """Reconcile the bank accounts for one inclusive date range.

    Return the statement gaps, the months without a statement, the unpaired
    self-transfers and the duplicate candidates. Read only.

    Args:
        session: The database session of the request.
        date_from: The first day of the range.
        date_to: The last day of the range.

    Returns:
        The reconciliation report for the range.
    """
    validate_date_range(date_from, date_to)
    return await reconcile(session, date_from, date_to)


@router.get("/reconcile/transfer-pairs")
async def get_transfer_pairs(session: AsyncSessionDep) -> list[TransferPairSuggestion]:
    """List the unpaired self-transfer legs with the rows that can pair them.

    Read only. Amount and date are weak evidence, so the owner confirms each
    pair with the confirm route.

    Args:
        session: The database session of the request.

    Returns:
        The legs with at least one candidate.
    """
    return await suggest_transfer_pairs(session)


@router.post("/reconcile/transfer-pairs/{leg_id}/{candidate_id}")
async def post_transfer_pair(
    leg_id: Annotated[DatabaseId, Path()],
    candidate_id: Annotated[DatabaseId, Path()],
    session: AsyncSessionDep,
) -> TransferPairConfirmed:
    """Make a listed candidate the other leg of an unpaired self-transfer.

    The candidate becomes a self-transfer. No row is added. A repeated call
    changes nothing.

    Args:
        leg_id: The id of the unpaired self-transfer leg.
        candidate_id: The id of the chosen candidate.
        session: The database session of the request.

    Returns:
        The pair. The route answers 404 when a row does not exist and 409 when
        the rows changed after the list.
    """
    result = await confirm_transfer_pair(session, leg_id, candidate_id)
    match result.status:
        case "not_found":
            raise NotFoundException(detail=result.error)
        case "refused":
            raise ConflictException(detail=result.error)
    return TransferPairConfirmed(
        leg_id=leg_id,
        candidate_id=candidate_id,
        already_paired=result.status == "already_paired",
    )
