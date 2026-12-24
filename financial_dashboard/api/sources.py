"""JSON endpoints for email sources and fetch rules."""

from typing import Annotated, cast

from fastapi import APIRouter, Path, Query, Response
from pydantic import SecretStr
from sqlalchemy import select

from financial_dashboard.core.deps import AsyncSessionDep
from financial_dashboard.core.routing import SecretBodyRoute
from financial_dashboard.db import EmailSource, FetchRule
from financial_dashboard.exceptions import (
    NotFoundException,
    UnprocessableEntityException,
)
from financial_dashboard.schemas.common import DatabaseId
from financial_dashboard.schemas.sources import (
    ConfigDeleteResponse,
    RuleCreate,
    RuleRead,
    RuleUpdate,
    SourceCreate,
    SourceRead,
    SourceTestResponse,
    SourceUpdate,
)
from financial_dashboard.services import fetch_config
from financial_dashboard.services.sources import (
    SourceNotFoundError,
    test_source_connectivity,
)

MAX_SECRET_LENGTH = 4096

# The source routes take mailbox credentials.
router = APIRouter(route_class=SecretBodyRoute)


@router.post("/sources/{source_id}/test")
async def test_source(
    source_id: Annotated[DatabaseId, Path()],
    session: AsyncSessionDep,
) -> SourceTestResponse:
    """Test one configured provider without returning stored credentials.

    Args:
        source_id: The ID of the email source.
        session: The database session of the request.

    Returns:
        The result of the connection test. The route answers 404 when the source does
        not exist.
    """
    try:
        return await test_source_connectivity(session, source_id)
    except SourceNotFoundError as exc:
        raise NotFoundException(detail=str(exc)) from exc


@router.get("/sources")
async def source_list(session: AsyncSessionDep) -> list[SourceRead]:
    """List the email sources without their credentials.

    Args:
        session: The database session of the request.

    Returns:
        The sources by ID.
    """
    rows = await session.scalars(select(EmailSource).order_by(EmailSource.id))
    return [SourceRead.model_validate(row) for row in rows]


@router.post("/sources", status_code=201)
async def source_create(
    payload: SourceCreate, response: Response, session: AsyncSessionDep
) -> SourceRead:
    """Create an email source, as the web form does. The credential is encrypted.

    Args:
        payload: The provider, label, mailbox and credential.
        response: The outgoing response. The route sets its cache headers.
        session: The database session of the request.

    Returns:
        The new source without its credentials.
    """
    response.headers["Cache-Control"] = "no-store"
    changes = cast(fetch_config.SourceChanges, payload.model_dump())
    changes["credential_value"] = _secret(payload.credential_value)
    return SourceRead.model_validate(await fetch_config.create_source(session, changes))


@router.patch("/sources/{source_id}")
async def source_update(
    source_id: Annotated[DatabaseId, Path()],
    payload: SourceUpdate,
    response: Response,
    session: AsyncSessionDep,
) -> SourceRead:
    """Change the fields of a source that the request sends. Other fields stay.

    Args:
        source_id: The ID of the source.
        payload: The fields to change.
        response: The outgoing response. The route sets its cache headers.
        session: The database session of the request.

    Returns:
        The source without its credentials.

    Raises:
        NotFoundException: No source has the ID.
    """
    response.headers["Cache-Control"] = "no-store"
    changes = cast(fetch_config.SourceChanges, payload.model_dump(exclude_unset=True))
    if payload.credential_value is not None:
        changes["credential_value"] = _secret(payload.credential_value)
    source = await fetch_config.update_source(session, source_id, changes)
    if source is None:
        raise NotFoundException(detail="Source not found")
    return SourceRead.model_validate(source)


@router.delete("/sources/{source_id}")
async def source_delete(
    source_id: Annotated[DatabaseId, Path()],
    response: Response,
    session: AsyncSessionDep,
    dry_run: Annotated[bool, Query()] = True,
) -> ConfigDeleteResponse:
    """Delete a source. Its rules stay and lose the link.

    Args:
        source_id: The ID of the source.
        response: The outgoing response. The route sets its cache headers.
        session: The database session of the request.
        dry_run: Count only. Set false to delete.

    Returns:
        Whether the source is gone and how many rules lose the link.

    Raises:
        NotFoundException: No source has the ID.
    """
    response.headers["Cache-Control"] = "no-store"
    unlinked = await fetch_config.delete_source(session, source_id, dry_run=dry_run)
    if unlinked is None:
        raise NotFoundException(detail="Source not found")
    return ConfigDeleteResponse(
        dry_run=dry_run, deleted=not dry_run, unlinked_rules=unlinked
    )


@router.get("/rules")
async def rule_list(session: AsyncSessionDep) -> list[RuleRead]:
    """List the fetch rules.

    Args:
        session: The database session of the request.

    Returns:
        The rules by ID.
    """
    rows = await session.scalars(select(FetchRule).order_by(FetchRule.id))
    return [RuleRead.model_validate(row) for row in rows]


@router.post("/rules", status_code=201)
async def rule_create(
    payload: RuleCreate, response: Response, session: AsyncSessionDep
) -> RuleRead:
    """Create a fetch rule, as the web form does.

    A rule with a source takes the provider of the source.

    Args:
        payload: The rule fields.
        response: The outgoing response. The route sets its cache headers.
        session: The database session of the request.

    Returns:
        The new rule.

    Raises:
        NotFoundException: No source has the given source ID.
    """
    response.headers["Cache-Control"] = "no-store"
    await _require_source(session, payload.source_id)
    changes = cast(fetch_config.RuleChanges, payload.model_dump(exclude_none=True))
    return RuleRead.model_validate(await fetch_config.create_rule(session, changes))


@router.patch("/rules/{rule_id}")
async def rule_update(
    rule_id: Annotated[DatabaseId, Path()],
    payload: RuleUpdate,
    response: Response,
    session: AsyncSessionDep,
) -> RuleRead:
    """Change the fields of a rule that the request sends. Other fields stay.

    Args:
        rule_id: The ID of the rule.
        payload: The fields to change. ``enabled`` false stops the poll from
            using the rule.
        response: The outgoing response. The route sets its cache headers.
        session: The database session of the request.

    Returns:
        The rule after the change.

    Raises:
        NotFoundException: No rule has the ID, or no source has the source ID.
    """
    response.headers["Cache-Control"] = "no-store"
    await _require_source(session, payload.source_id)
    changes = cast(fetch_config.RuleChanges, payload.model_dump(exclude_unset=True))
    rule = await fetch_config.update_rule(session, rule_id, changes)
    if rule is None:
        raise NotFoundException(detail="Rule not found")
    return RuleRead.model_validate(rule)


@router.delete("/rules/{rule_id}")
async def rule_delete(
    rule_id: Annotated[DatabaseId, Path()],
    response: Response,
    session: AsyncSessionDep,
    dry_run: Annotated[bool, Query()] = True,
) -> ConfigDeleteResponse:
    """Delete a fetch rule.

    Args:
        rule_id: The ID of the rule.
        response: The outgoing response. The route sets its cache headers.
        session: The database session of the request.
        dry_run: Check only. Set false to delete.

    Returns:
        Whether the rule is gone.

    Raises:
        NotFoundException: No rule has the ID.
    """
    response.headers["Cache-Control"] = "no-store"
    if not await fetch_config.delete_rule(session, rule_id, dry_run=dry_run):
        raise NotFoundException(detail="Rule not found")
    return ConfigDeleteResponse(dry_run=dry_run, deleted=not dry_run)


def _secret(value: SecretStr) -> str:
    """Read a sent credential. The error never holds the credential.

    Args:
        value: The sent credential.

    Returns:
        The credential without its outer spaces.

    Raises:
        UnprocessableEntityException: The credential is blank or too long.
    """
    secret = value.get_secret_value().strip()
    if not 1 <= len(secret) <= MAX_SECRET_LENGTH:
        raise UnprocessableEntityException(
            detail=f"credential_value must have 1 to {MAX_SECRET_LENGTH} characters"
        )
    return secret


async def _require_source(session: AsyncSessionDep, source_id: int | None) -> None:
    """Refuse a source ID that no source has.

    Args:
        session: The database session of the request.
        source_id: The source ID of the rule, or None.

    Raises:
        NotFoundException: No source has the ID.
    """
    if source_id is not None and await session.get(EmailSource, source_id) is None:
        raise NotFoundException(detail="Source not found")
