"""Settings HTML routes."""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, Form, Path, Request as FastAPIRequest
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from sqlalchemy.ext.asyncio import AsyncSession

from financial_dashboard.core.auth import LOGIN_PATH, SESSION_COOKIE
from financial_dashboard.core.deps import AsyncSessionDep, get_session
from financial_dashboard.core.templating import get_templates
from financial_dashboard.schemas.common import DatabaseId, ItemName
from financial_dashboard.services.auth import (
    create_api_token,
    delete_passkey,
    end_all_web_sessions,
    list_api_tokens,
    list_passkeys,
    revoke_api_token,
)
from financial_dashboard.services.settings import (
    get_grouped_settings,
    parse_form_updates,
    restart_services,
    save_settings,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("telegram").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

templates = get_templates()
router = APIRouter()


@router.get("/settings", response_class=HTMLResponse)
async def settings_page(
    request: FastAPIRequest,
    session: AsyncSession = Depends(get_session),
) -> HTMLResponse:
    """Show the settings page.

    Args:
        request: The incoming request.
        session: The database session of the request.

    Returns:
        The settings page.
    """
    return templates.TemplateResponse(
        request,
        "settings.html",
        await _page_context(session),
    )


@router.post("/settings")
async def save_settings_route(
    request: FastAPIRequest,
    session: AsyncSession = Depends(get_session),
) -> Response:
    """Save the settings form.

    The route saves nothing when a value is invalid. A change to a Telegram setting
    restarts the background services.

    Args:
        request: The incoming request. Its form holds the setting values.
        session: The database session of the request.

    Returns:
        A redirect to the settings page. The settings page with the errors and status
        422 when a value is invalid.
    """
    form = await request.form()
    updates, errors = parse_form_updates({str(k): v for k, v in form.items()})

    if errors:
        return templates.TemplateResponse(
            request,
            "settings.html",
            {**await _page_context(session), "errors": errors},
            status_code=422,
        )

    changed_keys = await save_settings(updates)

    telegram_restart_keys = {
        "telegram.bot_token",
        "telegram.chat_id",
        "telegram.enabled",
        "telegram.base_url",
    }
    if changed_keys & telegram_restart_keys:
        await restart_services()

    return RedirectResponse(url="/settings?saved", status_code=303)


@router.post("/settings/tokens")
async def create_token_route(
    request: FastAPIRequest,
    session: AsyncSessionDep,
    name: Annotated[ItemName, Form()],
) -> HTMLResponse:
    """Make an API token and show it once. The page is never cached.

    Args:
        request: The incoming request.
        session: The database session of the request.
        name: The name of the new token.

    Returns:
        The page that shows the token. The settings page with status 409 when the name
        is in use.
    """
    if (created := await create_api_token(session, name)) is None:
        return templates.TemplateResponse(
            request,
            "settings.html",
            {**await _page_context(session), "token_error": "That name is in use."},
            status_code=409,
        )
    response = templates.TemplateResponse(
        request,
        "token_created.html",
        {"active_page": "settings", "name": created.row.name, "token": created.token},
    )
    response.headers["Cache-Control"] = "no-store"
    return response


@router.post("/settings/tokens/{token_id}/revoke")
async def revoke_token_route(
    session: AsyncSessionDep, token_id: Annotated[DatabaseId, Path()]
) -> RedirectResponse:
    """Revoke an API token. Clients that use it get 401 at once.

    Args:
        session: The database session of the request.
        token_id: The ID of the token.

    Returns:
        A redirect to the token list.
    """
    await revoke_api_token(session, token_id)
    return RedirectResponse(url="/settings#api-tokens", status_code=303)


@router.post("/settings/passkeys/{passkey_id}/delete")
async def delete_passkey_route(
    session: AsyncSessionDep, passkey_id: Annotated[DatabaseId, Path()]
) -> RedirectResponse:
    """Delete a passkey. Open sessions stay signed in.

    Args:
        session: The database session of the request.
        passkey_id: The ID of the passkey.

    Returns:
        A redirect to the passkey list.
    """
    await delete_passkey(session, passkey_id)
    return RedirectResponse(url="/settings#passkeys", status_code=303)


@router.post("/settings/sessions/end")
async def end_sessions_route(session: AsyncSessionDep) -> RedirectResponse:
    """Sign out every browser, this one too.

    Args:
        session: The database session of the request.

    Returns:
        A redirect to the sign-in page. The response deletes the session cookie.
    """
    await end_all_web_sessions(session)
    response = RedirectResponse(url=LOGIN_PATH, status_code=303)
    response.delete_cookie(SESSION_COOKIE)
    return response


async def _page_context(session: AsyncSession) -> dict[str, object]:
    """Return the template values that every settings page render needs."""
    return {
        "active_page": "settings",
        "grouped_settings": get_grouped_settings(),
        "api_tokens": await list_api_tokens(session),
        "passkeys": await list_passkeys(session),
    }
