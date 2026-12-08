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
    """Make an API token and show it once. The page is never cached."""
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
    """Revoke an API token. Clients that use it get 401 at once."""
    await revoke_api_token(session, token_id)
    return RedirectResponse(url="/settings#api-tokens", status_code=303)


@router.post("/settings/passkeys/{passkey_id}/delete")
async def delete_passkey_route(
    session: AsyncSessionDep, passkey_id: Annotated[DatabaseId, Path()]
) -> RedirectResponse:
    """Delete a passkey. Open sessions stay signed in."""
    await delete_passkey(session, passkey_id)
    return RedirectResponse(url="/settings#passkeys", status_code=303)


@router.post("/settings/sessions/end")
async def end_sessions_route(session: AsyncSessionDep) -> RedirectResponse:
    """Sign out every browser, this one too."""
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
