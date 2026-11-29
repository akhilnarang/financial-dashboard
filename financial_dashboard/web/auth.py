"""Passkey sign-in, enrollment and sign-out pages under ``/auth/``.

The auth middleware lets these paths through without a session, so each
route that needs one checks it here.
"""

from typing import Annotated

from fastapi import APIRouter, Body, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from pydantic import JsonValue

from financial_dashboard.core.auth import (
    LOGIN_PATH,
    SESSION_COOKIE,
    set_session_cookie,
    start_web_session,
    web_session_is_valid,
)
from financial_dashboard.core.deps import AsyncSessionDep
from financial_dashboard.core.templating import get_templates
from financial_dashboard.services.auth import (
    CHALLENGE_COOKIE,
    CHALLENGE_TTL_SECONDS,
    Ceremony,
    RelyingParty,
    challenge_slots_left,
    end_web_session,
    finish_enrollment,
    finish_sign_in,
    relying_party,
    start_enrollment,
    start_sign_in,
)

templates = get_templates()
router = APIRouter(prefix="/auth")


@router.get("/login", response_class=HTMLResponse)
async def login_page(request: Request, next: Annotated[str, Query()] = "/"):
    """Show the passkey sign-in button."""
    return templates.TemplateResponse(
        request, "auth_login.html", {"next": _safe_next(next), "hide_nav": True}
    )


@router.post("/login/options")
async def login_options(request: Request, session: AsyncSessionDep) -> Response:
    """Return the options for ``navigator.credentials.get``."""
    if (rp := _rp(request)) is None:
        return _refused()
    if not await challenge_slots_left(session):
        return _busy()
    return _ceremony_response(await start_sign_in(session, rp))


@router.post("/login/verify")
async def login_verify(
    request: Request,
    session: AsyncSessionDep,
    credential: Annotated[dict[str, JsonValue], Body(embed=True)],
) -> Response:
    """Check the passkey assertion and sign the browser in."""
    rp = _rp(request)
    if rp is None or not await finish_sign_in(
        session, rp, request.cookies.get(CHALLENGE_COOKIE), credential
    ):
        return _refused()
    cookie = await start_web_session(session)
    await session.commit()
    response = JSONResponse({"ok": True})
    set_session_cookie(response, cookie)
    response.delete_cookie(CHALLENGE_COOKIE, path="/auth")
    return response


@router.get("/enroll", response_class=HTMLResponse)
async def enroll_page(request: Request, session: AsyncSessionDep):
    """Show the form that adds a passkey."""
    signed_in = await web_session_is_valid(session, request.cookies.get(SESSION_COOKIE))
    return templates.TemplateResponse(
        request, "auth_enroll.html", {"signed_in": signed_in, "hide_nav": not signed_in}
    )


@router.post("/enroll/options")
async def enroll_options(
    request: Request,
    session: AsyncSessionDep,
    code: Annotated[str | None, Body(embed=True)] = None,
) -> Response:
    """Return the options for ``navigator.credentials.create``."""
    if (rp := _rp(request)) is None:
        return _refused()
    if not await challenge_slots_left(session):
        return _busy()
    signed_in = await web_session_is_valid(session, request.cookies.get(SESSION_COOKIE))
    if (ceremony := await start_enrollment(session, rp, code, signed_in)) is None:
        return _refused()
    return _ceremony_response(ceremony)


@router.post("/enroll/verify")
async def enroll_verify(
    request: Request,
    session: AsyncSessionDep,
    credential: Annotated[dict[str, JsonValue], Body()],
    name: Annotated[str, Body(min_length=1, max_length=100)],
) -> Response:
    """Store the new passkey. A browser that was not signed in is signed in now."""
    rp = _rp(request)
    signed_in = await web_session_is_valid(session, request.cookies.get(SESSION_COOKIE))
    if rp is None or not await finish_enrollment(
        session,
        rp,
        request.cookies.get(CHALLENGE_COOKIE),
        credential,
        name.strip(),
        signed_in,
    ):
        return _refused()
    response = JSONResponse({"ok": True})
    if not signed_in:
        cookie = await start_web_session(session)
        await session.commit()
        set_session_cookie(response, cookie)
    response.delete_cookie(CHALLENGE_COOKIE, path="/auth")
    return response


@router.post("/logout")
async def logout(request: Request, session: AsyncSessionDep) -> Response:
    """Sign this browser out."""
    if cookie := request.cookies.get(SESSION_COOKIE):
        await end_web_session(session, cookie)
    response = RedirectResponse(LOGIN_PATH, status_code=303)
    response.delete_cookie(SESSION_COOKIE)
    return response


def _rp(request: Request) -> RelyingParty | None:
    """Return the relying party for the page that sent this request."""
    return relying_party(request.headers.get("origin"), request.headers.get("host"))


def _ceremony_response(ceremony: Ceremony) -> Response:
    """Send the ceremony options and set the challenge cookie."""
    response = Response(ceremony.options_json, media_type="application/json")
    response.headers["Cache-Control"] = "no-store"
    response.set_cookie(
        CHALLENGE_COOKIE,
        ceremony.challenge_cookie,
        max_age=CHALLENGE_TTL_SECONDS,
        path="/auth",
        httponly=True,
        secure=True,
        samesite="strict",
    )
    return response


def _refused() -> Response:
    """Return the one refusal for every failed ceremony step."""
    return JSONResponse({"detail": "Passkey check failed"}, status_code=403)


def _busy() -> Response:
    """Return the refusal for a ceremony start while too many are open."""
    return JSONResponse(
        {"detail": "Too many sign-in attempts. Try again in a few minutes."},
        status_code=429,
        headers={"Retry-After": "60"},
    )


def _safe_next(target: str) -> str:
    """Keep a redirect target on this site. Refuse ``//host`` and full URLs."""
    if not target.startswith("/") or target.startswith("//") or "\\" in target:
        return "/"
    return target
