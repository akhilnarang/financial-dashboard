"""Authentication for every request: API tokens and passkey web sessions.

A machine client sends ``Authorization: Bearer fd_...``. A browser signs in
with a passkey and then sends the session cookie. No route is open without one
of them, except the sign-in pages under ``/auth/`` and the static files.
"""

import datetime
import hashlib
import logging
import re
import secrets
from urllib.parse import quote, urlsplit

from sqlalchemy import delete, or_, select, update
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from starlette.requests import Request
from starlette.responses import JSONResponse, RedirectResponse, Response
from starlette.types import ASGIApp, Receive, Scope, Send

from financial_dashboard.db.models import ApiToken, WebSession, as_utc, utc_now

logger = logging.getLogger(__name__)

TOKEN_PREFIX = "fd_"
TOKEN_PATTERN = re.compile(r"fd_[A-Za-z0-9_-]{43}")
SESSION_COOKIE = "fd_session"
SESSION_TTL = datetime.timedelta(days=7)
SESSION_COOKIE_MAX_AGE = 400 * 24 * 3600
TOUCH_INTERVAL = datetime.timedelta(minutes=1)
PUBLIC_PREFIXES = ("/auth/", "/static/")
API_PREFIX = "/api/"
MCP_PATH = "/api/mcp"
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
SAME_SITE_VALUES = frozenset({"same-origin", "none"})
LOGIN_PATH = "/auth/login"


class AuthMiddleware:
    """Refuse every request that has no valid token or web session.

    The checks open their own short database session. The route's session
    must not start a transaction before the route runs, because
    ``POST /api/sms`` begins its own.

    Rules by path:

    - ``/api/mcp``: a bearer token only.
    - other ``/api/`` paths: a bearer token or a web session.
    - every other path: a web session. A page request without one goes to the
      sign-in page.

    A request that a web session authenticates must also be same-origin when
    its method can change state. The sign-in pages need that check too.
    """

    def __init__(
        self, app: ASGIApp, session_factory: async_sessionmaker[AsyncSession]
    ) -> None:
        """Wrap an ASGI app.

        Args:
            app: The app to protect.
            session_factory: Opens the short session for each check.
        """
        self.app = app
        self.session_factory = session_factory

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Run the checks, then the app or the refusal."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request = Request(scope)
        if (refusal := await self._refusal(request)) is not None:
            await refusal(scope, receive, send)
            return
        await self.app(scope, receive, send)

    async def _refusal(self, request: Request) -> Response | None:
        """Return the response that refuses this request, or None to allow it."""
        path = request.url.path
        unsafe = request.method not in SAFE_METHODS
        if path.startswith(PUBLIC_PREFIXES):
            if unsafe and not is_same_origin(request):
                return JSONResponse({"detail": "Cross-site request"}, status_code=403)
            return None
        is_api = path.startswith(API_PREFIX)
        async with self.session_factory() as session:
            if is_api and (token := _bearer_token(request)) is not None:
                return (
                    None if await api_token_is_valid(session, token) else _api_refusal()
                )
            if path == MCP_PATH or not await web_session_is_valid(
                session, request.cookies.get(SESSION_COOKIE)
            ):
                if is_api or unsafe:
                    return _api_refusal()
                target = quote(
                    request.url.path
                    + (f"?{request.url.query}" if request.url.query else "")
                )
                return RedirectResponse(f"{LOGIN_PATH}?next={target}", status_code=303)
        if unsafe and not is_same_origin(request):
            return JSONResponse({"detail": "Cross-site request"}, status_code=403)
        return None


def hash_secret(secret: str) -> str:
    """Return the SHA-256 hex digest of a token, session id or code.

    Args:
        secret: The random value. It is long enough that no salt is needed.

    Returns:
        The hex digest that the database stores.
    """
    return hashlib.sha256(secret.encode()).hexdigest()


def new_api_token() -> str:
    """Return a new random API token with the ``fd_`` prefix.

    Returns:
        The token text. Store only its hash.
    """
    return TOKEN_PREFIX + secrets.token_urlsafe(32)


def is_same_origin(request: Request) -> bool:
    """Tell if a browser request comes from a page of this site.

    ``Sec-Fetch-Site`` is the main check. An older browser sends only
    ``Origin``, so that must then match ``Host``.

    Args:
        request: The incoming request.

    Returns:
        True when the request is same-origin or typed by the user.
    """
    if (site := request.headers.get("sec-fetch-site")) is not None:
        return site in SAME_SITE_VALUES
    origin = request.headers.get("origin")
    return origin is not None and urlsplit(origin).netloc == request.headers.get("host")


async def api_token_is_valid(session: AsyncSession, token: str) -> bool:
    """Look up a bearer token and record its use.

    The ``last_used_at`` write is best-effort and happens at most once a
    minute, so a locked database never refuses a valid token.

    Args:
        session: A short session that only this check uses.
        token: The token from the ``Authorization`` header.

    Returns:
        True when the token belongs to a live row.
    """
    if TOKEN_PATTERN.fullmatch(token) is None:
        return False
    token_id = await session.scalar(
        select(ApiToken.id).where(ApiToken.token_hash == hash_secret(token))
    )
    if token_id is None:
        return False
    now = utc_now()
    try:
        await session.execute(
            update(ApiToken)
            .where(
                ApiToken.id == token_id,
                or_(
                    ApiToken.last_used_at.is_(None),
                    ApiToken.last_used_at < now - TOUCH_INTERVAL,
                ),
            )
            .values(last_used_at=now)
        )
        await session.commit()
    except OperationalError as exc:
        await session.rollback()
        logger.warning("Could not record API token use: %s", exc)
    return True


async def web_session_is_valid(session: AsyncSession, cookie: str | None) -> bool:
    """Check a session cookie and push its expiry forward.

    The expiry write is best-effort and happens at most once a minute.

    Args:
        session: A short session that only this check uses.
        cookie: The session cookie value, if the browser sent one.

    Returns:
        True when the cookie names a session that has not expired.
    """
    if not cookie:
        return False
    row = await session.scalar(
        select(WebSession).where(WebSession.token_hash == hash_secret(cookie))
    )
    now = utc_now()
    if row is None or as_utc(row.expires_at) <= now:
        return False
    if as_utc(row.expires_at) < now + SESSION_TTL - TOUCH_INTERVAL:
        row.expires_at = now + SESSION_TTL
        try:
            await session.commit()
        except OperationalError as exc:
            await session.rollback()
            logger.warning("Could not extend web session: %s", exc)
    return True


async def start_web_session(session: AsyncSession) -> str:
    """Add a web session row, drop expired ones, and return the new cookie.

    Args:
        session: The request session. The caller commits.

    Returns:
        The random cookie value. Only its hash is stored.
    """
    now = utc_now()
    await session.execute(delete(WebSession).where(WebSession.expires_at <= now))
    cookie = secrets.token_urlsafe(32)
    session.add(
        WebSession(token_hash=hash_secret(cookie), expires_at=now + SESSION_TTL)
    )
    return cookie


def set_session_cookie(response: Response, cookie: str) -> None:
    """Attach the session cookie to a response.

    The cookie lives longer than the session. The server-side expiry decides
    when the session ends, so each use can extend it.

    Args:
        response: The response that signs the browser in.
        cookie: The value from :func:`start_web_session`.
    """
    response.set_cookie(
        SESSION_COOKIE,
        cookie,
        max_age=SESSION_COOKIE_MAX_AGE,
        httponly=True,
        secure=True,
        samesite="lax",
    )


def _bearer_token(request: Request) -> str | None:
    """Return the bearer token from the ``Authorization`` header, if any."""
    scheme, _, value = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer":
        return None
    return value.strip()


def _api_refusal() -> Response:
    """Return the 401 that an API client gets without valid credentials."""
    return JSONResponse(
        {"detail": "Authentication required"},
        status_code=401,
        headers={"WWW-Authenticate": "Bearer"},
    )
