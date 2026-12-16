"""Application factory for financial-dashboard."""

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from financial_dashboard.api import get_router as get_api_router
from financial_dashboard.config import settings
from financial_dashboard.core import deps
from financial_dashboard.core.auth import AuthMiddleware
from financial_dashboard.db import async_session, engine, init_db
from financial_dashboard.services.fetch import FetchService
from financial_dashboard.services.settings import (
    assert_master_key_or_no_secrets,
    start_services,
    stop_services,
)
from financial_dashboard.services.transaction_attachments import attachment_root
from financial_dashboard.web import get_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("telegram").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    """Run the startup and shutdown steps of the application.

    Startup prepares the database, refuses to continue when encrypted data exists
    without a master key, starts the background services and starts the email poll loop.
    Shutdown stops them and closes the engine.

    Args:
        app: The application. Its state receives the fetch service.

    Yields:
        Nothing. The application serves requests while the context is open.
    """
    logger.info("Initializing database...")
    await init_db()
    attachment_root()
    logger.info("Database ready")

    # Refuse to boot with no master key if encrypted data already exists,
    # otherwise an ephemeral key would silently orphan those secrets.
    async with async_session() as session:
        await assert_master_key_or_no_secrets(session)

    await start_services()
    fetch_service = FetchService()
    app.state.fetch_service = fetch_service
    await fetch_service.start_poll_loop()

    if removed := settings.removed_keys_set:
        logger.warning("%s do nothing now. Remove them from .env.", ", ".join(removed))
        if set(removed) & {"AUTH_USERNAME", "AUTH_PASSWORD", "MCP_TOKEN"}:
            logger.warning("Use passkeys for the web and API tokens for clients.")

    yield

    await fetch_service.stop_poll_loop()
    await stop_services()
    await engine.dispose()


def create_app() -> FastAPI:
    """Build the application with its auth middleware, static files and routers.

    Returns:
        The application, ready to serve.
    """
    app = FastAPI(title="Ledger", lifespan=lifespan)
    app.add_middleware(AuthMiddleware, session_factory=deps.async_session)
    app.mount(
        "/static",
        StaticFiles(directory=Path(__file__).resolve().parent / "static"),
        name="static",
    )
    app.include_router(get_api_router())
    app.include_router(get_router())
    return app
