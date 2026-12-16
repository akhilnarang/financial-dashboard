"""Email source service helpers."""

import asyncio
import imaplib

from sqlalchemy.ext.asyncio import AsyncSession

from financial_dashboard.core.crypto import decrypt_credentials
from financial_dashboard.db import EmailSource
from financial_dashboard.integrations.email.base import NETWORK_TIMEOUT_SECONDS
from financial_dashboard.integrations.email.jmap_fastmail import open_jmap_session
from financial_dashboard.schemas.sources import SourceTestResponse


class SourceNotFoundError(Exception):
    """Raised when a source_id doesn't resolve to a row."""


def _test_gmail(user: str, password: str) -> str:
    conn = imaplib.IMAP4_SSL("imap.gmail.com", timeout=NETWORK_TIMEOUT_SECONDS)
    conn.login(user, password)
    conn.logout()
    return f"Gmail IMAP login successful for {user}"


def _test_fastmail(token: str) -> str:
    session = open_jmap_session(token)
    return f"Fastmail JMAP session OK (account: {session.account_id})"


async def test_source_connectivity(
    session: AsyncSession,
    source_id: int,
) -> SourceTestResponse:
    """Check that the stored credentials of an email source can log in.

    Args:
        session: The database session to read the source from.
        source_id: The id of the email source.

    Returns:
        A success flag with a message from the provider, or an error text. A
        failed login is a result, not an exception.

    Raises:
        SourceNotFoundError: The source does not exist.
    """
    source = await session.get(EmailSource, source_id)
    if not source:
        raise SourceNotFoundError(f"Source {source_id} not found")
    provider = source.provider
    encrypted_credentials = source.credentials

    try:
        creds = decrypt_credentials(encrypted_credentials)
    except Exception as exc:
        return SourceTestResponse(ok=False, error=f"Decryption failed: {exc}")

    if provider == "gmail":
        user = creds.get("user", "")
        password = creds.get("app_password", "")
        if not user or not password:
            return SourceTestResponse(
                ok=False, error="Missing user or app_password in credentials"
            )
        try:
            message = await asyncio.to_thread(_test_gmail, user, password)
            return SourceTestResponse(ok=True, message=message)
        except Exception as exc:
            return SourceTestResponse(ok=False, error=f"Gmail test failed: {exc}")

    if provider == "fastmail":
        token = creds.get("token", "")
        if not token:
            return SourceTestResponse(ok=False, error="Missing token in credentials")
        try:
            message = await asyncio.to_thread(_test_fastmail, token)
            return SourceTestResponse(ok=True, message=message)
        except Exception as exc:
            return SourceTestResponse(ok=False, error=f"Fastmail test failed: {exc}")

    return SourceTestResponse(ok=False, error=f"Unknown provider: {provider}")
