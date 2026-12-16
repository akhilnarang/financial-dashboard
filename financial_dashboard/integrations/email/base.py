"""Email provider base helpers."""

from pathlib import Path
from typing import NamedTuple, Protocol

from financial_dashboard.db import EmailSource, FetchRule

INITIAL_BACKFILL_DAYS = 90
JMAP_SESSION_URL = "https://api.fastmail.com/jmap/session"
FAILED_SPOOL_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "failed"
FAILED_SPOOL_MAX_AGE_DAYS = 7
# Without a timeout, a dropped connection blocks the poll forever.
NETWORK_TIMEOUT_SECONDS = 60


class FetchedEmail(NamedTuple):
    msg_id: str
    remote_id: str
    raw_bytes: bytes


class FetchSourceResult(NamedTuple):
    results_by_rule: dict[int, list[FetchedEmail]]
    fetch_ok: bool
    backfill_ready_rule_ids: set[int]


class EmailProvider(Protocol):
    async def fetch_source(
        self,
        source: EmailSource,
        rules: list[FetchRule],
        *,
        fetch_limit: int,
        existing_remote_ids: set[str],
    ) -> FetchSourceResult:
        """Fetch the new emails of one source for all its rules.

        Args:
            source: The email source. Its stored credentials open
                the mailbox.
            rules: The fetch rules of the source.
            fetch_limit: The maximum number of new emails to fetch
                per rule.
            existing_remote_ids: The provider IDs of the emails that
                are already stored. The provider does not fetch them
                again.

        Returns:
            The fetched emails per rule ID, a flag that tells if the
            fetch succeeded, and the IDs of the rules whose search
            completed.
        """
        ...


def get_provider(source: EmailSource) -> EmailProvider:
    """Return the provider client for the provider of an email source.

    Args:
        source: The email source.

    Returns:
        A Gmail or Fastmail provider. The function raises ``ValueError`` for any other
        provider.
    """
    # function-local: breaks cycle with integrations.email.imap_gmail and jmap_fastmail
    # (both providers import symbols from this module at top level).
    if source.provider == "gmail":
        from financial_dashboard.integrations.email.imap_gmail import GmailProvider

        return GmailProvider()
    if source.provider == "fastmail":
        from financial_dashboard.integrations.email.jmap_fastmail import (
            FastmailProvider,
        )

        return FastmailProvider()
    raise ValueError(f"unknown source kind: {source.provider}")
