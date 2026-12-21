"""Create, change and delete fetch rules and email sources.

The web forms and the JSON API call these functions, so both paths store the
same values. A rule with a source takes the provider of the source.
"""

from typing import TypedDict

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from financial_dashboard.core.crypto import encrypt_credentials
from financial_dashboard.db import EmailSource, FetchRule

PROVIDERS = ("gmail", "fastmail")


class RuleChanges(TypedDict, total=False):
    """The rule fields to set. A missing key keeps the stored value.

    ``email_kind`` None lets the pipeline detect the kind.
    """

    bank: str
    sender: str | None
    subject: str | None
    folder: str | None
    source_id: int | None
    provider: str
    email_kind: str | None
    enabled: bool


class SourceChanges(TypedDict, total=False):
    """The source fields to set. A missing key keeps the stored value.

    ``credential_value`` is the plain app password or API token. A blank value
    keeps the stored credentials.
    """

    provider: str
    label: str
    account_identifier: str | None
    credential_value: str
    active: bool


async def create_rule(session: AsyncSession, changes: RuleChanges) -> FetchRule:
    """Create a fetch rule.

    Args:
        session: The database session. The function commits it.
        changes: The rule fields. ``bank`` is required.

    Returns:
        The new rule.
    """
    rule = FetchRule(provider="gmail", enabled=True)
    _set_rule_fields(rule, changes)
    rule.provider = await _rule_provider(session, changes, "gmail")
    session.add(rule)
    await session.commit()
    await session.refresh(rule)
    return rule


async def update_rule(
    session: AsyncSession, rule_id: int, changes: RuleChanges
) -> FetchRule | None:
    """Set the given fields of a fetch rule.

    Args:
        session: The database session. The function commits it.
        rule_id: The ID of the rule.
        changes: The fields to set.

    Returns:
        The rule, or None when no rule has the ID.
    """
    rule = await session.get(FetchRule, rule_id)
    if rule is None:
        return None
    _set_rule_fields(rule, changes)
    rule.provider = await _rule_provider(session, changes, rule.provider)
    await session.commit()
    await session.refresh(rule)
    return rule


async def delete_rule(
    session: AsyncSession, rule_id: int, *, dry_run: bool = False
) -> bool:
    """Delete a fetch rule.

    Args:
        session: The database session. A real delete commits it.
        rule_id: The ID of the rule.
        dry_run: Change nothing.

    Returns:
        True when a rule has the ID.
    """
    rule = await session.get(FetchRule, rule_id)
    if rule is None:
        return False
    if not dry_run:
        await session.delete(rule)
        await session.commit()
    return True


async def create_source(session: AsyncSession, changes: SourceChanges) -> EmailSource:
    """Create an email source with encrypted credentials.

    Args:
        session: The database session. The function commits it.
        changes: The source fields. ``provider``, ``label`` and
            ``credential_value`` are required.

    Returns:
        The new source.
    """
    source = EmailSource(credentials="", active=True)
    _set_source_fields(source, changes)
    session.add(source)
    await session.commit()
    await session.refresh(source)
    return source


async def update_source(
    session: AsyncSession, source_id: int, changes: SourceChanges
) -> EmailSource | None:
    """Set the given fields of an email source.

    Args:
        session: The database session. The function commits it.
        source_id: The ID of the source.
        changes: The fields to set.

    Returns:
        The source, or None when no source has the ID.
    """
    source = await session.get(EmailSource, source_id)
    if source is None:
        return None
    _set_source_fields(source, changes)
    await session.commit()
    await session.refresh(source)
    return source


async def delete_source(
    session: AsyncSession, source_id: int, *, dry_run: bool = False
) -> int | None:
    """Delete an email source. Its rules stay, without the link.

    Args:
        session: The database session. A real delete commits it.
        source_id: The ID of the source.
        dry_run: Count the linked rules and change nothing.

    Returns:
        The number of rules that lose the link, or None when no source has the
        ID.
    """
    source = await session.get(EmailSource, source_id)
    if source is None:
        return None
    linked = await session.scalar(
        select(func.count())
        .select_from(FetchRule)
        .where(FetchRule.source_id == source_id)
    )
    if not dry_run:
        await session.execute(
            update(FetchRule)
            .where(FetchRule.source_id == source_id)
            .values(source_id=None)
        )
        await session.delete(source)
        await session.commit()
    return linked or 0


def _set_rule_fields(rule: FetchRule, changes: RuleChanges) -> None:
    """Copy the given fields to a rule. Blank text is stored as None.

    Args:
        rule: The rule to change.
        changes: The fields to set.
    """
    if "bank" in changes:
        rule.bank = changes["bank"].strip()
    for field in ("sender", "subject", "folder"):
        if field in changes:
            setattr(rule, field, (changes[field] or "").strip() or None)
    if "source_id" in changes:
        rule.source_id = changes["source_id"] or None
    if "email_kind" in changes:
        rule.email_kind = changes["email_kind"]
    if "enabled" in changes:
        rule.enabled = changes["enabled"]


async def _rule_provider(
    session: AsyncSession, changes: RuleChanges, fallback: str
) -> str:
    """Choose the provider of a rule.

    Args:
        session: The database session.
        changes: The fields to set.
        fallback: The provider when the changes give none.

    Returns:
        The provider of the source, else the given provider, else the fallback.
    """
    if changes.get("source_id"):
        source = await session.get(EmailSource, changes["source_id"])
        if source is not None:
            return source.provider
    return (changes.get("provider") or "").strip() or fallback


def _set_source_fields(source: EmailSource, changes: SourceChanges) -> None:
    """Copy the given fields to a source. A new credential is encrypted.

    Gmail stores the account identifier with the app password as its login.

    Args:
        source: The source to change.
        changes: The fields to set.
    """
    if "provider" in changes:
        source.provider = changes["provider"].strip()
    if "label" in changes:
        source.label = changes["label"].strip()
    if "account_identifier" in changes:
        source.account_identifier = (
            changes["account_identifier"] or ""
        ).strip() or None
    if "active" in changes:
        source.active = changes["active"]
    secret = changes.get("credential_value", "").strip()
    if not secret:
        return
    if source.provider == "gmail":
        creds = {"user": source.account_identifier or "", "app_password": secret}
    elif source.provider == "fastmail":
        creds = {"token": secret}
    else:
        return
    source.credentials = encrypt_credentials(creds)
