"""Startup guard: fail fast when EMAIL_SOURCE_MASTER_KEY is unset but
encrypted data already exists.

Without the master key, get_fernet() mints an ephemeral key and any stored
secret becomes undecryptable after a restart. The guard refuses to boot in
that case unless ALLOW_EPHEMERAL_MASTER_KEY downgrades it to a warning.

All values here are fully synthetic.
"""

import pytest

import financial_dashboard.services.settings as settings_mod
from financial_dashboard.config import Settings
from financial_dashboard.db import Account, EmailSource, Setting
from financial_dashboard.services.settings import assert_master_key_or_no_secrets

pytestmark = pytest.mark.anyio


def _settings(*, master_key: str = "", allow_ephemeral: bool = False) -> Settings:
    return Settings(
        email_source_master_key=master_key,
        allow_ephemeral_master_key=allow_ephemeral,
    )


async def test_credentials_without_key_raises(session, monkeypatch):
    monkeypatch.setattr(settings_mod, "settings", _settings())
    session.add(
        EmailSource(
            provider="imap",
            label="Synthetic source",
            credentials="encrypted-blob",
        )
    )
    await session.commit()
    with pytest.raises(SystemExit):
        await assert_master_key_or_no_secrets(session)


async def test_only_secret_settings_trip_the_guard(session, monkeypatch):
    monkeypatch.setattr(settings_mod, "settings", _settings())
    # telegram.chat_id is not a secret. It must not trip the guard.
    session.add(Setting(key="telegram.chat_id", value="123456"))
    await session.commit()
    await assert_master_key_or_no_secrets(session)

    # telegram.bot_token is marked secret in SETTINGS_REGISTRY.
    session.add(Setting(key="telegram.bot_token", value="encrypted-token"))
    await session.commit()
    with pytest.raises(SystemExit):
        await assert_master_key_or_no_secrets(session)


async def test_key_set_or_allow_ephemeral_does_not_raise(session, monkeypatch):
    session.add(
        EmailSource(
            provider="imap",
            label="Synthetic source",
            credentials="encrypted-blob",
        )
    )
    session.add(Setting(key="telegram.bot_token", value="encrypted-token"))
    await session.commit()

    monkeypatch.setattr(
        settings_mod, "settings", _settings(master_key="synthetic-master-key")
    )
    await assert_master_key_or_no_secrets(session)

    monkeypatch.setattr(settings_mod, "settings", _settings(allow_ephemeral=True))
    await assert_master_key_or_no_secrets(session)


async def test_saved_statement_password_trips_the_guard(session, monkeypatch):
    monkeypatch.setattr(settings_mod, "settings", _settings())
    session.add(Account(bank="synthetic", label="Synthetic card", type="credit_card"))
    await session.commit()
    await assert_master_key_or_no_secrets(session)

    session.add(
        Account(
            bank="synthetic",
            label="Locked card",
            type="credit_card",
            statement_password="encrypted-password",
        )
    )
    await session.commit()
    with pytest.raises(SystemExit):
        await assert_master_key_or_no_secrets(session)
