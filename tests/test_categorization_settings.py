import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from financial_dashboard.config import get_fernet
from financial_dashboard.db import Setting
from financial_dashboard.services import settings as settings_mod
from financial_dashboard.services.settings import (
    get_grouped_settings,
    get_redact_name_tokens,
    get_self_identifier_tokens,
    parse_form_updates,
)


def test_self_and_redact_name_tokens(monkeypatch):
    monkeypatch.setitem(
        settings_mod._cache, "categorization.self_identifiers", "alex, doe"
    )
    monkeypatch.setitem(
        settings_mod._cache, "categorization.hidden_identifiers", "doe, bob"
    )
    assert get_self_identifier_tokens() == ("alex", "doe")
    monkeypatch.setitem(settings_mod._cache, "categorization.family_payers", "bob, pat")
    tokens = get_redact_name_tokens()
    assert tokens.count("doe") == 1
    assert tokens.count("bob") == 1
    assert set(tokens) == {"alex", "doe", "bob", "pat"}


def test_vocab_version_is_internal_and_not_form_editable():
    # internal counter: never rendered in the settings UI, never set via the form
    grouped = get_grouped_settings()
    rendered = {row["key"] for rows in grouped.values() for row in rows}
    assert "category_vocab_version" not in rendered
    # a (stale) form value for it must NOT produce an update that could roll it back
    updates, _ = parse_form_updates({"category_vocab_version": "1"})
    assert "category_vocab_version" not in updates


def test_api_keys_are_masked_and_kept_on_blank_post(monkeypatch):
    key = "openai.api_key"
    monkeypatch.setitem(settings_mod._cache, key, "sk-test-secret")
    rows = {r["key"]: r for rs in get_grouped_settings().values() for r in rs}
    assert rows[key]["value"] == ""
    assert rows[key]["is_set"] is True
    # a blank secret field must not clear the stored key
    updates, _ = parse_form_updates({key: ""})
    assert key not in updates


def test_reasoning_effort_accepts_a_valid_level_or_empty_and_rejects_a_typo():
    for value in ("medium", ""):
        updates, errors = parse_form_updates({"openai.reasoning_effort": value})
        assert errors == []
        assert updates["openai.reasoning_effort"] == value
    # A typo would fail every categorization call, so reject it on save.
    updates, errors = parse_form_updates({"openai.reasoning_effort": "meduim"})
    assert errors
    assert "openai.reasoning_effort" not in updates


@pytest.mark.anyio
async def test_api_settings_patch_changes_only_the_sent_keys(
    client, session, monkeypatch
):
    monkeypatch.setattr(
        settings_mod,
        "_cache",
        {"categorization.enabled": "true", "telegram.chat_id": "1"},
    )
    monkeypatch.setattr(
        settings_mod,
        "async_session",
        async_sessionmaker(session.bind, class_=AsyncSession, expire_on_commit=False),
    )
    restarts = []

    async def _restart():
        restarts.append(True)

    monkeypatch.setattr(settings_mod, "restart_services", _restart)

    # One bad value saves nothing, and the error never echoes the secret.
    refused = await client.patch(
        "/api/settings",
        json={"values": {"openai.api_key": "sk-new", "categorization.enabled": "yes"}},
    )
    assert refused.status_code == 422
    assert refused.headers["cache-control"] == "no-store"
    assert "sk-new" not in refused.text
    # A number is not text, and a list holds only numbers.
    for bad in (
        {"values": {"openai.model": 0}},
        {"values": {"telegram.reminder_days_before": ["3", "1"]}},
        {"values": {"telegram.reminder_days_before": ""}},
        {"values": ["sk-new"]},
        # An API token must not send the LLM key to another host.
        {"values": {"openai.base_url": "https://llm.example"}},
    ):
        refused = await client.patch("/api/settings", json=bad)
        assert refused.status_code == 422
        assert refused.headers["cache-control"] == "no-store"
        assert "sk-new" not in refused.text
    assert "openai.api_key" not in settings_mod._cache

    saved = await client.patch(
        "/api/settings",
        json={
            "values": {
                "openai.api_key": "sk-new",
                "telegram.enabled": True,
                "telegram.reminder_days_before": [3, 1],
            }
        },
    )
    assert saved.status_code == 200, saved.text
    assert "sk-new" not in saved.text
    assert saved.json()["changed"] == [
        "openai.api_key",
        "telegram.enabled",
        "telegram.reminder_days_before",
    ]
    rows = {row["key"]: row for row in saved.json()["settings"]}
    # A boolean that is not sent keeps its value.
    assert rows["categorization.enabled"]["value"] == "true"
    assert (rows["openai.api_key"]["value"], rows["openai.api_key"]["is_set"]) == (
        None,
        True,
    )
    assert rows["telegram.reminder_days_before"]["value"] == "[3, 1]"
    stored = await session.get(Setting, "openai.api_key")
    assert get_fernet().decrypt(stored.value.encode()) == b"sk-new"
    assert restarts == [True]
