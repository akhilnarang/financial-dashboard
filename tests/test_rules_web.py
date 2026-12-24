import re

import pytest
from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from financial_dashboard.core.crypto import decrypt_credentials
from financial_dashboard.db.models import EmailSource, FetchRule

pytestmark = pytest.mark.anyio

BASE_FORM = {"bank": "hdfc", "sender": "alerts@example.com", "enabled": "true"}


async def _only_rule(session: AsyncSession) -> FetchRule:
    rule = (await session.execute(select(FetchRule))).scalar_one()
    await session.refresh(rule)
    return rule


async def test_create_sets_email_kind_and_pages_show_it(
    client: AsyncClient, session: AsyncSession
) -> None:
    """The kind set on create is stored, listed, and preselected on the edit page."""
    resp = await client.post("/rules", data={**BASE_FORM, "email_kind": "cc_statement"})
    assert resp.status_code == 303
    rule = await _only_rule(session)
    assert rule.email_kind == "cc_statement"

    listing = await client.get("/rules")
    assert listing.status_code == 200
    rule_rows = listing.text.split("<tbody>")[1]
    assert "Card statement" in rule_rows

    edit = await client.get(f"/rules/{rule.id}/edit")
    assert edit.status_code == 200
    kind_select = edit.text.split('name="email_kind"')[1].split("</select>")[0]
    selected = re.findall(r'<option value="(\w+)"[^>]*\bselected\b', kind_select)
    assert selected == ["cc_statement"]


async def test_edit_changes_clears_and_preserves_email_kind(
    client: AsyncClient, session: AsyncSession
) -> None:
    """A kind in the form replaces the value. "auto" clears it. No field keeps it."""
    session.add(FetchRule(provider="gmail", bank="hdfc", email_kind="cc_statement"))
    await session.commit()
    rule = await _only_rule(session)
    url = f"/rules/{rule.id}/edit"

    for missing in ({}, {"email_kind": ""}):
        sender = f"alerts{len(missing)}@example.com"
        form = {**BASE_FORM, "sender": sender, **missing}
        assert (await client.post(url, data=form)).status_code == 303
        rule = await _only_rule(session)
        assert (rule.sender, rule.email_kind) == (sender, "cc_statement")

    await client.post(url, data={**BASE_FORM, "email_kind": "bank_statement"})
    assert (await _only_rule(session)).email_kind == "bank_statement"

    await client.post(url, data={**BASE_FORM, "email_kind": "auto"})
    assert (await _only_rule(session)).email_kind is None


async def test_unknown_email_kind_is_rejected(
    client: AsyncClient, session: AsyncSession
) -> None:
    session.add(FetchRule(provider="gmail", bank="hdfc", email_kind="cc_statement"))
    await session.commit()
    rule = await _only_rule(session)

    edit = await client.post(
        f"/rules/{rule.id}/edit", data={**BASE_FORM, "email_kind": "bogus"}
    )
    create = await client.post("/rules", data={**BASE_FORM, "email_kind": "bogus"})

    assert edit.status_code == 422
    assert create.status_code == 422
    assert (await _only_rule(session)).email_kind == "cc_statement"


async def test_api_rule_and_source_writes_match_the_web_forms(
    client: AsyncClient, session: AsyncSession
):
    source = await client.post(
        "/api/sources",
        json={
            "provider": "gmail",
            "label": "Mail",
            "account_identifier": "box@example.com",
            "credential_value": "app-pw-1",
        },
    )
    assert source.status_code == 201, source.text
    assert "app-pw-1" not in source.text
    source_id = source.json()["id"]
    stored = await session.get(EmailSource, source_id)
    assert decrypt_credentials(stored.credentials) == {
        "user": "box@example.com",
        "app_password": "app-pw-1",
    }

    # A refused write never echoes the credential.
    for method, url, body in (
        ("PATCH", f"/api/sources/{source_id}", {"label": None}),
        ("PATCH", f"/api/sources/{source_id}", {"account_identifier": None}),
        ("PATCH", f"/api/sources/{source_id}", {"credential_value": "   "}),
        ("POST", "/api/sources", {"provider": "gmail"}),
        (
            "POST",
            "/api/sources",
            {"provider": "gmail", "credential_value": ["app-pw-2"]},
        ),
    ):
        body.setdefault("credential_value", "app-pw-2")
        refused = await client.request(method, url, json=body)
        assert refused.status_code == 422
        assert "app-pw-2" not in refused.text
    # A new mailbox is also the new Gmail login.
    await client.patch(
        f"/api/sources/{source_id}", json={"account_identifier": "new@example.com"}
    )
    await session.refresh(stored)
    assert decrypt_credentials(stored.credentials) == {
        "user": "new@example.com",
        "app_password": "app-pw-1",
    }
    # A rename does not read the credentials, so a lost key does not stop it.
    stored.credentials = "not-a-token"
    await session.commit()
    renamed = await client.patch(
        f"/api/sources/{source_id}",
        json={"label": "Renamed", "account_identifier": "new@example.com"},
    )
    assert (renamed.status_code, renamed.json()["label"]) == (200, "Renamed")

    rule = await client.post(
        "/api/rules",
        json={"bank": "hdfc", "sender": "alerts@example.com", "source_id": source_id},
    )
    assert rule.status_code == 201, rule.text
    assert (rule.json()["provider"], rule.json()["email_kind"]) == ("gmail", None)
    unknown = await client.post("/api/rules", json={"bank": "hdfc", "source_id": 999})
    assert unknown.status_code == 404

    # A partial update keeps every field it does not send.
    path = f"/api/rules/{rule.json()['id']}"
    paused = await client.patch(path, json={"enabled": False})
    assert (paused.json()["enabled"], paused.json()["sender"]) == (
        False,
        "alerts@example.com",
    )
    assert (await client.patch(path, json={"bank": None})).status_code == 422
    # A rule with a source keeps the provider of the source.
    kept = await client.patch(path, json={"provider": "fastmail"})
    assert kept.json()["provider"] == "gmail"

    # A source delete is a dry run by default. Its rules stay without the link.
    source_path = f"/api/sources/{source_id}"
    preview = await client.delete(source_path)
    assert preview.json()["unlinked_rules"] == 1
    assert [s["id"] for s in (await client.get("/api/sources")).json()] == [source_id]
    gone = await client.delete(source_path, params={"dry_run": "false"})
    assert gone.headers["cache-control"] == "no-store"
    assert [r["source_id"] for r in (await client.get("/api/rules")).json()] == [None]

    assert (await client.delete(path, params={"dry_run": "false"})).json()["deleted"]
    assert (await client.delete(path)).status_code == 404
