"""Every route needs an API token or a passkey web session."""

import base64
import datetime
import hashlib
import json
import struct

import cbor2
import pytest
from unittest.mock import AsyncMock
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from financial_dashboard.core.auth import AuthMiddleware
from financial_dashboard.core.deps import get_session
from financial_dashboard.db import (
    ApiToken,
    SpentChallenge,
    Passkey,
    SmsMessage,
    WebSession,
)
from financial_dashboard.db.models import as_utc, utc_now
from financial_dashboard.services.auth import (
    create_api_token,
    revoke_api_token,
)
from scripts import auth as auth_cli
from tests.conftest import _API_ROUTER, _WEB_ROUTER, signed_in_headers

SAME_ORIGIN = {"Sec-Fetch-Site": "same-origin", "Origin": "http://test"}
SMS = {
    "bank": "HDFC",
    "sender": "VK-HDFCBK",
    "body": "Sent Rs.500 from A/c XX1234 to ...",
    "received_at": "2026-05-02T14:23:11+05:30",
}
ORIGIN = "http://test"


def _b64u(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


class SoftAuthenticator:
    """A synced passkey in software: an ES256 key with a sign count of zero."""

    def __init__(self) -> None:
        self.key = ec.generate_private_key(ec.SECP256R1())
        self.credential_id = b"\x01" * 32

    def _client_data(self, kind: str, challenge: str, origin: str) -> bytes:
        return json.dumps(
            {"type": kind, "challenge": challenge, "origin": origin}
        ).encode()

    def create(self, options: dict, origin: str = ORIGIN) -> dict:
        """Answer ``navigator.credentials.create`` with a "none" attestation."""
        numbers = self.key.public_key().public_numbers()
        cose_key = cbor2.dumps(
            {
                1: 2,
                3: -7,
                -1: 1,
                -2: numbers.x.to_bytes(32, "big"),
                -3: numbers.y.to_bytes(32, "big"),
            }
        )
        auth_data = (
            hashlib.sha256(options["rp"]["id"].encode()).digest()
            + bytes([0x45])
            + struct.pack(">I", 0)
            + bytes(16)
            + struct.pack(">H", len(self.credential_id))
            + self.credential_id
            + cose_key
        )
        attestation = cbor2.dumps({"fmt": "none", "attStmt": {}, "authData": auth_data})
        client_data = self._client_data("webauthn.create", options["challenge"], origin)
        return {
            "id": _b64u(self.credential_id),
            "rawId": _b64u(self.credential_id),
            "type": "public-key",
            "response": {
                "clientDataJSON": _b64u(client_data),
                "attestationObject": _b64u(attestation),
            },
            "clientExtensionResults": {},
        }

    def get(self, options: dict, origin: str = ORIGIN) -> dict:
        """Answer ``navigator.credentials.get`` with a signed assertion."""
        auth_data = (
            hashlib.sha256(options["rpId"].encode()).digest()
            + bytes([0x05])
            + struct.pack(">I", 0)
        )
        client_data = self._client_data("webauthn.get", options["challenge"], origin)
        signature = self.key.sign(
            auth_data + hashlib.sha256(client_data).digest(), ec.ECDSA(hashes.SHA256())
        )
        return {
            "id": _b64u(self.credential_id),
            "rawId": _b64u(self.credential_id),
            "type": "public-key",
            "response": {
                "clientDataJSON": _b64u(client_data),
                "authenticatorData": _b64u(auth_data),
                "signature": _b64u(signature),
            },
            "clientExtensionResults": {},
        }


@pytest.fixture
async def auth_client(session):
    """A client over the real routers behind the auth middleware."""
    app = FastAPI()
    app.add_middleware(
        AuthMiddleware,
        session_factory=async_sessionmaker(
            session.bind, class_=AsyncSession, expire_on_commit=False
        ),
    )

    async def _override_session():
        yield session

    app.dependency_overrides[get_session] = _override_session
    app.include_router(_API_ROUTER)
    app.include_router(_WEB_ROUTER)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as c:
        yield c


@pytest.mark.anyio
async def test_api_takes_a_live_token_and_refuses_every_other_credential(
    auth_client, session
):
    created = await create_api_token(session, "sms forwarder")
    assert created is not None
    bearer = {"Authorization": f"Bearer {created.token}"}
    basic = {"Authorization": "Basic " + base64.b64encode(b"admin:pass").decode()}

    allowed = await auth_client.get("/api/accounts", headers=bearer)
    ping = {"jsonrpc": "2.0", "id": 1, "method": "ping"}
    mcp = await auth_client.post("/api/mcp", headers=bearer, json=ping)
    mcp_missing = await auth_client.post("/api/mcp", json=ping)
    missing = await auth_client.get("/api/accounts")
    old_basic = await auth_client.get("/api/accounts", headers=basic)
    docs = await auth_client.get("/openapi.json")
    await session.refresh(created.row)
    await revoke_api_token(session, created.row.id)
    revoked = await auth_client.get("/api/accounts", headers=bearer)

    assert allowed.status_code == 200
    assert (mcp.status_code, mcp_missing.status_code) == (200, 401)
    assert created.row.last_used_at is not None
    assert (missing.status_code, missing.headers["www-authenticate"]) == (401, "Bearer")
    assert old_basic.status_code == 401
    assert docs.status_code == 303
    assert revoked.status_code == 401


@pytest.mark.anyio
async def test_sms_ingest_with_a_token_works_twice_in_a_row(auth_client, session):
    created = await create_api_token(session, "sms forwarder")
    assert created is not None
    bearer = {"Authorization": f"Bearer {created.token}"}

    first = await auth_client.post("/api/sms", json=SMS, headers=bearer)
    again = await auth_client.post("/api/sms", json=SMS, headers=bearer)

    assert (first.status_code, again.status_code) == (201, 204)
    assert len((await session.scalars(select(SmsMessage))).all()) == 1


@pytest.mark.anyio
async def test_web_session_opens_pages_and_refuses_cross_site_writes(
    auth_client, session
):
    created = await create_api_token(session, "mcp")
    assert created is not None
    cookie = await signed_in_headers(session)

    anonymous = await auth_client.get("/settings?x=1")
    token_only = await auth_client.get(
        "/settings", headers={"Authorization": f"Bearer {created.token}"}
    )
    page = await auth_client.get("/settings", headers=cookie)
    mcp = await auth_client.post(
        "/api/mcp", headers=cookie, json={"jsonrpc": "2.0", "id": 1, "method": "ping"}
    )
    cross_site = await auth_client.post(
        "/settings/tokens",
        data={"name": "evil"},
        headers={**cookie, "Sec-Fetch-Site": "cross-site"},
    )
    blank = await auth_client.post(
        "/settings/tokens", data={"name": "   "}, headers={**cookie, **SAME_ORIGIN}
    )
    minted = await auth_client.post(
        "/settings/tokens", data={"name": "scripts"}, headers={**cookie, **SAME_ORIGIN}
    )
    login_page = await auth_client.get(
        "/auth/login", params={"next": "/\t/evil.example"}
    )

    assert anonymous.status_code == 303
    assert anonymous.headers["location"] == "/auth/login?next=/settings%3Fx%3D1"
    assert token_only.status_code == 303
    assert page.status_code == 200
    assert mcp.status_code == 401
    assert cross_site.status_code == 403
    assert blank.status_code == 422
    assert 'data-next="/"' in login_page.text
    assert minted.status_code == 200
    assert minted.headers["cache-control"] == "no-store"
    names = {
        row.name: row.token_hash for row in await session.scalars(select(ApiToken))
    }
    assert set(names) == {"mcp", "scripts"}
    shown = minted.text.split('value="')[1].split('"')[0]
    assert shown.startswith("fd_")
    assert names["scripts"] == hashlib.sha256(shown.encode()).hexdigest()


@pytest.mark.anyio
async def test_web_session_slides_forward_until_it_expires(auth_client, session):
    cookie = await signed_in_headers(session)
    row = await session.scalar(select(WebSession))
    assert row is not None
    row.expires_at = utc_now() + datetime.timedelta(days=1)
    await session.commit()

    kept = await auth_client.get("/settings", headers=cookie)
    await session.refresh(row)
    extended = as_utc(row.expires_at) - utc_now()
    row.expires_at = utc_now() - datetime.timedelta(seconds=1)
    await session.commit()
    expired = await auth_client.get("/settings", headers=cookie)

    assert kept.status_code == 200
    assert extended > datetime.timedelta(days=6)
    assert expired.status_code == 303
    await signed_in_headers(session)
    assert len((await session.scalars(select(WebSession))).all()) == 1


async def _ceremony(client: AsyncClient, path: str, body: dict) -> tuple[dict, str]:
    """Start a ceremony and return its options and the challenge cookie header."""
    response = await client.post(path, json=body, headers=SAME_ORIGIN)
    assert response.status_code == 200, response.text
    return response.json(), f"fd_challenge={response.cookies['fd_challenge']}"


@pytest.mark.anyio
async def test_passkey_enrolls_with_a_one_time_code_and_then_signs_in(
    auth_client, session, monkeypatch, capsys
):
    authenticator = SoftAuthenticator()
    factory = async_sessionmaker(
        session.bind, class_=AsyncSession, expire_on_commit=False
    )
    monkeypatch.setattr(auth_cli, "init_db", AsyncMock())
    monkeypatch.setattr(auth_cli, "load_all_settings", AsyncMock())
    monkeypatch.setattr(auth_cli, "async_session", factory)
    status = await auth_cli._main(
        auth_cli._parser().parse_args(["enroll", "--origin", "https://dash.example/"])
    )
    link = capsys.readouterr().out.splitlines()[-1]
    prefix = "https://dash.example/auth/enroll#code="
    assert status == 0
    assert link.startswith(prefix)
    code = link.removeprefix(prefix)
    wrong_code = await auth_client.post(
        "/auth/enroll/options", json={"code": "wrong"}, headers=SAME_ORIGIN
    )
    odd_origin = await auth_client.post(
        "/auth/login/options",
        headers={"Sec-Fetch-Site": "same-origin", "Origin": "ftp://test"},
    )

    options, challenge = await _ceremony(
        auth_client, "/auth/enroll/options", {"code": code}
    )
    enrolled = await auth_client.post(
        "/auth/enroll/verify",
        json={"credential": authenticator.create(options), "name": "laptop"},
        headers={**SAME_ORIGIN, "Cookie": challenge},
    )
    spent = await auth_client.post(
        "/auth/enroll/options", json={"code": code}, headers=SAME_ORIGIN
    )

    options, challenge = await _ceremony(auth_client, "/auth/login/options", {})
    forged = authenticator.get(options)
    forged["response"]["signature"] = _b64u(b"\x30\x06\x02\x01\x01\x02\x01\x01")
    refused = await auth_client.post(
        "/auth/login/verify",
        json={"credential": forged},
        headers={**SAME_ORIGIN, "Cookie": challenge},
    )
    for _ in range(100):
        await auth_client.post("/auth/login/options", headers=SAME_ORIGIN)
    flood_rows = len((await session.scalars(select(SpentChallenge))).all())
    made_up = _b64u(b"\x02" * 49)
    unsigned = await auth_client.post(
        "/auth/login/verify",
        json={"credential": authenticator.get({**options, "challenge": made_up})},
        headers={**SAME_ORIGIN, "Cookie": f"fd_challenge={made_up}"},
    )
    options, challenge = await _ceremony(auth_client, "/auth/login/options", {})
    assertion = authenticator.get(options)
    signed_in = await auth_client.post(
        "/auth/login/verify",
        json={"credential": assertion},
        headers={**SAME_ORIGIN, "Cookie": challenge},
    )
    replayed = await auth_client.post(
        "/auth/login/verify",
        json={"credential": assertion},
        headers={**SAME_ORIGIN, "Cookie": challenge},
    )
    session_cookie = {"Cookie": f"fd_session={signed_in.cookies['fd_session']}"}
    page = await auth_client.get("/settings", headers=session_cookie)

    enroll = await auth_client.post(
        "/auth/enroll/options", json={}, headers={**SAME_ORIGIN, **session_cookie}
    )
    enroll_challenge = enroll.cookies["fd_challenge"]
    wrong_kind = await auth_client.post(
        "/auth/login/verify",
        json={
            "credential": authenticator.get({**options, "challenge": enroll_challenge})
        },
        headers={**SAME_ORIGIN, "Cookie": f"fd_challenge={enroll_challenge}"},
    )
    options, challenge = await _ceremony(auth_client, "/auth/login/options", {})
    later = utc_now() + datetime.timedelta(minutes=6)
    monkeypatch.setattr("financial_dashboard.services.auth.utc_now", lambda: later)
    too_late = await auth_client.post(
        "/auth/login/verify",
        json={"credential": authenticator.get(options)},
        headers={**SAME_ORIGIN, "Cookie": challenge},
    )
    options, challenge = await _ceremony(auth_client, "/auth/login/options", {})
    after_expiry = await auth_client.post(
        "/auth/login/verify",
        json={"credential": authenticator.get(options)},
        headers={**SAME_ORIGIN, "Cookie": challenge},
    )
    spent_rows = len((await session.scalars(select(SpentChallenge))).all())

    assert wrong_code.status_code == 403
    assert odd_origin.status_code == 403
    assert enrolled.status_code == 200
    assert "fd_session" in enrolled.cookies
    assert spent.status_code == 403
    assert refused.status_code == 403
    assert flood_rows == 1
    assert unsigned.status_code == 403
    assert signed_in.status_code == 200
    assert replayed.status_code == 403
    assert wrong_kind.status_code == 403
    assert too_late.status_code == 403
    assert after_expiry.status_code == 200
    assert spent_rows == 3, "an expired challenge's row must outlive the grace"
    assert page.status_code == 200
    passkey = await session.scalar(select(Passkey))
    assert passkey is not None
    await session.refresh(passkey)
    assert (passkey.name, passkey.rp_id) == ("laptop", "test")
    assert passkey.last_used_at is not None
