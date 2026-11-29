"""API tokens, passkeys and the WebAuthn sign-in ceremonies."""

import datetime
import secrets
from typing import Literal, NamedTuple, cast
from urllib.parse import urlsplit

from pydantic import JsonValue, ValidationError
from sqlalchemy import CursorResult, delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from webauthn import (
    generate_authentication_options,
    generate_registration_options,
    options_to_json,
    verify_authentication_response,
    verify_registration_response,
)
from webauthn.helpers import base64url_to_bytes, bytes_to_base64url
from webauthn.helpers.exceptions import WebAuthnException
from webauthn.helpers.structs import (
    AuthenticatorSelectionCriteria,
    PublicKeyCredentialDescriptor,
    ResidentKeyRequirement,
    UserVerificationRequirement,
)

from financial_dashboard.core.auth import hash_secret, new_api_token
from financial_dashboard.db.models import (
    ApiToken,
    AuthChallenge,
    EnrollmentCode,
    Passkey,
    WebSession,
    as_utc,
    utc_now,
)

RP_NAME = "Ledger"
USER_NAME = "owner"
USER_ID = b"ledger-owner"
CHALLENGE_COOKIE = "fd_challenge"
CHALLENGE_TTL_SECONDS = 300
CHALLENGE_TTL = datetime.timedelta(seconds=CHALLENGE_TTL_SECONDS)
MAX_LIVE_CHALLENGES = 50
ENROLLMENT_TTL = datetime.timedelta(minutes=15)

type ChallengeKind = Literal["enroll", "login"]


class CreatedToken(NamedTuple):
    """A new API token. ``token`` is the only copy of the secret."""

    row: ApiToken
    token: str


class Ceremony(NamedTuple):
    """The options a browser needs, and the cookie that names the challenge."""

    options_json: str
    challenge_cookie: str


class SpentChallenge(NamedTuple):
    """A challenge that a ceremony step has just used up."""

    challenge: bytes
    enrollment_id: int | None


class RelyingParty(NamedTuple):
    """The origin a browser signs for and the RP ID that the passkey is bound to."""

    origin: str
    rp_id: str


async def create_api_token(session: AsyncSession, name: str) -> CreatedToken | None:
    """Make a named API token.

    Args:
        session: The session to write with. This function commits.
        name: A unique, user-chosen name, such as "sms forwarder".

    Returns:
        The row and the plain token, or None when the name is taken.
    """
    token = new_api_token()
    row = ApiToken(name=name, token_hash=hash_secret(token))
    session.add(row)
    try:
        await session.commit()
    except IntegrityError:
        await session.rollback()
        return None
    return CreatedToken(row, token)


async def list_api_tokens(session: AsyncSession) -> list[ApiToken]:
    """Return every API token row, oldest first."""
    return list((await session.scalars(select(ApiToken).order_by(ApiToken.id))).all())


async def revoke_api_token(session: AsyncSession, token_id: int) -> bool:
    """Delete an API token so it stops working at once.

    Args:
        session: The session to write with. This function commits.
        token_id: The row id.

    Returns:
        True when a row was deleted.
    """
    result = await session.execute(delete(ApiToken).where(ApiToken.id == token_id))
    await session.commit()
    return bool(cast(CursorResult, result).rowcount)


async def list_passkeys(session: AsyncSession) -> list[Passkey]:
    """Return every passkey row, oldest first."""
    return list((await session.scalars(select(Passkey).order_by(Passkey.id))).all())


async def delete_passkey(session: AsyncSession, passkey_id: int) -> None:
    """Delete a passkey so it can no longer sign in.

    Args:
        session: The session to write with. This function commits.
        passkey_id: The row id.
    """
    await session.execute(delete(Passkey).where(Passkey.id == passkey_id))
    await session.commit()


async def end_all_web_sessions(session: AsyncSession) -> None:
    """Sign out every browser.

    Args:
        session: The session to write with. This function commits.
    """
    await session.execute(delete(WebSession))
    await session.commit()


async def end_web_session(session: AsyncSession, cookie: str) -> None:
    """Sign out the browser that holds this cookie.

    Args:
        session: The session to write with. This function commits.
        cookie: The session cookie value.
    """
    await session.execute(
        delete(WebSession).where(WebSession.token_hash == hash_secret(cookie))
    )
    await session.commit()


async def create_enrollment_code(session: AsyncSession) -> str:
    """Make a one-time code that lets a browser add a passkey.

    Expired codes are removed at the same time.

    Args:
        session: The session to write with. This function commits.

    Returns:
        The plain code. Only its hash is stored.
    """
    now = utc_now()
    await session.execute(
        delete(EnrollmentCode).where(EnrollmentCode.expires_at <= now)
    )
    code = secrets.token_urlsafe(16)
    session.add(
        EnrollmentCode(code_hash=hash_secret(code), expires_at=now + ENROLLMENT_TTL)
    )
    await session.commit()
    return code


def relying_party(origin: str | None, host: str | None) -> RelyingParty | None:
    """Derive the relying party from the page that runs the ceremony.

    The browser sets ``Origin``, and it must name this host. The RP ID is its
    host name, so a passkey works only on the host name it was made on.

    Args:
        origin: The ``Origin`` header.
        host: The ``Host`` header.

    Returns:
        The relying party, or None when the origin is missing or foreign.
    """
    if origin is None:
        return None
    parts = urlsplit(origin)
    if parts.hostname is None or (host is not None and parts.netloc != host):
        return None
    return RelyingParty(origin, parts.hostname)


async def start_enrollment(
    session: AsyncSession,
    rp: RelyingParty,
    code: str | None,
    signed_in: bool,
) -> Ceremony | None:
    """Begin adding a passkey.

    A signed-in browser needs no code. Otherwise the code from the CLI must be
    live.

    Args:
        session: The request session.
        rp: The relying party of the page.
        code: The one-time code, if the user typed one.
        signed_in: True when the browser has a valid web session.

    Returns:
        The ceremony, or None when the code is missing, wrong or expired.
    """
    enrollment_id = None
    if not signed_in:
        if (
            not code
            or (row := await _live_enrollment(session, hash_secret(code))) is None
        ):
            return None
        enrollment_id = row.id
    existing = await list_passkeys(session)
    options = generate_registration_options(
        rp_id=rp.rp_id,
        rp_name=RP_NAME,
        user_name=USER_NAME,
        user_id=USER_ID,
        authenticator_selection=AuthenticatorSelectionCriteria(
            resident_key=ResidentKeyRequirement.REQUIRED,
            user_verification=UserVerificationRequirement.REQUIRED,
        ),
        exclude_credentials=[
            PublicKeyCredentialDescriptor(id=base64url_to_bytes(p.credential_id))
            for p in existing
            if p.rp_id == rp.rp_id
        ],
    )
    cookie = await _issue_challenge(session, options.challenge, "enroll", enrollment_id)
    return Ceremony(options_to_json(options), cookie)


async def finish_enrollment(
    session: AsyncSession,
    rp: RelyingParty,
    challenge_cookie: str | None,
    credential: dict[str, JsonValue],
    name: str,
    signed_in: bool,
) -> bool:
    """Verify a new passkey and store it.

    The challenge is spent first, so a replayed request fails. The one-time
    code is spent with the new row, so it cannot add a second passkey.

    Args:
        session: The request session. This function commits.
        rp: The relying party of the page.
        challenge_cookie: The cookie from :func:`start_enrollment`.
        credential: The browser's ``PublicKeyCredential`` as JSON.
        name: A label for the passkey, such as "laptop".
        signed_in: True when the browser has a valid web session.

    Returns:
        True when the passkey was stored.
    """
    if (spent := await _spend_challenge(session, challenge_cookie, "enroll")) is None:
        return False
    if not signed_in and spent.enrollment_id is None:
        return False
    try:
        verified = verify_registration_response(
            credential=credential,
            expected_challenge=spent.challenge,
            expected_rp_id=rp.rp_id,
            expected_origin=rp.origin,
            require_user_verification=True,
        )
    except WebAuthnException, ValidationError:
        return False
    if not signed_in:
        result = await session.execute(
            delete(EnrollmentCode).where(
                EnrollmentCode.id == spent.enrollment_id,
                EnrollmentCode.expires_at > utc_now(),
            )
        )
        if not cast(CursorResult, result).rowcount:
            await session.rollback()
            return False
    session.add(
        Passkey(
            name=name,
            credential_id=bytes_to_base64url(verified.credential_id),
            public_key=bytes_to_base64url(verified.credential_public_key),
            sign_count=verified.sign_count,
            rp_id=rp.rp_id,
        )
    )
    try:
        await session.commit()
    except IntegrityError:
        await session.rollback()
        return False
    return True


async def start_sign_in(session: AsyncSession, rp: RelyingParty) -> Ceremony:
    """Begin a passkey sign-in. The browser offers its stored passkeys.

    Args:
        session: The request session. This function commits.
        rp: The relying party of the page.

    Returns:
        The ceremony.
    """
    options = generate_authentication_options(
        rp_id=rp.rp_id, user_verification=UserVerificationRequirement.REQUIRED
    )
    cookie = await _issue_challenge(session, options.challenge, "login", None)
    return Ceremony(options_to_json(options), cookie)


async def finish_sign_in(
    session: AsyncSession,
    rp: RelyingParty,
    challenge_cookie: str | None,
    credential: dict[str, JsonValue],
) -> bool:
    """Verify a passkey assertion and record the use.

    The challenge is spent before the check. A synced passkey reports a sign
    count of zero, so the count cannot catch a replay.

    Args:
        session: The request session. This function commits the spent
            challenge; the caller commits the rest.
        rp: The relying party of the page.
        challenge_cookie: The cookie from :func:`start_sign_in`.
        credential: The browser's ``PublicKeyCredential`` as JSON.

    Returns:
        True when a stored passkey signed this challenge.
    """
    if (spent := await _spend_challenge(session, challenge_cookie, "login")) is None:
        return False
    credential_id = credential.get("id")
    if not isinstance(credential_id, str):
        return False
    passkey = await session.scalar(
        select(Passkey).where(
            Passkey.credential_id == credential_id, Passkey.rp_id == rp.rp_id
        )
    )
    if passkey is None:
        return False
    try:
        verified = verify_authentication_response(
            credential=credential,
            expected_challenge=spent.challenge,
            expected_rp_id=passkey.rp_id,
            expected_origin=rp.origin,
            credential_public_key=base64url_to_bytes(passkey.public_key),
            credential_current_sign_count=passkey.sign_count,
            require_user_verification=True,
        )
    except WebAuthnException, ValidationError:
        return False
    passkey.sign_count = verified.new_sign_count
    passkey.last_used_at = utc_now()
    return True


async def _live_enrollment(
    session: AsyncSession, code_hash: str
) -> EnrollmentCode | None:
    """Return the enrollment code row for this hash if it has not expired."""
    row = await session.scalar(
        select(EnrollmentCode).where(EnrollmentCode.code_hash == code_hash)
    )
    if row is None or as_utc(row.expires_at) <= utc_now():
        return None
    return row


async def challenge_slots_left(session: AsyncSession) -> bool:
    """Tell if a new ceremony may start.

    The sign-in options are public, so the number of live challenges is
    capped. A flood then gets 429 and cannot grow the table.

    Args:
        session: The request session.

    Returns:
        True when fewer than ``MAX_LIVE_CHALLENGES`` challenges are live.
    """
    live = await session.scalar(
        select(func.count())
        .select_from(AuthChallenge)
        .where(AuthChallenge.expires_at > utc_now())
    )
    return (live or 0) < MAX_LIVE_CHALLENGES


async def _issue_challenge(
    session: AsyncSession,
    challenge: bytes,
    kind: ChallengeKind,
    enrollment_id: int | None,
) -> str:
    """Store a new challenge, drop expired ones, and return the cookie value."""
    now = utc_now()
    await session.execute(delete(AuthChallenge).where(AuthChallenge.expires_at <= now))
    value = bytes_to_base64url(challenge)
    session.add(
        AuthChallenge(
            challenge=value,
            kind=kind,
            enrollment_id=enrollment_id,
            expires_at=now + CHALLENGE_TTL,
        )
    )
    await session.commit()
    return value


async def _spend_challenge(
    session: AsyncSession, cookie: str | None, kind: ChallengeKind
) -> SpentChallenge | None:
    """Delete the named challenge and return it. A second call finds nothing."""
    if not cookie:
        return None
    row = (
        await session.execute(
            delete(AuthChallenge)
            .where(
                AuthChallenge.challenge == cookie,
                AuthChallenge.kind == kind,
                AuthChallenge.expires_at > utc_now(),
            )
            .returning(AuthChallenge.enrollment_id)
        )
    ).first()
    await session.commit()
    if row is None:
        return None
    return SpentChallenge(base64url_to_bytes(cookie), row.enrollment_id)
