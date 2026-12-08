"""Manage passkey enrollment and API tokens from the server shell.

Usage:
    uv run python -m scripts.auth enroll [--origin https://dash.example]
    uv run python -m scripts.auth token create NAME
    uv run python -m scripts.auth token list
    uv run python -m scripts.auth token revoke NAME

``enroll`` prints a one-time link to ``/auth/enroll`` that adds a passkey.
The code is in the URL fragment, which the browser never sends to the server.
The origin comes from ``--origin``, else from the ``app.base_url`` setting.
Without either, it prints the code to type on the page. Use it again if every
passkey is lost.
"""

import argparse
import asyncio
from urllib.parse import urlsplit

from sqlalchemy import select

from financial_dashboard.db import ApiToken, async_session, init_db
from financial_dashboard.services.auth import (
    ENROLLMENT_TTL,
    create_api_token,
    create_enrollment_code,
    list_api_tokens,
    revoke_api_token,
)
from financial_dashboard.services.settings import get_app_base_url, load_all_settings


def _parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.set_defaults(token_cmd=None)
    sub = parser.add_subparsers(dest="cmd", required=True)
    enroll = sub.add_parser("enroll", help="Print a one-time link that adds a passkey")
    enroll.add_argument(
        "--origin", help="Dashboard origin, such as https://dash.example"
    )
    token = sub.add_parser("token", help="Manage API tokens").add_subparsers(
        dest="token_cmd", required=True
    )
    token.add_parser("create", help="Make a token and print it once").add_argument(
        "name"
    )
    token.add_parser("list", help="List the tokens")
    token.add_parser("revoke", help="Revoke a token by name").add_argument("name")
    return parser


async def _main(args: argparse.Namespace) -> int:
    """Run one command and return the exit status."""
    await init_db()
    async with async_session() as session:
        match args.cmd, args.token_cmd:
            case "enroll", _:
                await load_all_settings()
                origin = (args.origin or get_app_base_url()).rstrip("/")
                if origin and not _is_origin(origin):
                    print(f"{origin!r} is not an http(s) origin.")
                    return 1
                _print_enrollment(await create_enrollment_code(session), origin)
            case "token", "create":
                if (created := await create_api_token(session, args.name)) is None:
                    print(f"The name {args.name!r} is empty or in use.")
                    return 1
                print(created.token)
            case "token", "list":
                for row in await list_api_tokens(session):
                    used = row.last_used_at.isoformat() if row.last_used_at else "never"
                    print(f"{row.name}\tmade {row.created_at.isoformat()}\tused {used}")
            case "token", "revoke":
                token_id = await session.scalar(
                    select(ApiToken.id).where(ApiToken.name == args.name)
                )
                if token_id is None or not await revoke_api_token(session, token_id):
                    print(f"No token named {args.name!r}.")
                    return 1
                print(f"Revoked {args.name!r}.")
    return 0


def _is_origin(value: str) -> bool:
    """Tell if a value is a bare http(s) origin, with no path or query."""
    parts = urlsplit(value)
    return (
        parts.scheme in ("http", "https")
        and bool(parts.netloc)
        and not (parts.path or parts.query or parts.fragment)
    )


def _print_enrollment(code: str, origin: str) -> None:
    """Print the enrollment link, or the bare code when no origin is known."""
    minutes = int(ENROLLMENT_TTL.total_seconds() // 60)
    if origin:
        print(f"Open this link within {minutes} minutes to add a passkey:")
        print(f"{origin}/auth/enroll#code={code}")
        return
    print(f"One-time code (works for {minutes} minutes): {code}")
    print("Open /auth/enroll on the dashboard and type the code.")
    print("Pass --origin or set app.base_url to get a link.")


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_main(_parser().parse_args())))
