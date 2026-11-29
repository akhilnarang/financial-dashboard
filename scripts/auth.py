"""Manage passkey enrollment and API tokens from the server shell.

Usage:
    uv run python -m scripts.auth enroll
    uv run python -m scripts.auth token create NAME
    uv run python -m scripts.auth token list
    uv run python -m scripts.auth token revoke NAME

``enroll`` prints a one-time code. Open ``/auth/enroll`` on the dashboard and
type the code there to add a passkey. Use it again if every passkey is lost.
"""

import argparse
import asyncio

from sqlalchemy import select

from financial_dashboard.db import ApiToken, async_session, init_db
from financial_dashboard.services.auth import (
    ENROLLMENT_TTL,
    create_api_token,
    create_enrollment_code,
    list_api_tokens,
    revoke_api_token,
)


def _parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("enroll", help="Print a one-time code that adds a passkey")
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
        match args.cmd, getattr(args, "token_cmd", None):
            case "enroll", _:
                code = await create_enrollment_code(session)
                minutes = int(ENROLLMENT_TTL.total_seconds() // 60)
                print(f"One-time code (works for {minutes} minutes): {code}")
                print("Open /auth/enroll on the dashboard and type the code.")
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


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_main(_parser().parse_args())))
