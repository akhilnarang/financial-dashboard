# financial-dashboard

Self-hosted personal finance service that fetches bank transaction alert emails from Gmail and Fastmail, parses them into structured transactions, reconciles credit card statements, and provides a web dashboard for viewing and managing your financial data.

## Tech Stack

- **FastAPI** + Jinja2 templates + [oat.ink](https://oat.ink) CSS
- **SQLAlchemy** async + **SQLite** (aiosqlite)
- **bank-email-parser** library for email parsing (12 Indian banks, 28+ email formats)
- **cc-parser** library for CC statement PDF parsing and reconciliation
- **Fernet** symmetric encryption for stored email credentials and statement passwords
- Gmail via IMAP, Fastmail via JMAP

## Quickstart

```bash
git clone https://github.com/AkhilNarang/financial-dashboard.git
cd financial-dashboard
mkdir -p data
uv sync --no-dev
uv run python scripts/seed.py   # generates .env with Fernet key + seeds fetch rules
uv run uvicorn financial_dashboard.main:create_app --factory --reload   # http://localhost:8000
```

Every page needs a sign-in. Add the first passkey from the server shell, then open the link it prints:

```bash
uv run python -m scripts.auth enroll --origin http://localhost:8000
```

See [Authentication](docs/authentication.md) for passkeys and API tokens.

Once running:
1. Add email sources at `/sources` (Gmail app password or Fastmail API token)
2. Assign sources to rules at `/rules` (re-run `scripts/seed.py` after adding sources to auto-link)
3. Click "Poll Now" on the dashboard or wait for automatic polling every 15 minutes

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `EMAIL_SOURCE_MASTER_KEY` | (required) | Fernet key that encrypts credentials at rest. If it is unset and the database holds email credentials or secret settings, startup stops. On an empty database, startup makes a temporary key that does not survive a restart. |
| `ALLOW_EPHEMERAL_MASTER_KEY` | `false` | Set to `true` to start with a temporary key even when the database holds them. They then do not decrypt. Use it only on a throwaway database. |
| `DB_URL` | `sqlite+aiosqlite:///./data/financial_dashboard.db` | SQLAlchemy database URL |
| `TRANSACTION_ATTACHMENT_ROOT` | `./data/transaction_attachments` | Folder for receipt files attached through Telegram |
| `OPENAI_API_KEY` | (empty) | Key for the OpenAI-compatible categorization provider. The `openai.api_key` setting wins when it is set. |
| `OPENAI_BASE_URL` | (empty) | Base URL for that provider. The `openai.base_url` setting wins when it is set. |

The other options are on the **Settings** page (`/settings`), not in `.env`:

| Setting | Default | Description |
|---------|---------|-------------|
| `poll_interval_minutes` | `15` | Automatic background polling interval |
| `poll_fetch_limit_per_rule` | `50` | Max new emails fetched per rule per poll cycle |
| `telegram.bot_token` | (optional) | Telegram bot token for real-time transaction notifications |
| `telegram.chat_id` | (optional) | Telegram chat ID to send notifications to |

## Documentation

| Document | Contents |
|----------|----------|
| [Authentication](docs/authentication.md) | Passkeys for the web UI, API tokens for machine clients, the `scripts.auth` commands |
| [Email ingestion](docs/email-ingestion.md) | Gmail and Fastmail fetching, transaction parsing, poll status, the polling steps |
| [Credit card statements](docs/statements.md) | Statement reconciliation, auto-import, passwords, the processing steps |
| [Accounts, cards and credentials](docs/accounts.md) | Accounts, add-on cards, family cards and payers, transaction linking, encrypted credentials |
| [Telegram](docs/telegram.md) | Notifications, the transaction assistant, UPI screenshots, receivable payment prompts |
| [Web UI and API](docs/web-ui-and-api.md) | Pages of the web UI, the JSON API routes, the MCP server |
| [Architecture](docs/architecture.md) | Package layout and the request lifecycle |
| [Database](docs/database.md) | Model table, schema diagram, key constraints, schema migrations |
| [Scripts and dev tools](docs/scripts.md) | Synthetic seed, `scripts/seed.py`, dev tools |

## Related Projects

- **bank-email-parser** — Library that parses transaction alert emails from 12 Indian banks into structured data. Used as a dependency.
- **cc-parser** — Library that parses CC statement PDFs from 9 Indian banks. Used as a dependency for statement reconciliation.

## License

[MIT](LICENSE)
