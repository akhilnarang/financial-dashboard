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

> **Warning:** There is currently no authentication on the web UI. Only run this on
> a trusted network or behind a reverse proxy with auth.

Once running:
1. Add email sources at `/sources` (Gmail app password or Fastmail API token)
2. Assign sources to rules at `/rules` (re-run `scripts/seed.py` after adding sources to auto-link)
3. Click "Poll Now" on the dashboard or wait for automatic polling every 15 minutes

## Configuration (.env)

| Variable | Default | Description |
|----------|---------|-------------|
| `EMAIL_SOURCE_MASTER_KEY` | (required) | Fernet key for encrypting credentials at rest. If unset, an ephemeral key is generated on each startup (credentials will not survive restarts). |
| `DB_URL` | `sqlite+aiosqlite:///./data/financial_dashboard.db` | SQLAlchemy database URL |
| `POLL_INTERVAL_MINUTES` | `15` | Automatic background polling interval |
| `POLL_FETCH_LIMIT_PER_RULE` | `50` | Max new emails fetched per rule per poll cycle |
| `TELEGRAM_BOT_TOKEN` | (optional) | Telegram bot token for real-time transaction notifications |
| `TELEGRAM_CHAT_ID` | (optional) | Telegram chat ID to send notifications to |

## Authentication

Every route needs a credential. Only the sign-in pages under `/auth/` and the files under `/static/` are open.

- **Web UI: passkeys.** The browser signs in with a WebAuthn passkey and gets a session cookie. The session lasts 7 days, and each use extends it. A passkey works only on the host name it was added on (for example `dash.example`), and the page must be served over HTTPS or from `localhost`.
- **Machine clients: API tokens.** A client sends `Authorization: Bearer fd_...`. A token can use every `/api/` route. `/api/mcp` takes a token only, never the session cookie. HTML pages do not take a token.
- **Cross-site writes are refused.** A browser request that can change state must come from this site (`Sec-Fetch-Site`, or `Origin` matching `Host`).

Add the first passkey from the server shell:

```bash
uv run python -m scripts.auth enroll --origin https://dash.example   # one-time link, valid 15 minutes
```

Open the link and follow the browser prompt. The code is in the URL fragment, so it never reaches the server or its logs, and the page clears it from the address bar. Without `--origin`, the link uses the `app.base_url` setting. If that is empty too, the command prints the code to type on `/auth/enroll`. Do the same to recover if every passkey is lost. When you are signed in, **Settings → Passkeys → Add a passkey** needs no code.

Make and revoke API tokens in **Settings → API tokens**, or from the shell:

```bash
uv run python -m scripts.auth token create "sms forwarder"   # prints the token once
uv run python -m scripts.auth token list
uv run python -m scripts.auth token revoke "sms forwarder"
```

The dashboard stores only the SHA-256 of each token. The old `AUTH_USERNAME`, `AUTH_PASSWORD` and `MCP_TOKEN` keys do nothing; startup logs a warning until you remove them from `.env`. **Settings → Passkeys → Sign out everywhere** ends every web session.

## Key Features

### Email Fetching
- **Gmail (IMAP)**: Connects via `imap.gmail.com` using an app password. Uses a two-phase fetch: Phase 0 searches by sender/subject/date criteria to collect UIDs, Phase 1 fetches lightweight headers and X-GM-MSGID for deduplication, Phase 2 fetches full RFC822 bodies only for new messages. Deduplicates across folders using X-GM-MSGID.
- **Fastmail (JMAP)**: Uses the Fastmail JMAP API. Queries email metadata first (including blobId), checks for existing remote IDs in the DB, then downloads only new message blobs.
- **Connection pooling**: All rules on the same email source are processed in a single provider connection (one IMAP session per Gmail source, one JMAP session per Fastmail source).
- **SINCE filtering**: On incremental polls, IMAP/JMAP queries include a date filter based on `last_synced_at` minus a 2-day margin to handle delayed delivery. New rules without a prior sync use a 3-month SINCE window for their initial backfill.
- **Backfill tracking**: Each `FetchRule` has an `initial_backfill_done_at` timestamp. Rules without this value perform a 3-month historical search on their first poll; the timestamp is set once the search phase completes successfully.

### Transaction Parsing
- Emails are parsed using **bank-email-parser**, which handles 12 Indian banks (Slice, ICICI, HDFC, Axis, IndusInd, Kotak, SBI, HSBC, IDFC FIRST, Equitas, OneCard, Union Bank of India) and 28+ email formats.
- Each parsed email produces a `Transaction` row with: bank, email type, direction (debit/credit), amount, currency, date, counterparty, card/account mask, reference number (UTR/UPI), channel, and available balance.
- Failed emails are saved to `financial_dashboard/data/failed/` as `.eml` files for debugging. Files older than 7 days are auto-cleaned.

### CC Statement Reconciliation
- **Automatic via email**: Statement emails (those with "statement" in the subject and a PDF attachment) are detected during polling. The PDF is extracted, parsed with **cc-parser**, and reconciled automatically.
- **Manual upload**: PDFs can be uploaded manually at `/statements` for any configured credit card account.
- **Reconciliation**: Statement transactions are matched to existing DB transactions by `(date, amount, direction)` with a ±1 day tolerance. Results are classified as matched, missing (in statement but not DB), or extra (in DB but not statement).
- **Auto-import**: Missing transactions are automatically imported as `Transaction` rows with `email_type="cc_statement"` and `channel="cc_statement"`.
- **Narration enrichment**: For matched transactions where the DB counterparty is null or a generic placeholder (e.g. "payment received"), the statement narration is written back to the `counterparty` field.
- **Password handling**: Encrypted PDFs are tried against all stored statement passwords for the bank. If none work, the PDF is saved to `financial_dashboard/data/statements/` with status `password_required` for manual retry via the UI. Passwords can be stored per-account (encrypted with Fernet) on the account edit page and will be used for future automated processing.
- **Auto-account creation**: If no matching credit card account is found for a statement's card number, a new Account (and Card) row is created automatically.

### Account and Card Management
- **Accounts** represent bank accounts, savings accounts, or credit cards. Each has a bank, label, type, and optional account number (last-4 or full number).
- **Cards** are physical cards linked to an account. An account can have multiple cards (primary + addon cards). Each card has a `card_mask` (e.g. `XX1111`).
- **Addon card support**: Multiple cards can be linked to a single credit card account (e.g. primary + spouse addon). The linker resolves transactions to the correct card and parent account.
- **Family add-on cards**: The rules set the `family` category on spends, refunds and cashback of a family add-on card. Mark the card as a family add-on in the card form when the issuer gives the add-on its own mask. When the issuer prints the primary mask for all holders, put the holder names in the `categorization.family_card_holders` setting. A manual category stays. To set old rows, run `uv run python scripts/categorize_backfill.py --family --rules-only`.
- **Family payers**: Put family members' names, as bank narrations print them, in the `categorization.family_payers` setting. A credit from one of them into a bank account gets the `family` category. A debit to them is not changed, because it can be a card bill they pay for you. Your own transfers stay `self_transfer`, even when the narration has a parent's name. The names are also censored before the LLM sees text.

### Transaction-to-Account Linking (`services/linker.py`)
Every transaction is auto-linked to an Account (and optionally a Card) using a four-level lookup cascade:

1. **card_mask -> cards table** — sets both `card_id` and `account_id`. Handles all mask formats (`XX1111`, `xx2222`, `XXXXXXX3333`, `XXXX XXXX XXXX 4444`, `5555`, etc.) by extracting the last-4 digits.
2. **card_mask -> accounts table** — fallback for cards stored as Account rows (e.g. debit cards with `account_number` = last-4).
3. **account_mask -> accounts table** — for savings/current account masks.
4. **bank-only fallback** — links to the sole account for a bank, but only when exactly one account exists (avoids silent misattribution when a bank has both savings and CC accounts).

Linking is performed inline during polling.

### Encrypted Credential Storage
- Email source credentials (Gmail app password, Fastmail API token) are encrypted with Fernet before storage.
- CC statement passwords are also stored Fernet-encrypted on the Account row.
- `EMAIL_SOURCE_MASTER_KEY` in `.env` is the Fernet key. Without it, a fresh ephemeral key is generated on each startup — stored credentials become unreadable across restarts.

### Telegram Notifications
- When `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` are set, the app sends real-time transaction notifications to a Telegram chat after each new transaction is parsed.
- Reply to a notification message to set a note on the transaction.

#### Conversational transaction assistant

Set `telegram.assistant_enabled` to `true` in Settings to enable the assistant.
`/ask` starts a fresh conversation; otherwise only a reply to a bot message is
accepted. Conversations retain their reply context for 24 hours, then expire.
The assistant can answer questions about transactions, set or clear a note,
set an existing category, create a category after a Yes tap, exclude a transaction from cashflow, or create an
explicitly requested merchant rule. Aggregate financial questions are rejected
until the assistant has a report-backed totals tool. Clear
requests are applied directly; ambiguity produces a question or category
buttons. Category-button choices and every assistant mutation are audited.
Assistant category assignment accepts only active vocabulary entries. Existing
web/API manual assignment remains compatible with historical inactive category
slugs; the assistant rejects unknown slugs.
If the transaction changes during a model call, the assistant asks for a new
reply instead of applying the stale result.

Unresolved LLM categorizations retry once after a vocabulary change, or when
source enrichment changes the classifier input. Manual categories remain
authoritative. These retries do not lower the confidence threshold.

On the official OpenAI endpoint, an uncertain classifier
can request a merchant-name lookup before asking for review. The lookup receives
only the model-inferred merchant name and optional city, with the existing
numeric-PII and configured-name redaction applied before search. The transaction
amount, notes, and conversation history are not forwarded to the search call.
One Responses API web-search call and one reconsideration share a 30-second
deadline. Search failures or inconclusive evidence retain the original review;
successful results still pass the existing category and direction checks.
Other models and OpenAI-compatible endpoints keep their existing behavior.
Merchant names may contain digits, punctuation, and non-English text. Names and
cities need not be exact copies of narration; identity is a model judgment.
Empty merchant names, oversized queries, and handles are still skipped. Search adds API usage only when this
fallback runs.

Each attempted lookup is recorded under `trigger=merchant_lookup` in `/audit`,
including the initial result, source links, reconsidered result, and applied
category with its before/after action. Results made stale by an intervening
transaction edit are recorded but not applied. These background records use
`inbound_chat_id=0` to indicate no
Telegram event. Merchant descriptions and linked pages are untrusted evidence;
they do not authorize merchant rules or new categories.

Replying to a transaction notification with one image or PDF attaches the
receipt. A caption replaces the transaction note. Files are stored below
`TRANSACTION_ATTACHMENT_ROOT` (default `./data/transaction_attachments`) and
are served through the authenticated `/api/transactions/{id}/attachment`
endpoint; PDFs download while images display inline. The assistant does not
OCR receipts. The configured Telegram chat is the only authorized chat, and
pending deliveries remain bound to the recipient captured when they were
created.
SQLite backups do not include receipt files. Include
`TRANSACTION_ATTACHMENT_ROOT` in durable storage and back it up separately
from the database.

The assistant can also list receivables, and, after a Yes tap, create a
receivable, link a row to it, change its amount, status, person or note, or
save a person identifier ("Friend A's UPI is ..."). After a Yes tap, it can
also create a category with a bucket, `expense` or `income` ("create a dry
cleaning category"). The next turn can use the new category. It proposes a
receivable or category write only when the message asks for one and does not
negate it ("don't settle" asks for nothing). The confirmation hashes the receivable's amount,
outstanding, status, person, note and links, so a change before the tap voids
the button.

#### UPI screenshots

Send a UPI app success screenshot (a photo or an image document) to the bot
on its own, not as a reply. The vision model in `openai.vision_model`
(default `gpt-6-luna`, through the OpenAI key and base URL of
categorization) reads it. Every such image goes to that provider, with its names, VPAs and
amounts, before any check. Code then checks the read; it never trusts the model:

- The status must be a success. Any other screenshot is refused.
- The amount is above zero, a name or a VPA is shown, the UTR has 12 digits,
  and the date and time are not in the future.
- The account text resolves by exact last 4 digits to exactly one active
  bank account.

A missing or bad field is named in the reply, and only `Skip` is offered.
Reply with the values ("utr 123456789012, account 1234", "it was ₹950",
"date 20/10/2026 14:05") or tap `Skip`. A reply runs the checks again. A row
with the same UTR and direction gets "already recorded as #id" and an
`Attach to #id` button instead. When that row is voided, the question says so
and asks to attach the screenshot and un-void the row, because the screenshot
shows a success. A tap is refused when the row's void state changed since
the question. A row with the same account, direction and
amount within one day, and no other UTR, gets "may already be recorded as
#id" with the same button; reply "new" if it is another payment.
Nothing is saved without a Yes tap. Yes saves one row with
`source = screenshot`, `email_type = upi_screenshot`, `channel = upi` and
the UTR as `reference_number`, keeps the name as `counterparty` and the VPA
as `raw_description`, and attaches the screenshot. It is
categorized and counted in cashflow like any new row.

The row is provisional while `source` is `screenshot`. An SMS or email alert
with the same UTR enriches it, and a matched bank statement line does too.
Each adds its channel to the source, such as `screenshot+sms` or
`screenshot+sms+bank_statement`. Each
fetch cycle asks once about each screenshot-only row dated more than 60 days
ago. The question has no buttons. The owner replies with what happened, and
the assistant can propose `void_transaction` or `merge_transactions` behind a
Yes tap. Void uses the normal void path, so a credit cannot be voided. This
needs `telegram.assistant_enabled`.

#### Receivable payment prompts

Each fetch cycle checks the rows created in the last 7 days against the open
receivables. A row qualifies when it is in INR, not voided, not linked to a
receivable, and not prompted before. Fixed rules decide a match; no LLM runs:

- A receivable takes a credit; a payable takes a debit.
- The amount equals the outstanding exactly. A partial payment is not offered.
- A stored VPA or phone in the raw text, or a stored counterparty inside the
  row's counterparty (alphanumerics only), is a strong match. A found VPA also
  matches when a dash-joined narration glues a name prefix to it; the prefix
  is dropped before a VPA is stored or compared. A person with no stored
  identifiers matches when each name word of 4+ letters is in the counterparty.
- A longer identifier that contains a shorter one wins. Other matches, such as
  two names glued together by a joint account, are all offered, strong matches
  first. More than three matches send no prompt.

The prompt goes through the Telegram outbox with one `Link to <person>` button
per match and a `Not this` button. A tap links the row as a payment and never
changes the status; settle on the page, the API or the assistant. A tap checks
again that the row is not voided, has the right direction, and equals the
outstanding, and that the row still names the person. A tap acts only from the
message that was sent for its prompt. Each payment link (API, button or assistant) stores the row's
counterparty, and its VPA or phone when the raw text has exactly one, as
identifiers of the person. A generic counterparty is not stored. A rename moves
the identifiers to the new name, or copies them when another receivable still
uses the old name. A new name that has identifiers, or that another receivable
uses, gets none. No link takes a voided row, and a row that pays a receivable
cannot be voided. The prompts need `telegram.assistant_enabled`.

Open `/audit` for the interaction table and `/audit/{id}` for model, delivery,
and mutation details. For offline evaluation, run
`uv run python scripts/export_assistant_eval_data.py --output assistant-evals.jsonl`.
The read-only export contains the user turn, model output, assistant response,
outcome, and audited actions, without attachment files or Telegram file IDs.

### Poll Status and Progress Reporting
- `GET /api/poll/status` returns a JSON object with `state` (idle/polling), `started_at`, `finished_at`, `last_stats`, `last_error`, and a `progress` dict (`{source, rule, email, detail}`) updated as each email is processed.
- The dashboard polls this endpoint to display live progress during a poll.

### Web UI
- **Dashboard** (`/`): Month-to-date stats (debit/credit/net flow, transaction count), operational stats (total emails, active rules), recent transactions, poll status and trigger.
- **Transactions** (`/transactions`): Paginated list (50/page) with filtering by bank, account, card, direction, and date range. Sortable by date, amount, bank, or counterparty. Clicking a row opens a detail modal.
- **Transaction Notes**: Each transaction has an editable note field that auto-saves via `POST /api/transactions/{id}/note`.
- **Original Email Viewer**: Re-fetches the raw email from the provider on demand and renders the HTML body in a sandboxed iframe with restrictive CSP headers.
- **Emails** (`/emails`): Last 200 fetched emails with status (pending/parsed/failed/skipped).
- **Accounts** (`/accounts`): CRUD for bank accounts and credit cards.
- **Email Sources** (`/sources`): CRUD for Gmail/Fastmail credentials. Test connectivity with `POST /api/sources/{id}/test`.
- **Rules** (`/rules`): CRUD for fetch rules (sender, subject, folder, bank, source assignment). Rules can be enabled/disabled individually.
- **Owed** (`/receivables`): Read-only lists of open receivables ("Owed to me") and payables ("I owe") with amount, paid, outstanding, and links to the charge and payment rows.
- **Statements** (`/statements`): CC statement upload, reconciliation view, import controls, retry with password, and reprocess-failed-emails action.

## Synthetic seed

`scripts/synth/` builds a **deterministic, offline** synthetic dashboard seed. It never touches a production database — the loader writes only to a dedicated `data/synthetic/<profile>/synthetic.db` guarded by path checks and a destructive-reset confirmation.

```bash
uv run python -m scripts.synth generate   # write the scenario manifest
uv run python -m scripts.synth load       # load the scenario into the synthetic DB
uv run python -m scripts.synth verify     # recompute counts; detect tampering
uv run python -m scripts.synth reset --reset --confirm-reset yes-delete-the-synthetic-db
```

## Architecture Overview

```
financial_dashboard/
  main.py         # FastAPI app factory and lifespan wiring
  api/            # JSON endpoints
  web/
    __init__.py   # Stable web router aggregation
    dashboard.py / accounts.py / sources.py / rules.py / transactions.py
    emails.py / statements.py / bank_statements.py / settings.py / polling.py
    forms.py
  services/       # Domain services
    statements/   # CC + bank statement subpackage
  schemas/        # Pydantic DTOs
  integrations/   # Parser + email provider adapters
  core/           # Shared templating, auth, crypto, date, and deps helpers
  db/             # Engine/session setup, models, enums, init_db glue
  templates/      # Jinja2 HTML templates
  static/         # CSS, JS
  data/
    failed/       # Failed email spool (.eml files, auto-cleaned after 7 days)
    statements/   # Saved CC statement PDFs
scripts/
  main.py         # raw-email dev CLI
  seed.py
  populate.py
  synth/          # Deterministic synthetic seed
```

### Request Lifecycle

1. FastAPI `lifespan` in `financial_dashboard.main` initializes the DB, starts support services, and stores a shared `FetchService` on `app.state`.
2. On each poll tick (or manual trigger), `FetchService.poll_all()` delegates to `integrations/email/orchestrator.py`. After native polling, the loop runs reminders and categorization. On teardown the lifespan stops the poll loop.
3. HTML routes are split by domain under `web/` and aggregated by `web/__init__.py`.
4. Routes use `core.deps.get_session`, while supporting services live under `services/`.
5. During email processing the app:
    - Tries `_process_email()` (bank-email-parser).
    - On failure, tries `process_statement_email()` (cc-parser PDF path).
    - Saves `Email` row and, if successful, `Transaction` row.
    - Calls `link_transaction()` to set `account_id`/`card_id`.
6. JSON endpoints live under `api/`, while HTML routes render Jinja templates from `web/{domain}.py` and delegate to `services/`.

## Database Models

| Model | Table | Purpose |
|-------|-------|---------|
| `EmailSource` | `email_sources` | Gmail/Fastmail account with encrypted credentials and sync cursor |
| `FetchRule` | `fetch_rules` | Sender/subject/folder/bank match rule linked to a source |
| `Email` | `emails` | One row per fetched email; tracks parse status and links to a rule |
| `Transaction` | `transactions` | Parsed financial transaction; links to email, account, card |
| `SmsMessage` | `sms_messages` | One row per forwarded bank SMS; tracks parse status and links to the transaction it produced |
| `Account` | `accounts` | Bank account, savings account, or credit card |
| `Card` | `cards` | Physical payment card linked to an account (supports addon cards) |
| `StatementUpload` | `statement_uploads` | CC statement PDF upload with reconciliation results stored as JSON, and the held rows the owner ignored |
| `BankStatementUpload` | `bank_statement_uploads` | Bank statement PDF upload with reconciliation results stored as JSON, and the held rows the owner ignored |
| `CasUpload` | `cas_uploads` | Imported depository CAS portfolio statement and reconciliation metadata |
| `BalanceSnapshot` | `balance_snapshots` | Point-in-time asset/liability value emitted by bank, CC, CAS, or manual sources |
| `SnapshotHolding` | `snapshot_holdings` | Asset-class breakdown rows for investment snapshots; optional nullable instrument detail (ISIN/quantity/unit price/currency/cost basis/acquired on) a CAS payload states for a priced instrument |
| `InvestmentLot` | `investment_lots` | Complete, capital-gains-eligible investment lot normalized from an explicit CAS acquisition fact (MF purchase with units+nav+amount+date+isin); source occurrences and overlapping-upload provenance are retained, and current valuation stays separate from acquisition cost |
| `ManualItem` | `manual_items` | User-maintained asset/liability sources such as property, cash, or loans |
| `Category` | `categories` | Controlled vocabulary of transaction category slugs (editable; seeded at init). `bucket` is the cashflow bucket of a user-created category |
| `MerchantRule` | `merchant_rules` | Editable substring→category rules; the deterministic layer that skips the LLM for known merchants |
| `TelegramConversation` | `telegram_conversations` | Expiring `/ask` or transaction reply thread, including a pending typed confirmation |
| `TelegramMessageContext` | `telegram_message_contexts` | Authoritative mapping from Telegram messages to conversations, transactions, interactions, and outbound rows |
| `AuditInteraction` | `audit_interactions` | Idempotent assistant interaction state, model replay data, leases, and delivery outcome |
| `TelegramOutboundDelivery` | `telegram_outbound_deliveries` | Durable, recipient-bound outbound message chunks owned by an interaction or category decision |
| `AuditAction` | `audit_actions` | Audited financial mutation with before/after values and optional Undo lifecycle |
| `CategoryReviewDecision` | `category_review_decisions` | Persisted ordered category candidates and compare-and-swap selection state |
| `Receivable` | `receivables` | Money a person owes the user (`kind = receivable`) or the user owes a person (`kind = payable`), in INR; `paid` and `outstanding` are computed from linked payment rows, not stored. A ledger only: it does not change cashflow figures |
| `ReceivableLink` | `receivable_links` | Links a receivable to the row it was for (`charge`) or a row that pays it back (`payment`) |
| `PersonIdentifier` | `person_identifiers` | A counterparty, VPA or phone that names a person in bank text; keyed by the normalized person name, not by receivable |
| `ReceivableMatchPrompt` | `receivable_match_prompts` | One Telegram prompt per transaction that offers to link it to the open receivables it can pay |
| `Setting` | `settings` | Small key/value store for app-level settings |
| `ApiToken` | `api_tokens` | A named bearer token for a machine client; stores only the SHA-256 of the token |
| `Passkey` | `passkeys` | A WebAuthn credential that can sign in to the web UI, with its public key, sign count and RP ID |
| `WebSession` | `web_sessions` | A signed-in browser; stores the SHA-256 of the cookie and a sliding expiry |
| `EnrollmentCode` | `enrollment_codes` | A one-time code from `scripts.auth enroll` that lets a browser add a passkey |
| `SpentChallenge` | `spent_challenges` | A WebAuthn challenge that a valid passkey has signed; its unique key refuses a replay. A challenge carries its own kind and expiry under an HMAC, so starting a ceremony writes nothing |

### Schema Diagram

```mermaid
erDiagram
    EMAIL_SOURCES {
        int id PK
        string provider
        string label
        string account_identifier
        string credentials
        bool active
        string sync_cursor
        datetime last_synced_at
        string last_error
        datetime cas_last_polled_at
    }

    ACCOUNTS {
        int id PK
        string bank
        string label
        string type
        string account_number
        string statement_password
        string statement_password_hint
        bool active
    }

    CARDS {
        int id PK
        int account_id FK
        string card_mask
        string label
        bool is_primary
        bool is_family
        bool active
    }

    FETCH_RULES {
        int id PK
        string provider
        int source_id FK
        string sender
        string subject
        string bank
        string folder
        string email_kind
        bool enabled
        datetime initial_backfill_done_at
        bool auto_managed
    }

    EMAILS {
        int id PK
        string provider
        string message_id
        int source_id FK
        string remote_id
        string sender
        string subject
        datetime received_at
        datetime fetched_at
        string status
        text error
        int rule_id FK
    }

    STATEMENT_UPLOADS {
        int id PK
        int account_id FK
        int email_id FK
        string bank
        string filename
        string file_path
        string source_kind
        string status
        string card_number
        string statement_name
        string due_date
        string total_amount_due
        string minimum_amount_due
        int parsed_txn_count
        int matched_count
        int missing_count
        int imported_count
        text reconciliation_data
        text ignored_rows
        text error
        datetime created_at
        string payment_status
        text payment_sent_offsets
        datetime payment_last_reminded_at
        decimal payment_paid_amount
        datetime payment_paid_at
        bool is_active
    }

    BANK_STATEMENT_UPLOADS {
        int id PK
        int account_id FK
        int email_id FK
        string bank
        string filename
        string file_path
        string status
        string account_number
        string account_holder_name
        string opening_balance
        string closing_balance
        string statement_period_start
        string statement_period_end
        int parsed_txn_count
        int matched_count
        int missing_count
        int imported_count
        text reconciliation_data
        text ignored_rows
        text error
        datetime created_at
    }

    CAS_UPLOADS {
        int id PK
        int email_id FK
        string portfolio_key
        string depository_source
        string investor_name
        date statement_date
        decimal grand_total
        bool portfolio_ok
        decimal portfolio_delta
        text raw_holdings_json
        datetime created_at
    }

    MANUAL_ITEMS {
        int id PK
        string name
        string kind
        string category
        bool active
        text notes
        datetime created_at
    }

    BALANCE_SNAPSHOTS {
        int id PK
        int account_id FK
        int cas_upload_id FK
        int manual_item_id FK
        string portfolio_key
        string kind
        string category
        date as_of_date
        decimal value
        string source
        string currency
        datetime created_at
    }

    SNAPSHOT_HOLDINGS {
        int id PK
        int snapshot_id FK
        string asset_class
        string label
        decimal value
        string instrument_id
        decimal quantity
        decimal unit_price
        string currency
        decimal cost_basis
        date acquired_on
    }

    INVESTMENT_LOTS {
        int id PK
        int cas_upload_id FK
        string instrument_id
        string instrument_name
        decimal quantity
        decimal unit_cost
        decimal cost_basis
        string currency
        date acquired_on
        string source_ref
        string transaction_type
        string reference
        int source_occurrence
        datetime created_at
    }

    SETTINGS {
        string key PK
        text value
        datetime updated_at
    }

    TRANSACTIONS {
        int id PK
        int email_id FK
        int account_id FK
        int card_id FK
        int statement_upload_id FK
        int bank_statement_upload_id FK
        int sms_message_id FK
        string bank
        string email_type
        string direction
        decimal amount
        string currency
        date transaction_date
        time transaction_time
        bool transaction_time_is_received_time
        string identifies_by
        string counterparty
        string counterparty_source
        string amount_source
        string card_mask
        string card_holder
        string account_mask
        string reference_number
        string channel
        decimal balance
        text raw_description
        text note
        text attachment_path
        boolean exclude_from_cashflow
        boolean voided
        string category
        string category_method
        float category_confidence
        string category_model
        string category_input_hash
        int category_vocab_version
        datetime categorized_at
        string review_status
        text review_reason
        datetime last_notified_at
        int notify_attempts
        datetime screenshot_flagged_at
        string source
        string notified_channel
        datetime enriched_at
        datetime created_at
    }

    SMS_MESSAGES {
        int id PK
        int transaction_id FK
        string bank
        string sender
        text body
        datetime received_at
        string status
        text parse_error
        datetime parsed_at
        datetime created_at
    }

    CATEGORIES {
        int id PK
        string slug UK
        bool active
        string bucket
        datetime created_at
    }

    MERCHANT_RULES {
        int id PK
        string pattern UK
        string category
        bool active
        int priority
        datetime created_at
    }

    RECEIVABLES {
        int id PK
        string kind
        string person
        decimal amount
        text note
        string status
        datetime created_at
        datetime closed_at
    }

    RECEIVABLE_LINKS {
        int id PK
        int receivable_id FK
        int transaction_id FK
        string role
    }

    PERSON_IDENTIFIERS {
        int id PK
        string person
        string kind
        string value
        datetime created_at
    }

    RECEIVABLE_MATCH_PROMPTS {
        int id PK
        int transaction_id FK
        json candidate_ids
        string status
        int delivery_id FK
        datetime created_at
        datetime resolved_at
    }

    API_TOKENS {
        int id PK
        string name UK
        string token_hash UK
        datetime created_at
        datetime last_used_at
    }

    PASSKEYS {
        int id PK
        string name
        string credential_id UK
        string public_key
        int sign_count
        string rp_id
        datetime created_at
        datetime last_used_at
    }

    WEB_SESSIONS {
        int id PK
        string token_hash UK
        datetime created_at
        datetime expires_at
    }

    ENROLLMENT_CODES {
        int id PK
        string code_hash UK
        datetime expires_at
    }

    SPENT_CHALLENGES {
        int id PK
        string challenge UK
        datetime expires_at
    }

    TELEGRAM_CONVERSATIONS {
        int id PK
        int chat_id
        string started_by
        int transaction_id FK
        datetime started_at
        datetime last_activity_at
        datetime expires_at
        string status
        text pending_confirmation_json
        string pending_confirmation_kind
        string pending_confirmation_state_hash
        int pending_confirmation_source_interaction_id
        datetime pending_confirmation_expires_at
    }

    TELEGRAM_MESSAGE_CONTEXTS {
        int id PK
        int chat_id
        int message_id
        int conversation_id FK
        int transaction_id FK
        int interaction_id FK
        int outbound_delivery_id FK
        string context_kind
        datetime created_at
    }

    AUDIT_INTERACTIONS {
        int id PK
        int conversation_id FK
        int transaction_id FK
        string trigger
        string telegram_update_id UK
        int inbound_chat_id
        int inbound_message_id
        int reply_to_message_id
        text user_text
        text inbound_payload_json
        text model_input_json
        text model_output_json
        text model_explanation
        string provider
        string model
        string prompt_version
        int attempts
        string output_mode
        text assistant_text
        int input_tokens
        int output_tokens
        int latency_ms
        string outcome
        string status
        datetime processing_lease_until
        string worker_token
        string error_code
        text error_detail
        datetime created_at
        datetime claimed_at
        datetime processing_at
        datetime completed_at
    }

    CATEGORY_REVIEW_DECISIONS {
        int id PK
        int transaction_id FK
        int source_interaction_id FK
        string category_input_hash
        text candidates_json
        string proposed_slug
        float confidence
        float threshold
        string gate_reason
        string status
        string selected_slug
        datetime created_at
        datetime expires_at
        datetime consumed_at
        datetime superseded_at
    }

    TELEGRAM_OUTBOUND_DELIVERIES {
        int id PK
        int interaction_id FK
        int category_review_decision_id FK
        int ordinal
        int recipient_chat_id
        int transaction_id FK
        text text
        string parse_mode
        text reply_markup_json
        string delivery_token UK
        string status
        int delivery_attempts
        datetime delivery_lease_until
        string worker_token
        datetime created_at
        datetime last_attempt_at
        datetime delivered_at
    }

    AUDIT_ACTIONS {
        int id PK
        int interaction_id FK
        int transaction_id FK
        string action_type
        string target_type
        int target_id
        text arguments_json
        text before_json
        text after_json
        string status
        string undo_status
        int undone_by_interaction_id FK
        datetime created_at
        datetime undone_at
        string error_code
    }

    ACCOUNTS ||--o{ CARDS : has
    EMAIL_SOURCES ||--o{ FETCH_RULES : assigned_to
    EMAIL_SOURCES ||--o{ EMAILS : fetched_from
    FETCH_RULES ||--o{ EMAILS : matched_by
    ACCOUNTS ||--o{ STATEMENT_UPLOADS : owns
    EMAILS ||--o{ STATEMENT_UPLOADS : originates
    ACCOUNTS ||--o{ BANK_STATEMENT_UPLOADS : owns
    EMAILS ||--o{ BANK_STATEMENT_UPLOADS : originates
    EMAILS ||--o{ CAS_UPLOADS : originates
    ACCOUNTS ||--o{ BALANCE_SNAPSHOTS : emits
    CAS_UPLOADS ||--o{ BALANCE_SNAPSHOTS : emits
    CAS_UPLOADS ||--o{ INVESTMENT_LOTS : normalizes_lots
    MANUAL_ITEMS ||--o{ BALANCE_SNAPSHOTS : emits
    BALANCE_SNAPSHOTS ||--o{ SNAPSHOT_HOLDINGS : breaks_down
    EMAILS ||--o{ TRANSACTIONS : produces
    ACCOUNTS ||--o{ TRANSACTIONS : linked_account
    CARDS ||--o{ TRANSACTIONS : linked_card
    STATEMENT_UPLOADS ||--o{ TRANSACTIONS : imported_from_cc_statement
    BANK_STATEMENT_UPLOADS ||--o{ TRANSACTIONS : imported_from_bank_statement
    TRANSACTIONS ||--o| SMS_MESSAGES : parsed_from
    TRANSACTIONS ||--o{ TELEGRAM_CONVERSATIONS : discusses
    TELEGRAM_CONVERSATIONS ||--o{ TELEGRAM_MESSAGE_CONTEXTS : contains
    TRANSACTIONS ||--o{ TELEGRAM_MESSAGE_CONTEXTS : identifies
    AUDIT_INTERACTIONS ||--o{ TELEGRAM_MESSAGE_CONTEXTS : maps
    TELEGRAM_OUTBOUND_DELIVERIES ||--o{ TELEGRAM_MESSAGE_CONTEXTS : records_physical_messages
    TELEGRAM_CONVERSATIONS ||--o{ AUDIT_INTERACTIONS : owns
    AUDIT_INTERACTIONS o|--o{ TELEGRAM_CONVERSATIONS : confirms
    TRANSACTIONS ||--o{ AUDIT_INTERACTIONS : targets
    TRANSACTIONS ||--o{ CATEGORY_REVIEW_DECISIONS : proposes
    TRANSACTIONS ||--o{ TELEGRAM_OUTBOUND_DELIVERIES : targets
    TRANSACTIONS ||--o{ AUDIT_ACTIONS : records
    AUDIT_INTERACTIONS ||--o{ CATEGORY_REVIEW_DECISIONS : originates
    AUDIT_INTERACTIONS ||--o{ TELEGRAM_OUTBOUND_DELIVERIES : owns
    CATEGORY_REVIEW_DECISIONS ||--o{ TELEGRAM_OUTBOUND_DELIVERIES : owns
    AUDIT_INTERACTIONS ||--o{ AUDIT_ACTIONS : records
    RECEIVABLES ||--o{ RECEIVABLE_LINKS : links
    TRANSACTIONS ||--o{ RECEIVABLE_LINKS : charges_or_pays
    TRANSACTIONS ||--o| RECEIVABLE_MATCH_PROMPTS : prompts
    TELEGRAM_OUTBOUND_DELIVERIES ||--o| RECEIVABLE_MATCH_PROMPTS : delivers
```

`transactions.category` references `categories.slug` as a soft (application-enforced) link — SQLite foreign-key enforcement is intentionally off, so there is no DB-level FK constraint.

Relationship notes:
- `transactions.account_id` and `transactions.card_id` are the canonical account/card links after the linker runs; `card_mask` and `account_mask` remain as parser-derived denormalized hints.
- `balance_snapshots.portfolio_key` is a CAS forward-fill key for investment rows, not a foreign key. Parser/linker hints such as `card_mask` and `account_mask` remain denormalized text.
- `settings` is intentionally standalone and has no foreign-key links.
- `api_tokens`, `passkeys`, `web_sessions`, `enrollment_codes` and `spent_challenges` are standalone. The app has one user, so no row names a user.
- `person_identifiers` is standalone: `person` matches `receivables.person` after lowercasing and collapsing spaces, not by foreign key. `receivable_match_prompts.candidate_ids` lists receivable ids as JSON, not as foreign keys.
- Several foreign keys are nullable (`fetch_rules.source_id`, `emails.source_id`, `emails.rule_id`, and the upload/transaction linkage columns), so rows can exist before the related record is known.

### Key Constraints
- `emails.message_id` is globally unique (prevents re-inserting the same email).
- `(source_id, remote_id)` is unique on `emails` (provider-scoped deduplication).
- `transactions` has a partial unique index on `(bank, reference_number, direction)` where `reference_number IS NOT NULL` (deduplicates transactions with known UTR/UPI reference numbers; direction is included so a debit and credit sharing a ref don't collide).
- `transactions` also has a partial lookup index on `reference_number` where it is non-null; ingest uses it to find an opposite-direction leg on a different linked or masked account and mark both transactions as `self_transfer`.
- `transactions.counterparty_source` is non-null and defaults to `bank`. It says where `counterparty` came from. A parser sets `user_alias` when the bank prints a label the user chose, such as an HDFC payee nickname. A label does not replace a name a bank states, and a bank name replaces a stored label. The column follows the name: a writer that changes one changes the other.
- `transactions.amount_source` is non-null and defaults to `bank`. `/api/transactions/apply` sets `manual` when it changes `amount` or `currency`. The card statement then pairs a manual row like a foreign-currency alert (card, date, merchant, not amount), writes the billed rupee amount over it, and sets it back to `bank`.
- `transactions.card_holder` is the cardholder that a card statement names for the row. Some banks print one card number for the primary card and each add-on, so `card_mask` alone cannot tell them apart. Statement import and enrichment set it; a one-time migration fills it from each stored statement reconciliation.
- `transactions.screenshot_flagged_at` is set when the 60-day screenshot sweep asks about a row with `source = screenshot`, so it asks once. The prompt's outbox row is owned by an `audit_interactions` row with `trigger = screenshot_flag`.
- `transactions.voided` marks a card charge that the bank cancelled before it settled. The user sets it. Cashflow figures, list totals and the bank cash bridge skip a voided row. Card statement matching skips it too, but alert de-duplication still matches it, so a reparse does not add the row again.
- `transactions` has a composite lookup index on `(category, transaction_date)`. Category first because a category filter with no date bounds — a drill-through from a category link, say — would otherwise scan the table, both for the rows and for the `count()` the pager needs; `transaction_date` second so a filter carrying both a category and a date range satisfies them from the one index instead of narrowing on dates and re-checking the category per row.
- `(account_id, card_mask)` is unique on `cards`.
- `statement_uploads` has a partial unique index on `account_id` where `is_active = 1`: each card has at most one active statement. The active statement is the latest by due date (a tie goes to the newer upload). An `after_flush` hook keeps the flag current. Only the active statement takes payment actions.
- `balance_snapshots` has a check constraint requiring exactly one source foreign key among `account_id`, `cas_upload_id`, and `manual_item_id`.
- `balance_snapshots` has SQLite partial unique indexes for account, investment, and manual snapshot upserts: `(account_id, category, as_of_date)`, `(portfolio_key, category, as_of_date)`, and `(manual_item_id, as_of_date)`.
- `telegram_outbound_deliveries` requires exactly one owner (`interaction_id` or `category_review_decision_id`) and has partial unique indexes on `(interaction_id, ordinal)` and `(category_review_decision_id, ordinal)`.
- `telegram_message_contexts` uniquely maps `(chat_id, message_id)` to the logical interaction/outbound row; `telegram_outbound_deliveries.delivery_token` is globally unique for Ref-token recovery.
- `telegram_outbound_deliveries` rows with either `abandoned` or `cancelled` status remain visible in the audit surface; cancellation preserves the delivery history when authorization changes.
- Pending confirmations and in-flight assistant writes check a hash over category, note, cashflow exclusion, date, account/card/reference identifiers, and the current categorization input state. The pending confirmation's nullable source-interaction foreign key binds an affirmative reply to the application-rendered clarification that authorized it. `audit_interactions.output_mode` records whether provider output used a strict schema or fallback JSON mode.
- `categories.bucket` is NULL on a built-in slug, whose bucket comes from the code map. A user-created category stores `expense` or `income`. An expense category counts in Spent, and an income category counts in income. The categorizer and the assistant put an expense category only on a debit and an income category only on a credit. A slug with neither stays uncategorized.
- `receivables.kind` is `receivable` or `payable`. `receivables.amount` must be positive and `status` is one of `open`, `settled`, `written_off`. A move to `settled` or `written_off` stamps `closed_at`; a move back to `open` clears it. An open receivable settles itself when its payment links pay the amount in full.
- `(receivable_id, transaction_id)` is unique on `receivable_links`, and `role` is `charge` or `payment`. For a receivable the charge is a debit and the payment a credit; a payable flips both. A partial unique index on `transaction_id` where `role = 'payment'` lets a payment row pay one receivable only, so its money counts once. A merge moves a deleted row's links to the keeper and drops a link the keeper already has (or a payment link when the keeper already pays a receivable); a plain delete drops them.
- `(person, kind, value)` is unique on `person_identifiers`, and `kind` is `counterparty`, `vpa` or `phone`. A counterparty value keeps only alphanumerics (4+); a VPA is lowercase `name@handle`; a phone is a 10-digit mobile number.
- `receivable_match_prompts.transaction_id` is unique, so a row is prompted once. `status` is `pending`, `linked` or `dismissed`; a tap acts only on a `pending` prompt. A merge or delete of the row removes its prompt and cancels its unsent message. The prompt's outbox row is owned by an `audit_interactions` row with `trigger = receivable_match`.
- `api_tokens.name`, `api_tokens.token_hash`, `passkeys.credential_id`, `web_sessions.token_hash` and `enrollment_codes.code_hash` are unique. A token, cookie or code is looked up by its hash only. An enrollment code is deleted when it adds a passkey. A WebAuthn challenge holds its kind (`enroll` or `login`), the enrollment code id and a 5-minute expiry, signed with an HMAC key that lives in process memory. A restart cancels a ceremony in flight. `spent_challenges` gets a row only after a passkey signs. A row is deleted 5 minutes after its challenge expires, so a replay that passed the expiry check just in time still finds it.
- `(portfolio_key, statement_date)` is unique on `cas_uploads` so re-importing the same CAS period replaces the prior upload.
- `investment_lots` carries a natural unique key `(cas_upload_id, source_ref, instrument_id, acquired_on, reference, source_occurrence)`. `source_occurrence` preserves genuine multiplicity inside one source statement, while idempotent normalization cannot insert the same occurrence twice. Rows repeated by overlapping CAS periods remain attached to every contributing upload; the investment service exposes a deterministic canonical multiset keyed by portfolio/source transaction identity/instrument/date/reference/quantity/cost and retains all contributing upload provenance. A lot is only created when the source states quantity, per-unit cost, cost basis, currency and acquisition date explicitly and consistently (`quantity * unit_cost == cost_basis` to the penny); value-only holdings and demat movements (CAS prints no cost) are excluded and reported as diagnostics, never fabricated into a lot. Acquisition cost facts are never derived from a current NAV/value. Current valuation facts are read separately from the latest statement per portfolio and preserve demat-account/folio identity even when the same ISIN is held in several sources. They remain available to the dashboard and to a future cost-basis feature.
- `snapshot_holdings` has nullable investment-detail columns (`instrument_id`, `quantity`, `unit_price`, `currency`, `cost_basis`, `acquired_on`). CAS ingestion still aggregates holdings by asset class for the net-worth breakdown, so these stay NULL on those rows; they are populated only when a holding represents a single instrument the CAS explicitly priced.

### Schema Migrations
There is no Alembic. Migrations are handled inline in `init_db()` via `try/except ALTER TABLE` blocks. A one-time migration removes a legacy `uq_transaction_dedup` constraint that was replaced by the partial index. Old databases keep the retired `extension_runs` and `extension_sync_state` tables, which no model reads; `init_db()` drops their `ext_sync_dirty_*` triggers.

## Email Polling Detail

```
For each enabled FetchRule grouped by EmailSource:
  Open one provider connection (IMAP or JMAP session)
  For Gmail (IMAP):
    Phase 0: SEARCH by FROM/SUBJECT/SINCE -> collect UIDs per rule
    Phase 1: Batch FETCH headers + X-GM-MSGID -> deduplicate by X-GM-MSGID
    Phase 1.5: Bulk check UIDs against DB remote_ids -> filter to genuinely new
    Phase 2: FETCH RFC822 for new UIDs only (capped by fetch_limit)
  For Fastmail (JMAP):
    Email/query with filter -> collect (remote_id, blobId) per rule
    Bulk check remote_ids against DB -> filter to new
    Download blobs only for new emails
  For each new email:
    Extract metadata (sender, subject, date)
    Try bank-email-parser -> Transaction
    If fail: try cc-parser PDF path -> StatementUpload + Transactions
    Save Email row + Transaction row (if any)
    link_transaction() -> set account_id / card_id
  Mark initial_backfill_done_at on rules whose search completed
  Update source.last_synced_at
```

## CC Statement Processing Detail

```
During polling (automatic):
  Email subject contains "statement" AND has a PDF attachment?
    Yes: extract PDF bytes
    Try parsing without password
    If encrypted: try stored statement_password from all CC accounts for the bank
    If still can't parse: save PDF to data/statements/, create StatementUpload(status=password_required)
    If parsed:
      Find or create matching Account by card last-4
      reconcile_statement() -> matched / missing / extra
      Auto-import all missing as Transaction rows
      enrich_matched_transactions() -> write statement narration to DB counterparty where blank
      Create StatementUpload with full reconciliation JSON

Manual upload (/statements):
  User selects account and uploads PDF (with optional password)
  Same reconciliation flow
  User can select which missing transactions to import
  User can retry with password (and optionally save it to the account for future use)
```

## Seed Scripts

### scripts/seed.py
Seeds all default fetch rules for supported banks. Safe to run multiple times (idempotent — skips rules that already exist by `(provider, sender, subject)`). After adding email sources via the web UI, re-running `seed.py` will also auto-assign `source_id` to any unlinked rules that match by provider.

```bash
uv run python scripts/seed.py
```

## API Routes

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/poll/status` | Returns current poll state, progress, last stats, last error |
| `POST` | `/api/transactions/{id}/note` | Update the freeform note on a transaction (JSON body: `{"note": "..."}`) |
| `POST` | `/api/transactions/apply` | Change note, category, cashflow exclusion, void state, amount and currency on many transactions as one unit; `dry_run` defaults to true. A card payment row, a statement row, and a row linked to a receivable (for a non-INR currency) refuse an amount or currency change |
| `POST` | `/api/sources/{id}/test` | Test connectivity for an email source; returns `{"ok": bool, "message"/"error": str}` |
| `GET` | `/api/categories` | List every category slug with its label, active flag and bank-scope cashflow bucket |
| `POST` | `/api/categories` | Create a user category (`{"slug", "bucket"?}`). The slug is normalized; `bucket` is `expense` (default) or `income`. A built-in slug, or an existing slug that already has a bucket, returns 409; an existing slug with no bucket gets the bucket; another bucket returns 422 |
| `GET` | `/api/merchant-rules` | List merchant→category rules |
| `POST` | `/api/merchant-rules` | Add or update a rule (`{"pattern", "category", "priority"?}`); the next categorization uses it |
| `DELETE` | `/api/merchant-rules/{id}` | Deactivate a rule; the next categorization stops using it, and a restart does not reseed it |
| `GET` | `/api/receivables?status=open` | List receivables with `paid`, `outstanding`, and linked row ids |
| `POST` | `/api/receivables` | Create a receivable (`kind` defaults to `receivable`, or `payable`; `person`, `amount`, `note`, optional `charge_transaction_ids`/`payment_transaction_ids`) |
| `PATCH` | `/api/receivables/{id}` | Change `amount`, `note`, `status`, or `person` |
| `POST`/`DELETE` | `/api/receivables/{id}/links[/{transaction_id}]` | Link a row with a `role`, or unlink it |
| `GET`/`POST` | `/api/receivables/identifiers` | List person identifiers, or store one (`person`, `kind` = `counterparty`/`vpa`/`phone`, `value`) |
| `POST` | `/api/mcp` | Read-only MCP server (stateless Streamable HTTP, one JSON-RPC message per POST). Needs an API token (`Authorization: Bearer fd_...`) and no `Origin`; the web session cookie is refused. Tools: the assistant's reads (`list_transactions`, `list_accounts`, `list_receivables`) and reports (`show_transactions`, `get_cashflow_summary`, `get_investment_flows`, `get_holdings`, `get_networth`, `get_card_dues`) |

All other routes are HTML (Jinja2 templates). Form submissions use POST + redirect (PRG pattern).

## Dev Tools

- `scripts/main.py` — CLI tool for listing/dumping emails from Gmail or Fastmail directly
- `scripts/populate.py` — Seed transactions from local `.eml` files in `data/`
- `scripts/seed.py` — Seed fetch rules for all known bank senders (idempotent)
- `scripts/synth/` — Deterministic synthetic seed (`uv run python -m scripts.synth …`; see [Synthetic seed](#synthetic-seed))

## Related Projects

- **bank-email-parser** — Library that parses transaction alert emails from 12 Indian banks into structured data. Used as a dependency.
- **cc-parser** — Library that parses CC statement PDFs from 9 Indian banks. Used as a dependency for statement reconciliation.

## License

[MIT](LICENSE)
