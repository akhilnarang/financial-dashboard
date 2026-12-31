# Database

## Database Models

| Model | Table | Purpose |
|-------|-------|---------|
| `EmailSource` | `email_sources` | Gmail/Fastmail account with encrypted credentials and sync cursor |
| `FetchRule` | `fetch_rules` | Sender/subject/folder/bank match rule linked to a source |
| `Email` | `emails` | One row per fetched email; tracks parse status and links to a rule |
| `Transaction` | `transactions` | Parsed financial transaction; links to email, account, card |
| `TransactionTag` | `transaction_tags` | One tag on a transaction; unique per transaction and tag |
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
| `FxRate` | `fx_rates` | The INR value of one unit of a foreign currency on one day, from the ECB reference rates. The transactions page shows an approximate INR value for a foreign-currency row with it |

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

    TRANSACTION_TAGS {
        int id PK
        int transaction_id FK
        string tag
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

    FX_RATES {
        string currency PK
        date day PK
        decimal inr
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
    TRANSACTIONS ||--o{ TRANSACTION_TAGS : tagged_as
    TRANSACTIONS ||--o{ RECEIVABLE_LINKS : charges_or_pays
    TRANSACTIONS ||--o| RECEIVABLE_MATCH_PROMPTS : prompts
    TELEGRAM_OUTBOUND_DELIVERIES ||--o| RECEIVABLE_MATCH_PROMPTS : delivers
```

`transactions.category` references `categories.slug` as a soft (application-enforced) link — SQLite foreign-key enforcement is intentionally off, so there is no DB-level FK constraint.

Relationship notes:
- `transactions.account_id` and `transactions.card_id` are the canonical account/card links after the linker runs; `card_mask` and `account_mask` remain as parser-derived denormalized hints.
- `balance_snapshots.portfolio_key` is a CAS forward-fill key for investment rows, not a foreign key. Parser/linker hints such as `card_mask` and `account_mask` remain denormalized text.
- `settings` is intentionally standalone and has no foreign-key links.
- `api_tokens`, `passkeys`, `web_sessions`, `enrollment_codes`, `spent_challenges` and `fx_rates` are standalone. The app has one user, so no row names a user.
- `person_identifiers` is standalone: `person` matches `receivables.person` after lowercasing and collapsing spaces, not by foreign key. `receivable_match_prompts.candidate_ids` lists receivable ids as JSON, not as foreign keys.
- Several foreign keys are nullable (`fetch_rules.source_id`, `emails.source_id`, `emails.rule_id`, and the upload/transaction linkage columns), so rows can exist before the related record is known.

### Key Constraints
- `emails.message_id` is globally unique (prevents re-inserting the same email).
- `(source_id, remote_id)` is unique on `emails` (provider-scoped deduplication).
- `transactions` has a partial unique index on `(bank, reference_number, direction)` where `reference_number IS NOT NULL` (deduplicates transactions with known UTR/UPI reference numbers; direction is included so a debit and credit sharing a ref don't collide).
- `(transaction_id, tag)` is unique on `transaction_tags`. A merge moves the tags of the removed transaction to the kept one. SQLite does not enforce the foreign key, so the ORM delete of a transaction removes its tags. The phantom delete refuses a row that carries a tag.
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
- A bank row in `balance_snapshots` comes only from a statement. Net worth adds the days between statements when it reads: the latest balance that an alert states, changed by the later transactions. These values are not stored.
- `balance_snapshots` has SQLite partial unique indexes for account, investment, and manual snapshot upserts: `(account_id, category, as_of_date)`, `(portfolio_key, category, as_of_date)`, and `(manual_item_id, as_of_date)`.
- `telegram_outbound_deliveries` requires exactly one owner (`interaction_id` or `category_review_decision_id`) and has partial unique indexes on `(interaction_id, ordinal)` and `(category_review_decision_id, ordinal)`.
- `telegram_message_contexts` uniquely maps `(chat_id, message_id)` to the logical interaction/outbound row; `telegram_outbound_deliveries.delivery_token` is globally unique for Ref-token recovery.
- `telegram_outbound_deliveries` rows with either `abandoned` or `cancelled` status remain visible in the audit surface; cancellation preserves the delivery history when authorization changes.
- Pending confirmations and in-flight assistant writes check a hash over category, note, cashflow exclusion, date, account/card/reference identifiers, and the current categorization input state. The pending confirmation's nullable source-interaction foreign key binds an affirmative reply to the application-rendered clarification that authorized it. `audit_interactions.output_mode` records whether provider output used a strict schema or fallback JSON mode. It is `rule` when a reply rule answered and no model ran.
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
