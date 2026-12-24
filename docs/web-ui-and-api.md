# Web UI and API

## Web UI
- **Dashboard** (`/`): Month-to-date stats (debit/credit/net flow, transaction count), operational stats (total emails, active rules), recent transactions, poll status and trigger.
- **Transactions** (`/transactions`): Paginated list (50/page) with filtering by bank, account, card, direction, and date range. Sortable by date, amount, bank, or counterparty. Clicking a row opens a detail modal.
- **Transaction Notes**: Each transaction has an editable note field that auto-saves via `POST /api/transactions/{id}/note`.
- **Transaction Tags**: The detail modal edits the tags of a transaction, such as `2026-trip`. The list filters by tag, and adds or removes one tag on the selected rows.
- **Original Email Viewer**: Re-fetches the raw email from the provider on demand and renders the HTML body in a sandboxed iframe with restrictive CSP headers.
- **Emails** (`/emails`): Last 200 fetched emails with status (pending/parsed/failed/skipped).
- **Accounts** (`/accounts`): CRUD for bank accounts and credit cards.
- **Email Sources** (`/sources`): CRUD for Gmail/Fastmail credentials. Test connectivity with `POST /api/sources/{id}/test`.
- **Rules** (`/rules`): CRUD for fetch rules (sender, subject, folder, bank, source assignment). Rules can be enabled/disabled individually.
- **Owed** (`/receivables`): Read-only lists of open receivables ("Owed to me") and payables ("I owe") with amount, paid, outstanding, and links to the charge and payment rows.
- **Pairs** (`/transfer-pairs`): Self-transfer legs with no other leg, each with candidate rows on another bank account (opposite direction, amount within ₹1, date within 3 days). **Pair** makes a candidate a self-transfer.
- **Statements** (`/statements`): CC statement upload, reconciliation view, import controls, retry with password, and reprocess-failed-emails action.

## API Routes

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/poll/status` | Returns current poll state, progress, last stats, last error |
| `POST` | `/api/poll` | Start an email poll now, like the poll button. Returns `{"started": bool}`; `false` when a poll already runs |
| `POST` | `/api/emails/reparse-all-failed`, `/api/sms/reparse-all-failed` | Reparse every failed email, or every pending or failed SMS, like the bulk buttons. Returns the counts |
| `POST` | `/api/statements/reprocess-failed` | Read each failed email that has a PDF again as a CC or bank statement. Returns `{"processed": n}` |
| `POST` | `/api/transactions/{id}/note` | Update the freeform note on a transaction (JSON body: `{"note": "..."}`) |
| `POST` | `/api/transactions/{id}/tags` | Replace the tags on a transaction (JSON body: `{"tags": ["2026-trip"]}`). A tag holds lowercase letters, digits, `.`, `_` and `-`; a leading `#` and capitals are normalized |
| `POST` | `/api/transactions/tags/bulk-add`, `/api/transactions/tags/bulk-remove` | Add or remove one tag on many transactions (`{"ids": [...], "tag": "..."}`); `GET /api/transactions?tag=` lists the rows that carry a tag |
| `POST` | `/api/transactions/apply` | Change note, category, cashflow exclusion, void state, amount and currency on many transactions as one unit; `dry_run` defaults to true. A card payment row, a statement row, and a row linked to a receivable (for a non-INR currency) refuse an amount or currency change |
| `POST` | `/api/sources/{id}/test` | Test connectivity for an email source; returns `{"ok": bool, "message"/"error": str}` |
| `GET` | `/api/categories` | List every category slug with its label, active flag and bank-scope cashflow bucket |
| `POST` | `/api/categories` | Create a user category (`{"slug", "bucket"?}`). The slug is normalized; `bucket` is `expense` (default) or `income`. A built-in slug, or an existing slug that already has a bucket, returns 409; an existing slug with no bucket gets the bucket; another bucket returns 422 |
| `GET` | `/api/merchant-rules` | List merchant→category rules |
| `POST` | `/api/merchant-rules` | Add or update a rule (`{"pattern", "category", "priority"?}`); the next categorization uses it |
| `DELETE` | `/api/merchant-rules/{id}` | Deactivate a rule; the next categorization stops using it, and a restart does not reseed it |
| `GET` | `/api/reconcile/transfer-pairs` | List unpaired self-transfer legs with their candidate rows, nearest first. Read only |
| `POST` | `/api/reconcile/transfer-pairs/{leg_id}/{candidate_id}` | Make a listed candidate a self-transfer. Adds no row; a repeat returns `already_paired: true`. 404 for a missing row, 409 when the rows changed after the list |
| `GET` | `/api/receivables?status=open` | List receivables with `paid`, `outstanding`, and linked row ids |
| `POST` | `/api/receivables` | Create a receivable (`kind` defaults to `receivable`, or `payable`; `person`, `amount`, `note`, optional `charge_transaction_ids`/`payment_transaction_ids`) |
| `PATCH` | `/api/receivables/{id}` | Change `amount`, `note`, `status`, or `person` |
| `POST`/`DELETE` | `/api/receivables/{id}/links[/{transaction_id}]` | Link a row with a `role`, or unlink it |
| `GET`/`POST` | `/api/receivables/identifiers` | List person identifiers, or store one (`person`, `kind` = `counterparty`/`vpa`/`phone`, `value`) |
| `GET` | `/api/statements/cc/{id}/payments` | Payment state of a CC statement: status, paid amount, remaining, the credits that pay it, and the pending provisional payment SMS (`sms_id`) |
| `POST` | `/api/statements/cc/{id}/payment` | Mark a CC statement paid or unpaid by hand (`{"action": "mark_paid"}` or `"mark_unpaid"`). 409 when a newer statement replaced it |
| `POST` | `/api/statements/cc/{id}/settle-sms/{sms_id}` | Record a pending provisional payment SMS as a credit of the statement, when the bank never sends the settlement message. A repeated call adds no second credit. 409 when a credit of the same amount waits for a Telegram answer |
| `POST` | `/api/statements/cc/upload`, `/api/statements/bank/upload` | Upload a statement PDF as a multipart form (`account_id`, `file`, optional `password`, `dry_run`). `dry_run` defaults to `true`: parse and reconcile only. `dry_run=false` stores the statement and imports its missing rows, like the upload form. 404 for an unknown account of that type, 422 when a dry run does not parse |
| `POST` | `/api/accounts` | Create an account (`bank`, `label`, `type`, optional `account_number`), like the form. A credit card with a number gets a primary card; orphan rows of the bank link to it. 201 with the account |
| `PATCH` | `/api/accounts/{id}` | Change only the fields sent (`bank`, `label`, `type`, `account_number`, `statement_password`, `statement_password_hint`). A new password is stored encrypted, is never returned, and retries the statements that wait for it. Null clears the number, password and hint; null for `bank`, `label` or `type` gives 422 |
| `DELETE` | `/api/accounts/{id}?dry_run=` | Delete an account and its cards. Transactions stay and lose the link. `dry_run` defaults to `true` and only counts the linked rows. 409 when the account has a statement or a balance snapshot |
| `POST`/`PATCH`/`DELETE` | `/api/accounts/{id}/cards[/{card_id}]` | Add a card (`card_mask`, `label`, `is_primary`, `is_family`; 409 for a mask the account has), change only the fields sent, or delete it (`dry_run` defaults to `true`) |
| `GET`/`POST` | `/api/rules` | List the email fetch rules, or create one like the form (`bank`, optional `sender`, `subject`, `folder`, `source_id`, `provider`, `email_kind`). A rule with a source takes the provider of the source; an unknown `source_id` gives 404 |
| `PATCH`/`DELETE` | `/api/rules/{id}` | Change only the fields sent (`enabled` false pauses the rule; null clears an optional filter), or delete it (`dry_run` defaults to `true`) |
| `GET`/`POST` | `/api/sources` | List the email sources, or create one (`provider` `gmail` or `fastmail`, `label`, `account_identifier`, `credential_value`). The credential is stored encrypted and never returned |
| `PATCH`/`DELETE` | `/api/sources/{id}` | Change only the fields sent: `label`, `account_identifier`, `credential_value` (replaces the stored one; a 422 never echoes it), `active`. The provider cannot change, or delete it. Its rules stay and lose the link. `dry_run` defaults to `true` and counts them |
| `GET` | `/api/settings` | The settings that the settings page shows, with their type, category and choices. A secret has no value, only `is_set` |
| `PATCH` | `/api/settings` | `{"values": {key: value}}` changes only the keys sent. A boolean that is not sent keeps its value; a boolean must be a JSON boolean. One invalid value saves nothing (422, without the sent values). An empty secret clears it. `telegram.base_url`, `telegram.chat_id` and `openai.base_url` change only on the settings page (422). A Telegram change restarts the services. API tokens, passkeys and web sessions stay on the settings page, and no MCP tool changes settings |
| `GET`/`POST` | `/api/networth/manual` | List the manual assets and liabilities with their values (newest first, each with a `snapshot_id`), or create one with its first value (`name`, `kind`, `category`, `value`, `as_of_date`, `notes`), like the form |
| `POST` | `/api/networth/manual/{id}/values`, `/api/networth/manual/{id}/deactivate` | Record a value on a date (it replaces a value on that date), or hide the item from the net worth. Its values stay |
| `PUT`/`DELETE` | `/api/networth/manual/values/{snapshot_id}` | Change the value and date of one recorded value (409 when the item has a value on the new date), or delete it (`dry_run` defaults to `true`) |
| `DELETE` | `/api/statements/{cc\|bank}/{id}?dry_run=` | Delete a statement and its PDF, like the delete button. Its transactions stay and lose the link. `dry_run` defaults to `true` and only counts them. 404 for an unknown statement |
| `POST` | `/api/mcp` | MCP server (stateless Streamable HTTP, one JSON-RPC message per POST). Needs an API token (`Authorization: Bearer fd_...`) and no `Origin`; the web session cookie is refused. Tools: the assistant's reads (`list_transactions`, `list_accounts`, `list_receivables`), reports (`show_transactions`, `get_cashflow_summary`, `get_investment_flows`, `get_holdings`, `get_networth`, `get_card_dues`), card bill tools (`list_card_payments`; the writes `set_card_bill_status` and `settle_card_payment`), `delete_statement` (a dry run unless `dry_run` is false), manual item tools (`list_manual_items`; the writes `create_manual_item`, `record_manual_value`, `deactivate_manual_item`, `edit_manual_value` and `delete_manual_value`, a dry run unless `dry_run` is false), the ops writes `start_email_poll` and `reparse_failed` (`source` = `emails`, `sms` or `statements`), fetch rule tools (`list_fetch_rules`; the writes `create_fetch_rule`, `update_fetch_rule` and `delete_fetch_rule`, a dry run unless `dry_run` is false), account tools (`create_account`, `update_account`, `delete_account`, `add_card`, `update_card`, `delete_card`; the deletes are dry runs unless `dry_run` is false, and no tool takes a statement password), and self-transfer pair tools (`list_self_transfer_pairs`; the write `pair_self_transfer`). Item names and notes are redacted. Email sources have no MCP tools because they hold mailbox credentials |

All other routes are HTML (Jinja2 templates). Form submissions use POST + redirect (PRG pattern).
