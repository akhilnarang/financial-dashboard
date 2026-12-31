# Telegram

## Telegram Notifications
- When `telegram.enabled` is on and `telegram.bot_token` and `telegram.chat_id` are set in Settings, the app sends real-time transaction notifications to a Telegram chat after each new transaction is parsed.
- Reply to a notification message to set a note on the transaction.

### Conversational transaction assistant

Set `telegram.assistant_enabled` to `true` in Settings to enable the assistant.
`/ask` starts a fresh conversation; otherwise only a reply to a bot message is
accepted. Conversations retain their reply context for 24 hours, then expire.
The assistant can answer questions about transactions, set or clear a note,
set an existing category, create a category after a Yes tap, exclude a transaction from cashflow, or create an
explicitly requested merchant rule. Aggregate financial questions are rejected
until the assistant has a report-backed totals tool. Clear
requests are applied directly; ambiguity produces a question or category
buttons. A reply that is only a category name or a known phrase, such as "CC
bill", is read by fixed rules (`services/assistant/reply_rules.py`) before the
model. Category-button choices and every assistant mutation are audited.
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

### UPI screenshots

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

### Receivable payment prompts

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
