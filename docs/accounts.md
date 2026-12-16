# Accounts, cards and credentials

## Account and Card Management
- **Accounts** represent bank accounts, savings accounts, or credit cards. Each has a bank, label, type, and optional account number (last-4 or full number).
- **Cards** are physical cards linked to an account. An account can have multiple cards (primary + addon cards). Each card has a `card_mask` (e.g. `XX1111`).
- **Addon card support**: Multiple cards can be linked to a single credit card account (e.g. primary + spouse addon). The linker resolves transactions to the correct card and parent account.
- **Family add-on cards**: The rules set the `family` category on spends, refunds and cashback of a family add-on card. Mark the card as a family add-on in the card form when the issuer gives the add-on its own mask. When the issuer prints the primary mask for all holders, put the holder names in the `categorization.family_card_holders` setting. A manual category stays. To set old rows, run `uv run python scripts/categorize_backfill.py --family --rules-only`.
- **Family payers**: Put family members' names, as bank narrations print them, in the `categorization.family_payers` setting. A credit from one of them into a bank account gets the `family` category. A debit to them is not changed, because it can be a card bill they pay for you. Your own transfers stay `self_transfer`, even when the narration has a parent's name. The names are also censored before the LLM sees text.

## Transaction-to-Account Linking (`services/linker.py`)
Every transaction is auto-linked to an Account (and optionally a Card) using a four-level lookup cascade:

1. **card_mask -> cards table** — sets both `card_id` and `account_id`. Handles all mask formats (`XX1111`, `xx2222`, `XXXXXXX3333`, `XXXX XXXX XXXX 4444`, `5555`, etc.) by extracting the last-4 digits.
2. **card_mask -> accounts table** — fallback for cards stored as Account rows (e.g. debit cards with `account_number` = last-4).
3. **account_mask -> accounts table** — for savings/current account masks.
4. **bank-only fallback** — links to the sole account for a bank, but only when exactly one account exists (avoids silent misattribution when a bank has both savings and CC accounts).

Linking is performed inline during polling.

## Encrypted Credential Storage
- Email source credentials (Gmail app password, Fastmail API token) are encrypted with Fernet before storage.
- CC statement passwords are also stored Fernet-encrypted on the Account row.
- `EMAIL_SOURCE_MASTER_KEY` in `.env` is the Fernet key. If it is unset and the database holds email credentials or secret settings, startup stops. `ALLOW_EPHEMERAL_MASTER_KEY=true` starts anyway with a temporary key, and the stored credentials do not decrypt.
