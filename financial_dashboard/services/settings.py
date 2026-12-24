"""DB-backed application settings with in-memory caching.

Settings are stored in a simple key-value ``settings`` table. Metadata
(label, type, category, defaults) lives in SETTINGS_REGISTRY — adding a
new setting only requires a registry entry, no DB migration.

All runtime reads hit an in-memory cache (no DB round-trips in the hot
path). The cache is populated at startup via load_all_settings() and
refreshed on every write.
"""

import json
import logging
from dataclasses import dataclass
from typing import Literal, Mapping, NamedTuple

from pydantic import JsonValue
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from financial_dashboard.config import get_fernet, settings
from financial_dashboard.db import Account, EmailSource, Setting, async_session

logger = logging.getLogger(__name__)


@dataclass
class SettingDef:
    default: str
    data_type: Literal["str", "int", "bool", "json"]
    category: str
    label: str
    description: str = ""
    secret: bool = False
    internal: bool = False  # not shown in the settings UI; never set via the form
    choices: tuple[str, ...] = ()  # allowed values; empty means free text


SETTINGS_REGISTRY: dict[str, SettingDef] = {
    "telegram.bot_token": SettingDef(
        default="",
        data_type="str",
        category="Telegram",
        label="Bot Token",
        description="Create a bot via @BotFather on Telegram and paste the token here",
        secret=True,
    ),
    "telegram.chat_id": SettingDef(
        default="",
        data_type="int",
        category="Telegram",
        label="Chat ID",
        description="Your Telegram chat ID — send /start to @userinfobot to find it",
    ),
    "telegram.base_url": SettingDef(
        default="",
        data_type="str",
        category="Telegram",
        label="Bot API Base URL",
        description="Override the Bot API server (e.g. a local Bot API server). Leave blank for the default https://api.telegram.org/bot",
    ),
    "app.base_url": SettingDef(
        default="",
        data_type="str",
        category="General",
        label="Dashboard Base URL",
        description="Public base URL of this dashboard (e.g. http://localhost:8000), "
        "used to build clickable links in Telegram notifications. Blank omits links.",
    ),
    "telegram.enabled": SettingDef(
        default="false",
        data_type="bool",
        category="Telegram",
        label="Enable Telegram Integration",
    ),
    "telegram.assistant_enabled": SettingDef(
        default="false",
        data_type="bool",
        category="Telegram",
        label="Enable Transaction Assistant",
        description="Allow /ask, conversational replies, category buttons, and receipt attachments",
    ),
    "telegram.notify_transactions": SettingDef(
        default="true",
        data_type="bool",
        category="Telegram",
        label="Transaction Notifications",
        description="Send a message for each new transaction",
    ),
    "telegram.notify_reminders": SettingDef(
        default="true",
        data_type="bool",
        category="Telegram",
        label="Payment Due Reminders",
        description="Send reminders before credit card due dates",
    ),
    "telegram.notify_payment_received": SettingDef(
        default="true",
        data_type="bool",
        category="Telegram",
        label="Payment Received Detection",
        description="Auto-mark reminders as paid when payment emails arrive",
    ),
    "telegram.bulk_threshold": SettingDef(
        default="5",
        data_type="int",
        category="Telegram",
        label="Bulk Summary After",
        description="Send a summary instead of individual messages above this count",
    ),
    "telegram.reminder_days_before": SettingDef(
        default="[7, 3, 1, 0]",
        data_type="json",
        category="Telegram",
        label="Reminder Schedule",
        description="Days before due date to send reminders",
    ),
    "poll_interval_minutes": SettingDef(
        default="15",
        data_type="int",
        category="Polling",
        label="Poll Interval",
        description="Minutes between email checks",
    ),
    "poll_fetch_limit_per_rule": SettingDef(
        default="50",
        data_type="int",
        category="Polling",
        label="Fetch Limit Per Rule",
        description="Max emails to fetch per rule per cycle",
    ),
    "cas_auto_fetch_enabled": SettingDef(
        default="false",
        data_type="bool",
        category="Net Worth",
        label="Auto-fetch CAS emails",
        description="Poll NSDL-CAS@nsdl.co.in and eCAS@cdslstatement.com daily "
        "and ingest depository CAS PDFs into Net Worth. Requires PAN below.",
    ),
    "cas_pan": SettingDef(
        default="",
        data_type="str",
        category="Net Worth",
        label="CAS PAN",
        description="PAN used to decrypt the CAS PDFs (stored encrypted)",
        secret=True,
    ),
    "openai.api_key": SettingDef(
        default="",
        data_type="str",
        category="Categorization",
        label="OpenAI API Key",
        description="API key for the OpenAI-compatible categorization provider (stored encrypted)",
        secret=True,
    ),
    "openai.model": SettingDef(
        default="gpt-4o-mini",
        data_type="str",
        category="Categorization",
        label="OpenAI Model",
    ),
    "openai.vision_model": SettingDef(
        default="gpt-6-luna",
        data_type="str",
        category="Categorization",
        label="OpenAI Vision Model",
        description="Reads UPI screenshots sent to the Telegram bot",
    ),
    "openai.base_url": SettingDef(
        default="",
        data_type="str",
        category="Categorization",
        label="OpenAI Base URL",
        description="OpenAI-compatible endpoint, e.g. https://host/openai/v1",
    ),
    "openai.reasoning_effort": SettingDef(
        default="",
        data_type="str",
        category="Categorization",
        label="OpenAI Reasoning Effort",
        description="low, medium or high. Set this for a reasoning model, which "
        "refuses an explicit temperature. Leave empty for all other models.",
        choices=("low", "medium", "high"),
    ),
    "categorization.enabled": SettingDef(
        default="false",
        data_type="bool",
        category="Categorization",
        label="Enable LLM Categorization",
        description="Use the LLM for transactions the rules can't classify",
    ),
    "categorization.confidence_threshold": SettingDef(
        default="0.6",
        data_type="str",
        category="Categorization",
        label="Confidence Threshold",
        description="LLM results below this confidence route to manual review",
    ),
    "categorization.self_identifiers": SettingDef(
        default="",
        data_type="str",
        category="Categorization",
        label="Self Identifiers",
        description="Comma-separated tokens that identify YOUR OWN accounts — first name, "
        "phone, UPI handles, acct last-4. Drives self_transfer detection AND is censored "
        "before sending to the LLM. e.g. your first name, a phone number, a UPI handle you own",
    ),
    "categorization.hidden_identifiers": SettingDef(
        default="",
        data_type="str",
        category="Categorization",
        label="Hidden Identifiers",
        description="Comma-separated family/private tokens to censor before sending to the "
        "LLM but NOT treat as self. e.g. names of family members whose transfers you receive",
    ),
    "categorization.family_payers": SettingDef(
        default="",
        data_type="str",
        category="Categorization",
        label="Family Payers",
        description="Comma-separated names of family members, as bank narrations print "
        "them. A credit from them into a bank account gets the family category. A debit "
        "to them is not changed. These names are also censored before the LLM sees text.",
    ),
    "categorization.family_card_holders": SettingDef(
        default="",
        data_type="str",
        category="Categorization",
        label="Family Card Holders",
        description="Comma-separated full names of family add-on card holders, as the "
        "card statement prints them. Spends by these holders get the family category. "
        "Use this when the add-on card has the same number as your card. "
        "Do not put your own name here.",
    ),
    "category_vocab_version": SettingDef(
        default="1",
        data_type="int",
        category="Categorization",
        label="Vocabulary Version",
        description="Internal: bumped when a category is added; triggers re-categorization",
        internal=True,
    ),
}


_cache: dict[str, str] = {}
_JSON_TYPES = {
    "str": "string",
    "int": "number or a numeric string",
    "json": "list of numbers",
    "bool": "boolean",
}
# These keys choose where the bot token and the LLM key go, and who controls
# the bot. An API token must not change them.
WEB_ONLY_KEYS = frozenset({"telegram.base_url", "telegram.chat_id", "openai.base_url"})
TELEGRAM_RESTART_KEYS = frozenset(
    {"telegram.bot_token", "telegram.chat_id", "telegram.enabled", "telegram.base_url"}
)


class ParsedValue(NamedTuple):
    """One checked setting value. ``value`` is None when ``error`` is set."""

    value: str | None
    error: str | None


class FormUpdates(NamedTuple):
    """The parsed values of a settings form, and the reasons it is invalid."""

    updates: dict[str, str]
    errors: list[str]


def get_all_settings() -> dict[str, str]:
    """Return a snapshot of all cached settings.

    Returns:
        A copy of the cache. A change to the copy does not change the cache.
    """
    return dict(_cache)


def get_setting(key: str, default: str | None = None) -> str | None:
    """Read a setting from cache. Falls back to registry default, then *default*.

    Args:
        key: The key of the setting.
        default: The value for a key that is not in the cache and not in the registry.

    Returns:
        The value of the setting as text.
    """
    if key in _cache:
        return _cache[key]
    defn = SETTINGS_REGISTRY.get(key)
    if defn is not None:
        return defn.default
    return default


def get_setting_bool(key: str, default: bool = False) -> bool:
    """Read a setting as a boolean.

    Args:
        key: The key of the setting.
        default: The value when the setting has no value.

    Returns:
        True when the text is ``true``, ``1`` or ``yes``. The match ignores
        case.
    """
    val = get_setting(key)
    if val is None:
        return default
    return val.lower() in ("true", "1", "yes")


def get_setting_int(key: str, default: int = 0) -> int:
    """Read a setting as an integer.

    Args:
        key: The key of the setting.
        default: The value when the setting has no value or is not a number.

    Returns:
        The integer value.
    """
    val = get_setting(key)
    if val is None:
        return default
    try:
        return int(val)
    except ValueError, TypeError:
        return default


def get_setting_json(key: str, default: list[int] | None = None) -> list[int] | None:
    """Read a setting that holds a JSON list.

    Args:
        key: The key of the setting.
        default: The value when the setting has no value or is not valid JSON.

    Returns:
        The decoded value.
    """
    val = get_setting(key)
    if val is None:
        return default
    try:
        return json.loads(val)
    except json.JSONDecodeError, TypeError:
        return default


def get_self_identifier_tokens() -> tuple[str, ...]:
    """Tokens that identify the account holder's own accounts (for self_transfer
    detection).

    Returns:
        The tokens of the comma-separated setting, without blank entries.
    """
    raw = get_setting("categorization.self_identifiers") or ""
    return tuple(t.strip() for t in raw.split(",") if t.strip())


def get_family_payer_tokens() -> tuple[str, ...]:
    """Give the names of family members whose credits are family money.

    Returns:
        The comma-separated tokens of ``categorization.family_payers``.
    """
    raw = get_setting("categorization.family_payers") or ""
    return tuple(t.strip() for t in raw.split(",") if t.strip())


def get_redact_name_tokens() -> tuple[str, ...]:
    """Name fragments to mask before sending text to the LLM.

    Returns the deduplicated union of self_identifiers, hidden_identifiers and
    family_payers. All are censored before the LLM sees them; only
    self_identifiers also trigger self_transfer detection.

    Returns:
        The tokens in the order of first use.
    """
    keys = (
        "categorization.self_identifiers",
        "categorization.hidden_identifiers",
        "categorization.family_payers",
    )
    tokens = [
        t.strip()
        for key in keys
        for t in (get_setting(key) or "").split(",")
        if t.strip()
    ]
    return tuple(dict.fromkeys(tokens))


def get_openai_api_key() -> str:
    """OpenAI-compatible API key. DB setting `openai.api_key` takes precedence;
    falls back to the OPENAI_API_KEY .env value for local runs.

    Returns:
        The API key. Empty when none is set.
    """
    return get_setting("openai.api_key") or settings.openai_api_key


def get_openai_vision_model() -> str:
    """Vision model that reads screenshots. A blank setting uses the default.

    Returns:
        The model id.
    """
    return (
        get_setting("openai.vision_model")
        or SETTINGS_REGISTRY["openai.vision_model"].default
    )


def get_openai_base_url() -> str:
    """OpenAI-compatible base URL. DB setting `openai.base_url` takes precedence;
    falls back to the OPENAI_BASE_URL .env value.

    Returns:
        The base URL. Empty when none is set.
    """
    return get_setting("openai.base_url") or settings.openai_base_url


def is_telegram_configured() -> bool:
    """Tell if the Telegram bot can send messages.

    Returns:
        True when Telegram is enabled and has a bot token and a chat id.
    """
    return (
        get_setting_bool("telegram.enabled")
        and bool(get_setting("telegram.bot_token"))
        and get_setting_int("telegram.chat_id") != 0
    )


def should_notify_transactions() -> bool:
    """Tell if a new transaction must be announced on Telegram.

    Returns:
        True when Telegram is configured and transaction notifications are on.
    """
    return is_telegram_configured() and get_setting_bool("telegram.notify_transactions")


def get_telegram_chat_id() -> int:
    """Read the one chat that the bot talks to.

    Returns:
        The chat id. 0 when none is set.
    """
    return get_setting_int("telegram.chat_id")


def is_telegram_assistant_enabled() -> bool:
    """Return the single rollout flag for all conversational Telegram paths.

    Returns:
        True when the assistant is enabled.
    """
    return get_setting_bool("telegram.assistant_enabled", False)


def get_telegram_bot_token() -> str:
    """Read the token of the Telegram bot.

    Returns:
        The token. Empty when none is set.
    """
    return get_setting("telegram.bot_token", "") or ""


def get_app_base_url() -> str:
    """Dashboard base URL for links in notifications (e.g. http://host:8000).
    Empty when unset; trailing slash stripped.

    Returns:
        The base URL without a slash at the end.
    """
    return (get_setting("app.base_url") or "").rstrip("/")


def get_telegram_base_url() -> str | None:
    """Optional Bot API base URL override. None falls back to PTB's default
    (https://api.telegram.org/bot).

    A trailing slash is stripped: PTB appends the bot token directly to this
    value, so the URL must end at ``…/bot`` (the default is literally
    ``https://api.telegram.org/bot``). A trailing slash would otherwise yield
    ``…/bot/<token>`` and break every request.

    Returns:
        The base URL, or None when none is set.
    """
    return (get_setting("telegram.base_url", "") or "").strip().rstrip("/") or None


def get_grouped_settings() -> dict[str, list[dict]]:
    """Build settings grouped by category for the template.

    Returns:
        A mapping of category to the settings in it. Internal settings are
        left out. A secret has an empty value and a flag that tells if it is
        set.
    """
    current = get_all_settings()
    grouped: dict[str, list[dict]] = {}
    for key, defn in SETTINGS_REGISTRY.items():
        if defn.internal:
            continue
        cat = defn.category
        if cat not in grouped:
            grouped[cat] = []
        val = current.get(key, defn.default)
        grouped[cat].append(
            {
                "key": key,
                "value": val if not defn.secret else "",
                "is_set": bool(val) if defn.secret else None,
                "label": defn.label,
                "type": defn.data_type,
                "description": defn.description,
                "secret": defn.secret,
            }
        )
    return grouped


def parse_form_updates(
    form: Mapping[object, object],
) -> FormUpdates:
    """Parse and validate a settings form submission.

    Returns (updates, errors). If errors is non-empty, updates should not
    be saved.

    Args:
        form: The submitted form fields.

    Returns:
        The value to store for each setting, and the validation errors. A
        boolean that is absent from the form is stored as false. A secret
        that is left blank keeps its stored value.
    """
    updates: dict[str, str] = {}
    errors: list[str] = []
    for key, defn in SETTINGS_REGISTRY.items():
        if defn.internal:
            continue
        if defn.data_type == "bool":
            updates[key] = "true" if form.get(key) else "false"
            continue
        raw = form.get(key)
        if raw is None:
            continue
        raw = str(raw).strip()
        if defn.secret and raw == "":
            continue
        value, error = _parse_text(defn, raw)
        if error:
            errors.append(error)
        elif value is not None:
            updates[key] = value
    return FormUpdates(updates, errors)


def parse_patch_updates(values: Mapping[str, JsonValue]) -> FormUpdates:
    """Parse and validate a partial settings update from the JSON API.

    Only the given keys change. A boolean must be a JSON boolean, so an
    absent boolean is never written false. A text setting takes a string, a
    number setting a number, and a list setting a list of numbers. An empty
    secret clears it. The keys in ``WEB_ONLY_KEYS`` are refused.

    Args:
        values: The new value for each setting key.

    Returns:
        The value to store for each given setting, and the validation errors.
    """
    updates: dict[str, str] = {}
    errors: list[str] = []
    for key, raw in values.items():
        defn = SETTINGS_REGISTRY.get(key)
        if defn is None or defn.internal:
            errors.append(f"{key}: not a setting")
            continue
        if key in WEB_ONLY_KEYS:
            errors.append(f"{key}: change it on the settings page")
            continue
        value, error = _parse_json_value(defn, raw)
        if error:
            errors.append(error)
        elif value is not None:
            updates[key] = value
    return FormUpdates(updates, errors)


def _parse_json_value(defn: SettingDef, raw: JsonValue) -> ParsedValue:
    """Check one JSON value against the type of its setting.

    Args:
        defn: The setting.
        raw: The sent value.

    Returns:
        The value to store, and the error.
    """
    match defn.data_type, raw:
        case "bool", bool():
            return ParsedValue("true" if raw else "false", None)
        case "bool", _:
            return ParsedValue(None, f"{defn.label}: must be true or false")
        case "json", list() if all(
            isinstance(part, int) and not isinstance(part, bool) for part in raw
        ):
            return ParsedValue(json.dumps(raw), None)
        case "int", int() if not isinstance(raw, bool):
            return ParsedValue(str(raw), None)
        case "str" | "int", str():
            return _parse_text(defn, raw.strip())
    return ParsedValue(None, f"{defn.label}: must be a {_JSON_TYPES[defn.data_type]}")


def _parse_text(defn: SettingDef, raw: str) -> ParsedValue:
    """Check one text, number or list value against its setting.

    Args:
        defn: The setting.
        raw: The sent value without its outer spaces.

    Returns:
        The value to store, and the error. An empty number or list stores the
        default.
    """
    if defn.data_type == "int":
        if not raw:
            return ParsedValue(defn.default, None)
        try:
            int(raw)
        except ValueError:
            return ParsedValue(None, f"{defn.label}: must be a number")
    if defn.data_type == "json":
        if not raw:
            return ParsedValue(defn.default, None)
        try:
            parts = [int(x.strip()) for x in raw.split(",") if x.strip()]
            return ParsedValue(json.dumps(parts), None)
        except ValueError, TypeError:
            return ParsedValue(None, f"{defn.label}: must be comma-separated numbers")
    if defn.choices and raw and raw not in defn.choices:
        return ParsedValue(
            None, f"{defn.label}: must be one of {', '.join(defn.choices)}"
        )
    return ParsedValue(raw, None)


async def assert_master_key_or_no_secrets(session: AsyncSession) -> None:
    """Fail fast at startup if encrypted data exists but no master key is set.

    With EMAIL_SOURCE_MASTER_KEY unset, get_fernet() mints an ephemeral key,
    so any previously-stored secret (email-source credentials, secret settings,
    saved statement passwords) becomes undecryptable after a restart and load_all_settings() silently
    blanks it. To avoid that data-loss-by-stealth, refuse to boot when such
    data exists. A fresh DB with no secrets boots fine (with a warning).

    Read-only: this only SELECTs, never writes.

    Args:
        session: The database session to read from.

    Raises:
        SystemExit: Encrypted data exists, no master key is set, and the
            ephemeral-key override is off.
    """
    if settings.email_source_master_key:
        return

    has_credentials = (
        await session.execute(
            select(EmailSource.id).where(EmailSource.credentials != "").limit(1)
        )
    ).first() is not None

    has_statement_password = (
        await session.execute(
            select(Account.id).where(Account.statement_password != "").limit(1)
        )
    ).first() is not None

    secret_keys = {key for key, defn in SETTINGS_REGISTRY.items() if defn.secret}

    has_secret_setting = False
    if secret_keys:
        has_secret_setting = (
            await session.execute(
                select(Setting.key)
                .where(Setting.key.in_(secret_keys))
                .where(Setting.value != "")
                .limit(1)
            )
        ).first() is not None

    if not (has_credentials or has_secret_setting or has_statement_password):
        logger.warning(
            "EMAIL_SOURCE_MASTER_KEY is not set. No encrypted data exists yet, "
            "so startup continues — but SET IT before storing any secrets or "
            "they will not survive a restart."
        )
        return

    message = (
        "EMAIL_SOURCE_MASTER_KEY is not set but encrypted data exists in the "
        "database (email-source credentials, secret settings or saved "
        "statement passwords). An "
        "ephemeral key would make that data permanently undecryptable. Set "
        "EMAIL_SOURCE_MASTER_KEY in the environment and restart."
    )
    if settings.allow_ephemeral_master_key:
        logger.warning(
            "%s ALLOW_EPHEMERAL_MASTER_KEY is set — continuing anyway; "
            "existing secrets will be unreadable.",
            message,
        )
        return
    raise SystemExit(message)


async def load_all_settings() -> dict[str, str]:
    """Read all rows from DB, merge with registry defaults, populate cache.

    Returns:
        All settings, with each secret decrypted. A secret that cannot be
        decrypted is empty.
    """
    async with async_session() as session:
        rows = (await session.execute(select(Setting))).scalars().all()

    db_values = {row.key: row.value for row in rows}

    # Decrypt secret fields
    secrets_to_decrypt = {key for key, defn in SETTINGS_REGISTRY.items() if defn.secret}
    for key in secrets_to_decrypt:
        if key in db_values and db_values[key]:
            try:
                db_values[key] = get_fernet().decrypt(db_values[key].encode()).decode()
            except Exception:
                logger.error(
                    "Failed to decrypt setting %s — is EMAIL_SOURCE_MASTER_KEY correct?",
                    key,
                )
                db_values[key] = ""

    merged: dict[str, str] = {}
    for key, defn in SETTINGS_REGISTRY.items():
        merged[key] = db_values.get(key, defn.default)
    for key, val in db_values.items():
        if key not in merged:
            merged[key] = val
    _cache.clear()
    _cache.update(merged)
    return dict(_cache)


async def save_settings(updates: dict[str, str]) -> set[str]:
    """Bulk upsert. Returns the set of keys whose values actually changed.

    Args:
        updates: The new value for each key. A secret is encrypted before it is stored.

    Returns:
        The keys whose value changed.
    """
    fernet = None
    changed: dict[str, str] = {}

    async with async_session() as session:
        for key, value in updates.items():
            old_value = _cache.get(key)
            if old_value == value:
                continue

            changed[key] = value

            store_value = value
            defn = SETTINGS_REGISTRY.get(key)
            if defn and defn.secret and value:
                if fernet is None:
                    fernet = get_fernet()
                store_value = fernet.encrypt(value.encode()).decode()

            existing = await session.get(Setting, key)
            if existing:
                existing.value = store_value
            else:
                session.add(Setting(key=key, value=store_value))

        if changed:
            await session.commit()
            _cache.update(changed)

    return set(changed)


async def apply_settings(updates: dict[str, str]) -> set[str]:
    """Save settings. A change to a Telegram setting restarts the services.

    Args:
        updates: The new value for each key.

    Returns:
        The keys whose value changed.
    """
    changed_keys = await save_settings(updates)
    if changed_keys & TELEGRAM_RESTART_KEYS:
        await restart_services()
    return changed_keys


async def start_services() -> None:
    """Start services based on current settings. Idempotent."""
    if is_telegram_configured():
        # function-local: breaks cycle with services.telegram (telegram imports settings at top)
        from financial_dashboard.services import telegram as telegram_service

        if telegram_service.tg_app is None:
            try:
                await telegram_service.init_telegram(
                    get_telegram_bot_token(), get_telegram_base_url()
                )
            except Exception as e:
                logger.warning("Telegram bot failed to start: %s", e)


async def stop_services() -> None:
    """Stop all managed services."""
    # function-local: breaks cycle with services.telegram
    from financial_dashboard.services import telegram as telegram_service

    await telegram_service.shutdown_telegram()


async def restart_services() -> None:
    """Stop then conditionally restart services based on current settings."""
    await stop_services()
    await start_services()
