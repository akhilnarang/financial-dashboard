"""Database initialization and inline migrations."""

import json

from sqlalchemy import Table, text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncSession

from financial_dashboard.db.active_statement import set_active_statement
from financial_dashboard.db.models import Base, InvestmentLot

_INVESTMENT_LOT_BACKFILL_MARKER = "migrations.investment_lots_backfill_v1"
_SUPERMONEY_RULE_MARKER = "migrations.retire_supermoney_cashback_rule"
_CARD_HOLDER_MARKER = "migrations.card_holder_backfill"
_ADDON_LABEL_MARKER = "migrations.card_holder_addon_labels"


#: Core tables whose changes dirty an extension's reconciled projection.
#: Every INSERT/UPDATE/DELETE on each bumps ``extension_sync_state.desired_revision``
#: so a coordinator can detect drift without re-deriving the projection.
_EXTENSION_SYNC_TRIGGER_TABLES = (
    "transactions",
    "accounts",
    "cards",
    "balance_snapshots",
    "investment_lots",
    "cas_uploads",
)


def _extension_sync_trigger_names() -> tuple[str, ...]:
    table_triggers = tuple(
        f"ext_sync_dirty_{table}_{verb}"
        for table in _EXTENSION_SYNC_TRIGGER_TABLES
        for verb in ("insert", "update", "delete")
    )
    settings_triggers = tuple(
        f"ext_sync_dirty_settings_{verb}" for verb in ("insert", "update", "delete")
    )
    return table_triggers + settings_triggers


def _extension_sync_bump_body(*, reset_backoff: bool) -> str:
    """SQL fragment that bumps desired_revision + manages dirty timestamps.

    ``reset_backoff`` additionally clears the retry fields so a Paisa config
    change is retried immediately rather than waiting out a stale backoff.
    """
    fragment = (
        "UPDATE extension_sync_state "
        "SET desired_revision = desired_revision + 1, "
        "first_dirty_at = COALESCE(first_dirty_at, CURRENT_TIMESTAMP), "
        "last_dirty_at = CURRENT_TIMESTAMP, "
        "updated_at = CURRENT_TIMESTAMP"
    )
    if reset_backoff:
        fragment += (
            ", failure_count = 0, next_attempt_at = NULL, last_remote_attempt_at = NULL"
        )
    return fragment


def _build_extension_sync_state_trigger_ddl() -> list[str]:
    """Return the CREATE TRIGGER statements that keep extension_sync_state dirty.

    Each statement is ``CREATE TRIGGER IF NOT EXISTS`` so re-running ``init_db``
    is safe (re-boot is the common path). Every trigger is an AFTER row trigger,
    so:

    * the bump runs inside the triggering statement's transaction and rolls
      back with it (and with any enclosing SAVEPOINT) — a rolled-back write
      leaves ``desired_revision`` untouched;
    * ``INSERT ... ON CONFLICT DO NOTHING`` / ``INSERT OR IGNORE`` that inserts
      no row does not fire the AFTER trigger, so a conflict-no-op never bumps;
    * the singleton row is updated in-place; if it is missing the UPDATE
      matches zero rows (no failure, no recursion).

    No trigger is installed on ``extension_sync_state`` or ``extension_runs``
    themselves, so a coordinator's direct writes to this row never recurse.
    The settings trigger additionally filters to ``paisa.%`` keys via a
    NEW/OLD reference, so non-Paisa settings writes never dirty the state —
    and a settings change also resets the retry backoff so a config fix is
    retried immediately. SQLite only: on other dialects the table still
    exists (built by ``create_all``) but no triggers are installed.
    """
    statements: list[str] = []
    bump = _extension_sync_bump_body(reset_backoff=False)
    for table in _EXTENSION_SYNC_TRIGGER_TABLES:
        for verb in ("INSERT", "UPDATE", "DELETE"):
            statements.append(
                f"CREATE TRIGGER IF NOT EXISTS ext_sync_dirty_{table}_{verb.lower()} "
                f"AFTER {verb} ON {table} BEGIN {bump} WHERE extension_id = 'paisa'; END"
            )
    bump_settings = _extension_sync_bump_body(reset_backoff=True)
    for verb, ref in (("INSERT", "NEW"), ("UPDATE", "NEW"), ("DELETE", "OLD")):
        statements.append(
            f"CREATE TRIGGER IF NOT EXISTS ext_sync_dirty_settings_{verb.lower()} "
            f"AFTER {verb} ON settings BEGIN {bump_settings} "
            f"WHERE extension_id = 'paisa' AND {ref}.key LIKE 'paisa.%'; END"
        )
    return statements


async def _ensure_investment_lot_occurrence(conn) -> None:
    """Upgrade the interim lot table to occurrence-preserving uniqueness.

    SQLite cannot drop the old table-level UNIQUE constraint, so an existing
    pre-occurrence table is rebuilt through SQLAlchemy's current table metadata.
    No table references ``investment_lots``; its CAS foreign key and rows are
    copied unchanged with occurrence zero.
    """
    try:
        await conn.execute(
            text("SELECT source_occurrence FROM investment_lots LIMIT 0")
        )
        return
    except Exception:
        pass

    if conn.dialect.name != "sqlite":
        await conn.execute(
            text(
                "ALTER TABLE investment_lots ADD COLUMN "
                "source_occurrence INTEGER NOT NULL DEFAULT 0"
            )
        )
        return

    await conn.execute(
        text("ALTER TABLE investment_lots RENAME TO investment_lots_legacy_occurrence")
    )
    await conn.execute(text("DROP INDEX IF EXISTS ix_investment_lots_upload"))
    await conn.execute(text("DROP INDEX IF EXISTS ix_investment_lots_instrument"))
    lot_table = InvestmentLot.__table__
    assert isinstance(lot_table, Table)
    await conn.run_sync(lambda sync_conn: lot_table.create(sync_conn, checkfirst=False))
    await conn.execute(
        text(
            "INSERT INTO investment_lots "
            "(id, cas_upload_id, instrument_id, instrument_name, quantity, "
            " unit_cost, cost_basis, currency, acquired_on, source_ref, "
            " transaction_type, reference, source_occurrence, created_at) "
            "SELECT id, cas_upload_id, instrument_id, instrument_name, quantity, "
            "       unit_cost, cost_basis, currency, acquired_on, source_ref, "
            "       transaction_type, reference, 0, created_at "
            "FROM investment_lots_legacy_occurrence"
        )
    )
    await conn.execute(text("DROP TABLE investment_lots_legacy_occurrence"))


async def _backfill_legacy_investment_lots(conn) -> None:
    """Run the one-time, idempotent CAS raw-payload lot backfill."""
    async with AsyncSession(
        bind=conn,
        expire_on_commit=False,
        join_transaction_mode="create_savepoint",
    ) as session:
        marker = (
            await session.execute(
                text("SELECT 1 FROM settings WHERE key = :key"),
                {"key": _INVESTMENT_LOT_BACKFILL_MARKER},
            )
        ).first()
        if marker is not None:
            return
        from financial_dashboard.services.investments import backfill_investment_lots

        await backfill_investment_lots(session)
        await session.execute(
            text("INSERT INTO settings (key, value) VALUES (:key, '1')"),
            {"key": _INVESTMENT_LOT_BACKFILL_MARKER},
        )
        await session.commit()


async def _retire_bare_supermoney_rule(conn: AsyncConnection) -> None:
    """Remove the old bare "supermoney" cashback default, once.

    It also matched person-to-person credits sent through the app. A user rule
    on that pattern with another category stays.
    """
    marker = (
        await conn.execute(
            text("SELECT 1 FROM settings WHERE key = :key"),
            {"key": _SUPERMONEY_RULE_MARKER},
        )
    ).first()
    if marker is not None:
        return
    await conn.execute(
        text(
            "DELETE FROM merchant_rules WHERE pattern = 'supermoney' "
            "AND category = 'cashback_rewards'"
        )
    )
    await conn.execute(
        text("INSERT INTO settings (key, value) VALUES (:key, '1')"),
        {"key": _SUPERMONEY_RULE_MARKER},
    )


async def _backfill_card_holders(conn: AsyncConnection) -> None:
    """Name the cardholder on each row that a card statement holds, once.

    The stored reconciliation of a statement names the person of each line.
    Thus the backfill needs no statement PDF.
    """
    from financial_dashboard.services.statements.cc import card_holder_name

    marker = (
        await conn.execute(
            text("SELECT 1 FROM settings WHERE key = :key"),
            {"key": _CARD_HOLDER_MARKER},
        )
    ).first()
    if marker is not None:
        return
    uploads = await conn.execute(
        text(
            "SELECT reconciliation_data FROM statement_uploads "
            "WHERE reconciliation_data IS NOT NULL"
        )
    )
    for (data,) in uploads.all():
        # A malformed reconciliation must not stop boot.
        try:
            recon = json.loads(data)
            holders = [
                (
                    entry.get("db_txn_id") or entry.get("imported_txn_id"),
                    card_holder_name(entry.get("person")),
                )
                for entry in (*recon.get("matched", []), *recon.get("missing", []))
            ]
        except ValueError, TypeError, AttributeError:
            continue
        for txn_id, holder in holders:
            if isinstance(txn_id, int) and holder:
                await conn.execute(
                    text(
                        "UPDATE transactions SET card_holder = :holder "
                        "WHERE id = :id AND card_holder IS NULL"
                    ),
                    {"holder": holder, "id": txn_id},
                )
    await conn.execute(
        text("INSERT INTO settings (key, value) VALUES (:key, '1')"),
        {"key": _CARD_HOLDER_MARKER},
    )


async def _label_addon_card_holders(conn: AsyncConnection) -> None:
    """Replace an add-on number holder with the label of its card, once.

    Some statements name an add-on holder only as ``ADDON`` and the card's
    last 4 digits. The account's card with those digits names the person.
    """
    from financial_dashboard.services.statements.cc import addon_card_label

    marker = (
        await conn.execute(
            text("SELECT 1 FROM settings WHERE key = :key"),
            {"key": _ADDON_LABEL_MARKER},
        )
    ).first()
    if marker is not None:
        return
    cards: dict[int, list[tuple[str, str | None]]] = {}
    for account_id, mask, label in await conn.execute(
        text("SELECT account_id, card_mask, label FROM cards ORDER BY id")
    ):
        cards.setdefault(account_id, []).append((mask, label))
    rows = await conn.execute(
        text(
            "SELECT id, account_id, card_holder FROM transactions "
            "WHERE card_holder LIKE 'addon%' AND account_id IS NOT NULL"
        )
    )
    for txn_id, account_id, holder in rows.all():
        # An odd card row must not stop boot.
        try:
            label = addon_card_label(holder, cards.get(account_id, []))
        except AttributeError, TypeError:
            continue
        if label:
            await conn.execute(
                text("UPDATE transactions SET card_holder = :label WHERE id = :id"),
                {"label": label, "id": txn_id},
            )
    await conn.execute(
        text("INSERT INTO settings (key, value) VALUES (:key, '1')"),
        {"key": _ADDON_LABEL_MARKER},
    )


async def init_db(engine, *, paisa_enabled: bool = True) -> None:
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with engine.begin() as conn:
        # Remove triggers from a prior enabled deployment before migrations or
        # normal writes run. Enabled deployments reinstall them after all
        # backfills; disabled deployments leave them absent.
        if conn.dialect.name == "sqlite":
            for trigger_name in _extension_sync_trigger_names():
                await conn.execute(text(f"DROP TRIGGER IF EXISTS {trigger_name}"))

        # ``settings`` predates its ORM bookkeeping column on deployed
        # databases.  Upgrade it before any migration marker is read/written:
        # the CAS-lot backfill below uses a marker in this table, and startup's
        # later ``load_all_settings()`` selects the complete Setting model.
        # Keeping this inline/column-probe style matches the rest of this file
        # and makes repeated boots idempotent.
        try:
            await conn.execute(text("SELECT updated_at FROM settings LIMIT 0"))
        except Exception:
            await conn.execute(
                text("ALTER TABLE settings ADD COLUMN updated_at DATETIME")
            )
        try:
            await conn.execute(text("SELECT kind FROM receivables LIMIT 0"))
        except Exception:
            await conn.execute(
                text(
                    "ALTER TABLE receivables ADD COLUMN kind VARCHAR NOT NULL "
                    "DEFAULT 'receivable' "
                    "CHECK (kind IN ('receivable', 'payable'))"
                )
            )
        try:
            await conn.execute(text("SELECT amount_source FROM transactions LIMIT 0"))
        except Exception:
            await conn.execute(
                text(
                    "ALTER TABLE transactions ADD COLUMN amount_source VARCHAR "
                    "NOT NULL DEFAULT 'bank'"
                )
            )
        try:
            await conn.execute(text("SELECT bucket FROM categories LIMIT 0"))
        except Exception:
            await conn.execute(text("ALTER TABLE categories ADD COLUMN bucket VARCHAR"))
        try:
            await conn.execute(text("SELECT note FROM transactions LIMIT 0"))
        except Exception:
            await conn.execute(text("ALTER TABLE transactions ADD COLUMN note TEXT"))
        try:
            await conn.execute(text("SELECT attachment_path FROM transactions LIMIT 0"))
        except Exception:
            # A transaction has at most one operator-supplied receipt.  The
            # path is relative to the configured attachment root and is kept
            # separate from the source statement upload path.
            await conn.execute(
                text("ALTER TABLE transactions ADD COLUMN attachment_path TEXT")
            )
        try:
            await conn.execute(
                text("SELECT output_mode FROM audit_interactions LIMIT 0")
            )
        except Exception:
            await conn.execute(
                text("ALTER TABLE audit_interactions ADD COLUMN output_mode TEXT")
            )
        try:
            await conn.execute(text("SELECT attempts FROM audit_interactions LIMIT 0"))
        except Exception:
            await conn.execute(
                text(
                    "ALTER TABLE audit_interactions "
                    "ADD COLUMN attempts INTEGER NOT NULL DEFAULT 0"
                )
            )
        try:
            await conn.execute(
                text("SELECT exclude_from_cashflow FROM transactions LIMIT 0")
            )
        except Exception:
            # Existing rows get 0. A row that predates the column stays in the
            # cashflow, as it was before the flag.
            await conn.execute(
                text(
                    "ALTER TABLE transactions ADD COLUMN "
                    "exclude_from_cashflow BOOLEAN NOT NULL DEFAULT 0"
                )
            )
        try:
            await conn.execute(text("SELECT voided FROM transactions LIMIT 0"))
        except Exception:
            await conn.execute(
                text(
                    "ALTER TABLE transactions ADD COLUMN "
                    "voided BOOLEAN NOT NULL DEFAULT 0"
                )
            )
        try:
            await conn.execute(text("SELECT identifies_by FROM transactions LIMIT 0"))
        except Exception:
            # Existing rows get "counterparty". A row of a shape that the bank
            # sends with no merchant thus claims that its counterparty shows
            # the event. The matcher then needs the counterparty to agree, and
            # it can make a duplicate row. It cannot merge two payments.
            await conn.execute(
                text(
                    "ALTER TABLE transactions ADD COLUMN "
                    "identifies_by VARCHAR NOT NULL DEFAULT 'counterparty'"
                )
            )
        try:
            await conn.execute(text("SELECT card_holder FROM transactions LIMIT 0"))
        except Exception:
            await conn.execute(
                text("ALTER TABLE transactions ADD COLUMN card_holder VARCHAR")
            )
        try:
            await conn.execute(
                text("SELECT counterparty_source FROM transactions LIMIT 0")
            )
        except Exception:
            # Existing rows claim "bank", which is wrong for a row whose name
            # came from a label. Nothing re-tags them. Correct such a row by
            # hand if its name matters.
            await conn.execute(
                text(
                    "ALTER TABLE transactions ADD COLUMN "
                    "counterparty_source VARCHAR NOT NULL DEFAULT 'bank'"
                )
            )
        try:
            await conn.execute(
                text(
                    "SELECT transaction_time_is_received_time FROM transactions LIMIT 0"
                )
            )
        except Exception:
            # Existing rows get 0, so a row that took the fallback before this
            # column existed looks like a stated time. Such a row gets the
            # wide window, and the matcher can then merge a different payment
            # into it. No row in production has this shape: only the two HDFC
            # NEFT parsers declare message_arrival, and no row of those types
            # exists. Backfill the column if you deploy this to a database
            # that already holds such rows.
            await conn.execute(
                text(
                    "ALTER TABLE transactions ADD COLUMN "
                    "transaction_time_is_received_time BOOLEAN NOT NULL DEFAULT 0"
                )
            )
        try:
            await conn.execute(
                text("SELECT statement_upload_id FROM transactions LIMIT 0")
            )
        except Exception:
            await conn.execute(
                text(
                    "ALTER TABLE transactions ADD COLUMN statement_upload_id INTEGER REFERENCES statement_uploads(id)"
                )
            )
        try:
            await conn.execute(text("SELECT statement_password FROM accounts LIMIT 0"))
        except Exception:
            await conn.execute(
                text("ALTER TABLE accounts ADD COLUMN statement_password VARCHAR")
            )
        try:
            await conn.execute(
                text("SELECT initial_backfill_done_at FROM fetch_rules LIMIT 0")
            )
        except Exception:
            await conn.execute(
                text(
                    "ALTER TABLE fetch_rules ADD COLUMN initial_backfill_done_at DATETIME"
                )
            )
            await conn.execute(
                text(
                    "UPDATE fetch_rules SET initial_backfill_done_at = CURRENT_TIMESTAMP "
                    "WHERE id IN (SELECT DISTINCT rule_id FROM emails WHERE rule_id IS NOT NULL)"
                )
            )
        try:
            await conn.execute(text("SELECT email_id FROM statement_uploads LIMIT 0"))
        except Exception:
            await conn.execute(
                text(
                    "ALTER TABLE statement_uploads ADD COLUMN email_id INTEGER REFERENCES emails(id)"
                )
            )
        try:
            await conn.execute(text("SELECT is_active FROM statement_uploads LIMIT 0"))
        except Exception:
            await conn.execute(
                text(
                    "ALTER TABLE statement_uploads "
                    "ADD COLUMN is_active BOOLEAN NOT NULL DEFAULT 0"
                )
            )
            account_ids = (
                await conn.execute(
                    text("SELECT DISTINCT account_id FROM statement_uploads")
                )
            ).scalars()
            for account_id in list(account_ids):
                await conn.run_sync(set_active_statement, account_id)
        await conn.execute(
            text(
                "CREATE UNIQUE INDEX IF NOT EXISTS uq_statement_uploads_one_active "
                "ON statement_uploads (account_id) WHERE is_active = 1"
            )
        )
        for col in (
            "payment_status",
            "payment_sent_offsets",
            "payment_last_reminded_at",
            "payment_paid_at",
        ):
            try:
                await conn.execute(text(f"SELECT {col} FROM statement_uploads LIMIT 0"))
            except Exception:
                default = " DEFAULT '[]'" if col == "payment_sent_offsets" else ""
                await conn.execute(
                    text(
                        f"ALTER TABLE statement_uploads ADD COLUMN {col} {'TEXT' if 'offsets' in col else 'VARCHAR' if col == 'payment_status' else 'DATETIME'}{default}"
                    )
                )
        try:
            await conn.execute(
                text("SELECT payment_paid_amount FROM statement_uploads LIMIT 0")
            )
        except Exception:
            await conn.execute(
                text(
                    "ALTER TABLE statement_uploads ADD COLUMN payment_paid_amount NUMERIC(12,2) DEFAULT 0"
                )
            )
        try:
            await conn.execute(
                text("SELECT bank_statement_upload_id FROM transactions LIMIT 0")
            )
        except Exception:
            await conn.execute(
                text(
                    "ALTER TABLE transactions ADD COLUMN bank_statement_upload_id INTEGER REFERENCES bank_statement_uploads(id)"
                )
            )
        try:
            await conn.execute(text("SELECT email_kind FROM fetch_rules LIMIT 0"))
        except Exception:
            await conn.execute(
                text("ALTER TABLE fetch_rules ADD COLUMN email_kind VARCHAR")
            )
        try:
            await conn.execute(
                text("SELECT statement_password_hint FROM accounts LIMIT 0")
            )
        except Exception:
            await conn.execute(
                text("ALTER TABLE accounts ADD COLUMN statement_password_hint VARCHAR")
            )
        try:
            await conn.execute(text("SELECT category FROM transactions LIMIT 0"))
        except Exception:
            await conn.execute(
                text("ALTER TABLE transactions ADD COLUMN category VARCHAR")
            )
        for _col, _type in (
            ("category_method", "VARCHAR"),
            ("category_confidence", "REAL"),
            ("category_model", "VARCHAR"),
            ("category_input_hash", "VARCHAR"),
            ("category_vocab_version", "INTEGER"),
            ("categorized_at", "DATETIME"),
            ("review_status", "VARCHAR"),
            ("review_reason", "TEXT"),
            ("last_notified_at", "DATETIME"),
            ("notify_attempts", "INTEGER"),
        ):
            try:
                await conn.execute(text(f"SELECT {_col} FROM transactions LIMIT 0"))
            except Exception:
                await conn.execute(
                    text(f"ALTER TABLE transactions ADD COLUMN {_col} {_type}")
                )
        # One-time backfill: rows that already had a hand-entered category before
        # this feature must be treated as user-set (manual), or the rule/LLM
        # sweeps would see category_method IS NULL and OVERWRITE them on first run.
        _method_marker = (
            await conn.execute(
                text(
                    "SELECT 1 FROM settings WHERE key = "
                    "'migrations.category_method_backfill'"
                )
            )
        ).first()
        if not _method_marker:
            await conn.execute(
                text(
                    "UPDATE transactions SET category_method = 'manual' "
                    "WHERE category IS NOT NULL AND category != '' "
                    "AND category_method IS NULL"
                )
            )
            await conn.execute(
                text(
                    "INSERT INTO settings (key, value) VALUES "
                    "('migrations.category_method_backfill', '1')"
                )
            )
        from financial_dashboard.services.categorization.vocabulary import (
            SEED_CATEGORIES,
        )

        _cat_before = (
            await conn.execute(text("SELECT COUNT(*) FROM categories"))
        ).scalar() or 0
        for _slug in SEED_CATEGORIES:
            await conn.execute(
                text(
                    "INSERT OR IGNORE INTO categories (slug, active) VALUES (:slug, 1)"
                ),
                {"slug": _slug},
            )
        _cat_after = (
            await conn.execute(text("SELECT COUNT(*) FROM categories"))
        ).scalar() or 0
        if _cat_after > _cat_before:
            # New seed slugs landed → bump the vocab version so non-manual rows
            # get reconsidered against the expanded vocabulary.
            await conn.execute(
                text(
                    "INSERT INTO settings (key, value) VALUES "
                    "('category_vocab_version', '2') "
                    "ON CONFLICT(key) DO UPDATE SET "
                    "value = CAST(CAST(value AS INTEGER) + 1 AS TEXT)"
                )
            )

        # One-time migration: the categorization name settings were renamed
        # (self_names → self_identifiers, redact_names → hidden_identifiers).
        # Without this, a DB that persisted the old keys would silently stop
        # redacting/self-detecting those names — leaking them to the LLM.
        _rename_marker = (
            await conn.execute(
                text(
                    "SELECT 1 FROM settings WHERE key = "
                    "'migrations.categorization_identifier_rename'"
                )
            )
        ).first()
        if not _rename_marker:
            for _old, _new in (
                ("categorization.self_names", "categorization.self_identifiers"),
                ("categorization.redact_names", "categorization.hidden_identifiers"),
            ):
                _old_val = (
                    await conn.execute(
                        text("SELECT value FROM settings WHERE key = :k"), {"k": _old}
                    )
                ).scalar()
                if not _old_val:
                    continue
                _new_val = (
                    await conn.execute(
                        text("SELECT value FROM settings WHERE key = :k"), {"k": _new}
                    )
                ).scalar()
                if not _new_val:  # only fill if the new key is missing/blank
                    await conn.execute(
                        text(
                            "INSERT INTO settings (key, value) VALUES (:k, :v) "
                            "ON CONFLICT(key) DO UPDATE SET value = :v"
                        ),
                        {"k": _new, "v": _old_val},
                    )
            await conn.execute(
                text(
                    "INSERT INTO settings (key, value) VALUES "
                    "('migrations.categorization_identifier_rename', '1')"
                )
            )
        try:
            await conn.execute(
                text("SELECT source_kind FROM statement_uploads LIMIT 0")
            )
        except Exception:
            await conn.execute(
                text(
                    "ALTER TABLE statement_uploads ADD COLUMN source_kind TEXT NOT NULL DEFAULT 'pdf'"
                )
            )
        try:
            await conn.execute(
                text("SELECT minimum_amount_due FROM statement_uploads LIMIT 0")
            )
        except Exception:
            await conn.execute(
                text("ALTER TABLE statement_uploads ADD COLUMN minimum_amount_due TEXT")
            )
        ref_index_marker = (
            await conn.execute(
                text(
                    "SELECT 1 FROM settings WHERE key = 'migrations.uq_ref_includes_direction'"
                )
            )
        ).first()
        if not ref_index_marker:
            await conn.execute(text("DROP INDEX IF EXISTS uq_transactions_ref"))
            await conn.execute(
                text(
                    "CREATE UNIQUE INDEX uq_transactions_ref "
                    "ON transactions (bank, reference_number, direction) "
                    "WHERE reference_number IS NOT NULL"
                )
            )
            await conn.execute(
                text(
                    "INSERT INTO settings (key, value) VALUES "
                    "('migrations.uq_ref_includes_direction', '1')"
                )
            )
        await conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_transactions_reference_number "
                "ON transactions (reference_number) "
                "WHERE reference_number IS NOT NULL"
            )
        )

        # An existing database does not get the index from the model's table_args
        # — create_all only builds indexes for tables it creates — so it is added
        # here. Category-first so a filter with no date bounds can seek instead of
        # scanning the table; transaction_date second so a dated category filter
        # uses both terms of one index. The marker keeps the ANALYZE off every
        # subsequent boot; the index itself is created idempotently regardless, so
        # a database that somehow lost it still gets it back.
        category_index_marker = (
            await conn.execute(
                text(
                    "SELECT 1 FROM settings WHERE key = 'migrations.ix_transactions_category_date'"
                )
            )
        ).first()
        await conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_transactions_category_date "
                "ON transactions (category, transaction_date)"
            )
        )
        if not category_index_marker:
            # Without fresh stats the planner keeps its old shape for the queries
            # this index exists for.
            await conn.execute(text("ANALYZE transactions"))
            await conn.execute(
                text(
                    "INSERT INTO settings (key, value) VALUES "
                    "('migrations.ix_transactions_category_date', '1')"
                )
            )

        nach_marker = (
            await conn.execute(
                text(
                    "SELECT 1 FROM settings WHERE key = 'migrations.nach_ref_nullified'"
                )
            )
        ).first()
        if not nach_marker:
            await conn.execute(
                text(
                    "UPDATE transactions SET reference_number = NULL "
                    "WHERE reference_number IS NOT NULL "
                    "AND (channel = 'nach' OR email_type LIKE '%nach%')"
                )
            )
            await conn.execute(
                text(
                    "INSERT INTO settings (key, value) VALUES "
                    "('migrations.nach_ref_nullified', '1')"
                )
            )

        # --- SMS pipeline columns ---
        try:
            await conn.execute(text("SELECT sms_message_id FROM transactions LIMIT 0"))
        except Exception:
            await conn.execute(
                text(
                    "ALTER TABLE transactions ADD COLUMN sms_message_id INTEGER "
                    "REFERENCES sms_messages(id)"
                )
            )
        try:
            await conn.execute(text("SELECT source FROM transactions LIMIT 0"))
        except Exception:
            await conn.execute(text("ALTER TABLE transactions ADD COLUMN source TEXT"))
            # Backfill: every existing transaction was created by the email
            # path (the only path before this spec). Runs only on the same
            # code path that adds the column, so the UPDATE fires once.
            await conn.execute(
                text("UPDATE transactions SET source = 'email' WHERE source IS NULL")
            )
        try:
            await conn.execute(
                text("SELECT notified_channel FROM transactions LIMIT 0")
            )
        except Exception:
            await conn.execute(
                text("ALTER TABLE transactions ADD COLUMN notified_channel TEXT")
            )
            await conn.execute(
                text(
                    "UPDATE transactions SET notified_channel = 'email' "
                    "WHERE notified_channel IS NULL"
                )
            )
        try:
            await conn.execute(text("SELECT enriched_at FROM transactions LIMIT 0"))
        except Exception:
            await conn.execute(
                text("ALTER TABLE transactions ADD COLUMN enriched_at DATETIME")
            )
        try:
            await conn.execute(
                text("SELECT screenshot_flagged_at FROM transactions LIMIT 0")
            )
        except Exception:
            await conn.execute(
                text(
                    "ALTER TABLE transactions ADD COLUMN screenshot_flagged_at DATETIME"
                )
            )
        try:
            await conn.execute(text("SELECT status FROM sms_messages LIMIT 0"))
        except Exception:
            await conn.execute(
                text(
                    "ALTER TABLE sms_messages ADD COLUMN status TEXT NOT NULL "
                    "DEFAULT 'pending'"
                )
            )
        try:
            await conn.execute(text("SELECT transaction_id FROM sms_messages LIMIT 0"))
        except Exception:
            await conn.execute(
                text(
                    "ALTER TABLE sms_messages ADD COLUMN transaction_id INTEGER "
                    "REFERENCES transactions(id)"
                )
            )
        try:
            await conn.execute(text("SELECT parse_error FROM sms_messages LIMIT 0"))
        except Exception:
            await conn.execute(
                text("ALTER TABLE sms_messages ADD COLUMN parse_error TEXT")
            )
        try:
            await conn.execute(text("SELECT parsed_at FROM sms_messages LIMIT 0"))
        except Exception:
            await conn.execute(
                text("ALTER TABLE sms_messages ADD COLUMN parsed_at DATETIME")
            )
        try:
            await conn.execute(
                text("SELECT cas_last_polled_at FROM email_sources LIMIT 0")
            )
        except Exception:
            await conn.execute(
                text("ALTER TABLE email_sources ADD COLUMN cas_last_polled_at DATETIME")
            )
        try:
            await conn.execute(text("SELECT auto_managed FROM fetch_rules LIMIT 0"))
        except Exception:
            await conn.execute(
                text(
                    "ALTER TABLE fetch_rules ADD COLUMN auto_managed BOOLEAN "
                    "NOT NULL DEFAULT 0"
                )
            )
        for table in ("statement_uploads", "bank_statement_uploads"):
            try:
                await conn.execute(text(f"SELECT ignored_rows FROM {table} LIMIT 0"))
            except Exception:
                await conn.execute(
                    text(f"ALTER TABLE {table} ADD COLUMN ignored_rows TEXT")
                )
        try:
            await conn.execute(text("SELECT is_family FROM cards LIMIT 0"))
        except Exception:
            await conn.execute(
                text(
                    "ALTER TABLE cards ADD COLUMN is_family BOOLEAN NOT NULL DEFAULT 0"
                )
            )
        await conn.execute(
            text(
                "CREATE UNIQUE INDEX IF NOT EXISTS uq_fetch_rule_auto_managed "
                "ON fetch_rules (source_id, sender) WHERE auto_managed = 1"
            )
        )

        # Read APIs resolve source and statement provenance through these
        # foreign keys for pages of at most 100 rows. Existing databases do not receive model
        # indexes from create_all(), so create the same indexes idempotently.
        for index_name, table_name, column_name in (
            ("ix_transactions_email_id", "transactions", "email_id"),
            ("ix_transactions_sms_message_id", "transactions", "sms_message_id"),
            ("ix_statement_uploads_email_id", "statement_uploads", "email_id"),
            (
                "ix_bank_statement_uploads_email_id",
                "bank_statement_uploads",
                "email_id",
            ),
            ("ix_sms_messages_transaction_id", "sms_messages", "transaction_id"),
            ("ix_cas_uploads_email_id", "cas_uploads", "email_id"),
            ("ix_statement_uploads_account_id", "statement_uploads", "account_id"),
            (
                "ix_bank_statement_uploads_account_id",
                "bank_statement_uploads",
                "account_id",
            ),
            (
                "ix_transactions_statement_upload_id",
                "transactions",
                "statement_upload_id",
            ),
            (
                "ix_transactions_bank_statement_upload_id",
                "transactions",
                "bank_statement_upload_id",
            ),
        ):
            await conn.execute(
                text(
                    f"CREATE INDEX IF NOT EXISTS {index_name} "
                    f"ON {table_name} ({column_name})"
                )
            )

        # --- Investment-grade holding detail (Phase 4) ---
        # SnapshotHolding gains optional instrument-level columns a CAS payload
        # can state for a priced instrument. They stay NULL on the existing
        # per-asset-class aggregated rows; the columns are added so a future
        # instrument-level holding can record them. The new investment_lots
        # table is created by ``create_all`` (it only creates missing tables),
        # then upgraded/backfilled below before dirty triggers are installed.
        # A prior boot may already have installed the lot triggers, so remove
        # those three inside this same migration transaction. They are recreated
        # LAST below; the upgrade's own row copies/inserts therefore do not look
        # like user data changes, while rollback restores the prior trigger set.
        if conn.dialect.name == "sqlite":
            for _verb in ("insert", "update", "delete"):
                await conn.execute(
                    text(
                        f"DROP TRIGGER IF EXISTS ext_sync_dirty_investment_lots_{_verb}"
                    )
                )
        await _ensure_investment_lot_occurrence(conn)
        for _col, _type in (
            ("instrument_id", "VARCHAR"),
            ("quantity", "NUMERIC(20,6)"),
            ("unit_price", "NUMERIC(20,6)"),
            ("currency", "VARCHAR(3)"),
            ("cost_basis", "NUMERIC(18,4)"),
            ("acquired_on", "DATE"),
        ):
            try:
                await conn.execute(
                    text(f"SELECT {_col} FROM snapshot_holdings LIMIT 0")
                )
            except Exception:
                await conn.execute(
                    text(f"ALTER TABLE snapshot_holdings ADD COLUMN {_col} {_type}")
                )

        # Existing installations already preserve source-complete CAS payloads
        # but predate normalized lots. Parse each once through the exact normal
        # no-fabrication service. The service skips existing fact/occurrence rows
        # and isolates malformed uploads; the marker makes later boots O(1).
        await _backfill_legacy_investment_lots(conn)

        if paisa_enabled:
            # The optional projection uses a keyed token rather than exposing a
            # portfolio PAN in generated journals. Seed it only for deployments
            # that opted into Paisa; preserve an existing value when later off.
            from financial_dashboard.services.paisa.portfolio_identity import (
                PORTFOLIO_TOKEN_SECRET_KEY,
                new_portfolio_token_secret,
            )

            await conn.execute(
                text(
                    "INSERT INTO settings (key, value, updated_at) "
                    "VALUES (:key, :value, CURRENT_TIMESTAMP) "
                    "ON CONFLICT(key) DO NOTHING"
                ),
                {
                    "key": PORTFOLIO_TOKEN_SECRET_KEY,
                    "value": new_portfolio_token_secret(),
                },
            )

            # Seed the singleton dirty so the first enabled coordinator performs
            # one complete reconciliation. Existing coordinator state wins.
            await conn.execute(
                text(
                    "INSERT INTO extension_sync_state "
                    "(extension_id, desired_revision, applied_revision, "
                    " first_dirty_at, last_dirty_at, force_reload, failure_count, "
                    " created_at, updated_at) "
                    "VALUES ('paisa', 1, 0, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP, "
                    "        1, 0, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP) "
                    "ON CONFLICT(extension_id) DO NOTHING"
                )
            )

            # Install dirty tracking only after all migrations/backfills.
            if conn.dialect.name == "sqlite":
                for _ddl in _build_extension_sync_state_trigger_ddl():
                    await conn.execute(text(_ddl))
        else:
            # Switching the deployment flag off removes live bookkeeping while
            # preserving settings and audit history for a future re-enable.
            await conn.execute(
                text("DELETE FROM extension_sync_state WHERE extension_id = 'paisa'")
            )

    async with engine.begin() as conn:
        # Seed the generic built-in merchant rules (INSERT OR IGNORE, idempotent).
        # Personal/local overrides are loaded separately via the CLI from the
        # untracked merchant_seed_data.py — the runtime never depends on that.
        from financial_dashboard.services.categorization.merchant_defaults import (
            DEFAULT_MERCHANT_RULES,
        )

        await _retire_bare_supermoney_rule(conn)
        await _backfill_card_holders(conn)
        await _label_addon_card_holders(conn)

        for _category, _patterns in DEFAULT_MERCHANT_RULES.items():
            for _pattern in _patterns:
                await conn.execute(
                    text(
                        "INSERT OR IGNORE INTO merchant_rules "
                        "(pattern, category, active, priority, created_at) "
                        "VALUES (:pattern, :category, 1, 100, CURRENT_TIMESTAMP)"
                    ),
                    {"pattern": _pattern, "category": _category},
                )

    # function-local: breaks cycle with services.settings (settings imports db at top)
    from financial_dashboard.services.settings import load_all_settings

    await load_all_settings()

    # function-local: breaks cycle with categorization (merchant_rules imports db at top)
    from financial_dashboard.services.categorization.merchant_rules import (
        load_merchant_rules,
    )

    await load_merchant_rules()

    # function-local: breaks cycle with categorization (vocabulary imports db at top)
    from financial_dashboard.services.categorization.vocabulary import (
        load_user_buckets,
    )

    async with AsyncSession(engine) as session:
        await load_user_buckets(session)
