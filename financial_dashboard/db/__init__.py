"""Database package with compatibility exports."""

from sqlalchemy import event
from sqlalchemy.engine.interfaces import DBAPIConnection
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import Session as _Session
from sqlalchemy.orm import UOWTransaction
from sqlalchemy.orm.attributes import set_committed_value
from sqlalchemy.pool import ConnectionPoolEntry

from financial_dashboard.config import settings
from financial_dashboard.db.enums import (
    DepositorySource,
    EmailKind,
    ManualCategory,
    ManualKind,
    PaymentStatus,
    SnapshotCategory,
    SnapshotKind,
    SnapshotSource,
)
from financial_dashboard.db.active_statement import set_active_statement
from financial_dashboard.db.init_db import init_db as _init_db
from financial_dashboard.db.models import (
    Account,
    ApiToken,
    AuditAction,
    AuditInteraction,
    BankStatementUpload,
    Base,
    BalanceSnapshot,
    Card,
    CasUpload,
    Email,
    EmailSource,
    EnrollmentCode,
    FetchRule,
    InvestmentLot,
    ManualItem,
    MerchantRule,
    CategoryReviewDecision,
    Passkey,
    PersonIdentifier,
    Receivable,
    ReceivableLink,
    ReceivableMatchPrompt,
    Setting,
    SmsMessage,
    SnapshotHolding,
    SpentChallenge,
    StatementUpload,
    TelegramConversation,
    TelegramMessageContext,
    TelegramOutboundDelivery,
    Transaction,
    TransactionTag,
    WebSession,
)

engine = create_async_engine(settings.db_url, echo=False)


@event.listens_for(engine.sync_engine, "connect")
def _set_sqlite_pragmas(
    dbapi_connection: DBAPIConnection, connection_record: ConnectionPoolEntry
) -> None:
    """Apply WAL journaling + a busy timeout on each raw SQLite connection.

    WAL lets readers and a writer proceed concurrently; busy_timeout makes a
    contended write wait (up to 5s) instead of failing immediately with
    'database is locked'. No-op on non-sqlite dialects. Foreign-key enforcement
    is intentionally NOT set here.
    """
    if engine.dialect.name != "sqlite":
        return
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA busy_timeout=5000")
    finally:
        cursor.close()


async_session = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


@event.listens_for(_Session, "after_flush")
def _refresh_active_statements(
    session: _Session, flush_context: UOWTransaction
) -> None:
    """Re-derive the active statement of every account whose statements changed.

    One hook covers every write path, so no caller can leave two active
    statements or a stale one. The flag is written with plain SQL, then
    copied onto loaded objects so they do not read a stale value.
    """
    changed = (*session.new, *session.dirty, *session.deleted)
    account_ids = {o.account_id for o in changed if isinstance(o, StatementUpload)}
    if not account_ids:
        return
    conn = session.connection()
    active_ids = {a: set_active_statement(conn, a) for a in account_ids}
    # New rows join the identity map only after this hook, so check both.
    for obj in (*session.identity_map.values(), *session.new):
        if isinstance(obj, StatementUpload) and obj.account_id in active_ids:
            set_committed_value(obj, "is_active", obj.id == active_ids[obj.account_id])


async def init_db() -> None:
    """Create and migrate the schema on the application engine, then load the cached
    settings and rules.
    """
    await _init_db(engine)


__all__ = [
    "Account",
    "ApiToken",
    "AuditAction",
    "AuditInteraction",
    "AsyncSession",
    "BankStatementUpload",
    "Base",
    "BalanceSnapshot",
    "Card",
    "CasUpload",
    "DepositorySource",
    "Email",
    "EmailKind",
    "EmailSource",
    "EnrollmentCode",
    "FetchRule",
    "InvestmentLot",
    "ManualCategory",
    "ManualItem",
    "ManualKind",
    "MerchantRule",
    "CategoryReviewDecision",
    "Passkey",
    "PaymentStatus",
    "PersonIdentifier",
    "Receivable",
    "ReceivableLink",
    "ReceivableMatchPrompt",
    "Setting",
    "SmsMessage",
    "SnapshotCategory",
    "SnapshotHolding",
    "SnapshotKind",
    "SnapshotSource",
    "SpentChallenge",
    "StatementUpload",
    "TelegramConversation",
    "TelegramMessageContext",
    "TelegramOutboundDelivery",
    "Transaction",
    "TransactionTag",
    "WebSession",
    "async_session",
    "engine",
    "init_db",
]
