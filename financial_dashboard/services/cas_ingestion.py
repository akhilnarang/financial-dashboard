"""CAS import service."""

import json
import re
from collections import defaultdict
from datetime import date
from decimal import Decimal
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession


from financial_dashboard.db.enums import SnapshotCategory, SnapshotKind, SnapshotSource
from financial_dashboard.db.models import (
    BalanceSnapshot,
    CasUpload,
    InvestmentLot,
    SnapshotHolding,
)


_PAN_PATTERN = re.compile(r"[A-Z]{5}[0-9]{4}[A-Z]")


class CasIngestError(ValueError):
    pass


def _decimal(value: str | float | Decimal) -> Decimal:
    return Decimal(str(value))


async def ingest_cas_payload(
    session: AsyncSession, payload: dict, *, force_replace: bool = False
) -> CasUpload:
    """Store one parsed CAS statement as an upload with its snapshots.

    One upload exists per portfolio and statement date. A new ingest replaces
    the earlier uploads of the same portfolio and date.

    Args:
        session: The database session. The caller commits.
        payload: The parsed CAS statement as a JSON-style dict.
        force_replace: True to let a CDSL statement replace an NSDL statement
            of the same date. An NSDL statement includes the CDSL holdings, so
            the default refuses this.

    Returns:
        The new upload row.

    Raises:
        CasIngestError: The payload has no grand total or no valid period end,
            the replacement is refused, or the payload has no full PAN.
    """
    meta = payload.get("meta") or {}
    summary = payload.get("summary") or {}
    recon = payload.get("reconciliation") or {}

    if summary.get("grand_total") is None:
        raise CasIngestError("CAS has no portfolio grand_total; refusing to import.")
    if not meta.get("statement_period_end"):
        raise CasIngestError("CAS has no statement period end; refusing to import.")

    try:
        statement_date = date.fromisoformat(meta["statement_period_end"])
    except ValueError as exc:
        raise CasIngestError(
            "CAS statement period end is not an ISO date; refusing to import."
        ) from exc

    grand_total = _decimal(summary["grand_total"])
    # Each CAS belongs to one PAN. Without a PAN, net worth cannot tell the
    # statement apart from the other portfolios and can count it two times.
    portfolio_key = str(meta.get("pan") or "").strip().upper()
    if not _PAN_PATTERN.fullmatch(portfolio_key):
        raise CasIngestError(
            "CAS shows no full PAN; refusing to import. "
            "Upload the encrypted PDF with the PAN as the password."
        )
    incoming_source = str(meta.get("source") or "unknown").lower()

    prior_uploads = (
        (
            await session.execute(
                select(CasUpload).where(
                    CasUpload.portfolio_key == portfolio_key,
                    CasUpload.statement_date == statement_date,
                )
            )
        )
        .scalars()
        .all()
    )
    # NSDL embeds CDSL — refuse to silently overwrite an NSDL upload with a CDSL one.
    if not force_replace:
        for prior in prior_uploads:
            if prior.depository_source == "nsdl" and incoming_source == "cdsl":
                raise CasIngestError(
                    f"An NSDL CAS already exists for this PAN on "
                    f"{statement_date.isoformat()}. NSDL embeds CDSL, so the "
                    f"incoming CDSL statement would lose data. Re-upload with "
                    f"the override option if you really want to replace it."
                )
    for upload in prior_uploads:
        snapshot_ids = (
            (
                await session.execute(
                    select(BalanceSnapshot.id).where(
                        BalanceSnapshot.cas_upload_id == upload.id
                    )
                )
            )
            .scalars()
            .all()
        )
        if snapshot_ids:
            await session.execute(
                delete(SnapshotHolding).where(
                    SnapshotHolding.snapshot_id.in_(snapshot_ids)
                )
            )
        await session.execute(
            delete(BalanceSnapshot).where(BalanceSnapshot.cas_upload_id == upload.id)
        )
        await session.execute(
            delete(InvestmentLot).where(InvestmentLot.cas_upload_id == upload.id)
        )
        await session.execute(delete(CasUpload).where(CasUpload.id == upload.id))

    upload = CasUpload(
        portfolio_key=portfolio_key,
        depository_source=str(meta.get("source") or "unknown").lower(),
        investor_name=meta.get("investor_name"),
        statement_date=statement_date,
        grand_total=grand_total,
        portfolio_ok=bool(recon.get("portfolio_ok", True)),
        portfolio_delta=(
            _decimal(recon["portfolio_delta"])
            if recon.get("portfolio_delta") is not None
            else None
        ),
        raw_holdings_json=json.dumps(payload, default=str),
    )
    session.add(upload)
    await session.flush()

    snapshot = BalanceSnapshot(
        cas_upload_id=upload.id,
        portfolio_key=portfolio_key,
        kind=SnapshotKind.asset.value,
        category=SnapshotCategory.investment.value,
        as_of_date=statement_date,
        value=grand_total,
        source=SnapshotSource.cas.value,
    )
    session.add(snapshot)
    await session.flush()

    by_class: dict[str, Decimal] = defaultdict(lambda: Decimal("0.00"))
    for account in payload.get("accounts") or []:
        for holding in account.get("holdings") or []:
            if holding.get("value") is not None:
                by_class[str(holding.get("asset_class") or "other")] += _decimal(
                    holding["value"]
                )
    for folio in payload.get("folios") or []:
        if folio.get("total_value") is not None:
            by_class["mutual_fund"] += _decimal(folio["total_value"])

    classified = sum(by_class.values(), Decimal("0.00"))
    remainder = grand_total - classified
    if remainder > Decimal("0.00"):
        by_class["other"] += remainder

    for asset_class, value in by_class.items():
        session.add(
            SnapshotHolding(
                snapshot_id=snapshot.id,
                asset_class=asset_class,
                label=asset_class.replace("_", " ").title(),
                value=value,
            )
        )
    await session.flush()

    # Normalize complete capital-gains lots from the CAS transactions. Only an
    # explicit acquisition fact (MF purchase with units+nav+amount+date+isin)
    # becomes a lot; value-only holdings and demat movements are excluded by
    # the service and reported as diagnostics, never fabricated here. The prior
    # upload's lots were deleted above, so this is idempotent on re-ingest.
    from financial_dashboard.services.investments import create_investment_lots

    await create_investment_lots(session, cas_upload_id=upload.id, payload=payload)
    return upload


async def ingest_cas_pdf(
    session: AsyncSession,
    pdf_path: str | Path,
    password: str | None = None,
    *,
    force_replace: bool = False,
) -> CasUpload:
    """Parse a CAS PDF and store it.

    Args:
        session: The database session. The caller commits.
        pdf_path: The path of the PDF file.
        password: The PDF password, or None for an open file. When the
            statement shows no full PAN, the password of an encrypted PDF
            gives the PAN.
        force_replace: True to let a CDSL statement replace an NSDL statement
            of the same date.

    Returns:
        The new upload row.

    Raises:
        CasIngestError: The statement has no PAN, or the import is refused.
    """
    from financial_dashboard.integrations.parsers import (
        cas_pdf_is_encrypted,
        parse_cas_pdf,
    )

    password = (password or "").strip() or None
    parsed = parse_cas_pdf(Path(pdf_path), password=password)
    payload = parsed.model_dump(mode="json")
    meta = payload.get("meta") or {}
    payload["meta"] = meta
    pan = str(meta.get("pan") or "").strip().upper()
    if not _PAN_PATTERN.fullmatch(pan):
        # Some statements print the PAN masked. The password of an encrypted
        # CAS is the PAN, and the parse proves that the password is correct.
        candidate = (password or "").upper()
        proven = _PAN_PATTERN.fullmatch(candidate) and cas_pdf_is_encrypted(
            Path(pdf_path)
        )
        pan = candidate if proven else None
    meta["pan"] = pan
    return await ingest_cas_payload(session, payload, force_replace=force_replace)
