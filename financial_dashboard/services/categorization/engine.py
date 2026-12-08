"""Orchestrates rule + LLM categorization for a single transaction, and the
selection query used by the sweep."""

import json
from collections.abc import Sequence

from sqlalchemy import Select, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from financial_dashboard.db.models import (
    Account,
    AuditAction,
    AuditInteraction,
    CategoryReviewDecision,
    TelegramOutboundDelivery,
    Transaction,
    Setting,
    as_utc,
    utc_now,
)
from financial_dashboard.services.categorization import openai_provider
from financial_dashboard.services.categorization.family import (
    is_family_spend,
    load_family_cards,
    requeue_family_spend,
)
from financial_dashboard.services.categorization.fewshot import (
    FewShotExample,
    get_similar_examples,
)
from financial_dashboard.services.categorization.llm import NEEDS_REVIEW, LlmResult
from financial_dashboard.services.categorization.hashing import (
    build_input_payload,
    compute_input_hash,
    compute_transaction_confirmation_hash,
)
from financial_dashboard.services.categorization.rules import (
    RULESET_VERSION,
    load_rule_config,
    match_rules,
)
from financial_dashboard.services.categorization.polarity import resolve_direction
from financial_dashboard.services.categorization.slugs import MANUAL_ONLY_SLUGS
from financial_dashboard.services.categorization.review_decisions import (
    DECISION_TTL,
    candidates_from_result,
    create_or_reuse_decision,
    shows_same_prompt,
)
from financial_dashboard.services.categorization.decision_lifecycle import (
    supersede_active_decisions,
)
from financial_dashboard.services.categorization.self_transfer import (
    apply_reference_self_transfer_rule,
)
from financial_dashboard.services.categorization.vocabulary import (
    get_active_slugs,
    get_vocab_version,
)
from financial_dashboard.services.settings import (
    get_openai_api_key,
    get_openai_base_url,
    get_redact_name_tokens,
    get_setting,
)


async def resolve_account_type(session: AsyncSession, txn: Transaction) -> str | None:
    """Read the type of the account that a transaction is linked to.

    The account is read again from the database, so a change by another writer
    is seen.

    Args:
        session: The database session to read from.
        txn: The transaction.

    Returns:
        The account type, or None when the transaction has no account.
    """
    if txn.account_id is None:
        return None
    account = await session.get(Account, txn.account_id, populate_existing=True)
    return account.type if account else None


async def requeue_after_enrichment(session: AsyncSession, txn: Transaction) -> None:
    """Retry unresolved model results only when classifier inputs changed.

    A row that the enrichment shows to be a family spend goes back to the rule
    pass, so that the family rule can set it.

    Args:
        session: The database session. The caller commits.
        txn: The transaction that a second source just enriched.
    """
    if await requeue_family_spend(session, await load_family_cards(session), txn):
        return
    if txn.category_method != "llm" or (
        txn.category != "unknown" and txn.review_status not in ("pending", "notified")
    ):
        return
    account_type = await resolve_account_type(session, txn)
    if (
        compute_input_hash(build_input_payload(txn, account_type))
        == txn.category_input_hash
    ):
        return
    txn.category_method = "pending_llm"
    txn.review_status = None
    txn.review_reason = None
    await supersede_active_decisions(session, txn.id)


def _active_model_name() -> str:
    """Return the model identifier of the OpenAI-compatible provider."""
    return get_setting("openai.model") or "gpt-4o-mini"


async def _llm_classify(
    *,
    fields,  # convention: allow ANN001 (see PR note)
    examples: Sequence[FewShotExample],
    active_slugs: list[str],
) -> LlmResult:
    # Thin indirection so tests can monkeypatch the network call.
    return await openai_provider.classify(
        fields=fields,
        examples=examples,
        active_slugs=active_slugs,
        api_key=get_openai_api_key(),
        model=_active_model_name(),
        base_url=get_openai_base_url(),
        reasoning_effort=get_setting("openai.reasoning_effort") or "",
        name_tokens=get_redact_name_tokens(),
        confidence_threshold=_confidence_threshold(),
    )


def _confidence_threshold() -> float:
    try:
        return float(get_setting("categorization.confidence_threshold") or "0.6")
    except ValueError, TypeError:
        return 0.6


async def _record_merchant_lookup(
    session: AsyncSession,
    txn: Transaction,
    result: LlmResult,
    *,
    before: dict[str, object],
    input_hash: str,
    gate_reason: str | None,
    stale: bool = False,
) -> None:
    if result.merchant_search is None:
        return
    evidence = result.merchant_search
    if not stale and txn.review_status == "pending":
        txn.review_reason = (txn.review_reason or result.reason) + (
            "\nMerchant lookup: "
            + evidence["status"]
            + "".join("\nSource: " + source["url"] for source in evidence["sources"])
        )
    audit = AuditInteraction(
        # Background lookup has no inbound Telegram event or delivery.
        inbound_chat_id=0,
        trigger="merchant_lookup",
        transaction_id=txn.id,
        status="completed",
        outcome="stale"
        if stale
        else "needs_review"
        if txn.review_status == "pending"
        else "classified",
        error_code="transaction_changed" if stale else evidence.get("error_code"),
        provider="openai",
        model=evidence.get("model", _active_model_name()),
        prompt_version="merchant-lookup-v1",
        output_mode="web_search",
        model_input_json=json.dumps(
            {
                "merchant": evidence["merchant"],
                "city": evidence["city"],
                "category_input_hash": input_hash,
            }
        ),
        model_output_json=json.dumps(
            {
                "merchant_search": evidence,
                "before": before,
                "result": {
                    "category": result.slug,
                    "confidence": result.confidence,
                    "reason": result.reason,
                },
                "applied_category": None if stale else txn.category,
                "current_category": txn.category,
                "review_status": txn.review_status,
                "gate_reason": gate_reason,
            }
        ),
        model_explanation=result.reason,
        completed_at=utc_now(),
    )
    session.add(audit)
    if stale:
        return
    await session.flush()
    session.add(
        AuditAction(
            interaction_id=audit.id,
            transaction_id=txn.id,
            action_type="categorize_transaction",
            target_type="transaction",
            target_id=txn.id,
            arguments_json=json.dumps({"category": result.slug}),
            before_json=json.dumps(before),
            after_json=json.dumps(
                {
                    "category": txn.category,
                    "confidence": txn.category_confidence,
                    "method": txn.category_method,
                }
            ),
            status="applied",
        )
    )


async def categorize_one(
    session: AsyncSession, txn: Transaction, *, use_llm: bool
) -> str:
    """Categorize one transaction with the rules, then with the model.

    The self-transfer rule and the fixed rules run first and are authoritative.
    The model runs only when no rule matches. A model result that is not sure
    gets a direction default and a review decision.

    Args:
        session: The database session. The caller commits.
        txn: The transaction to categorize. The function changes it in place.
        use_llm: False for the rule pass. A row without a rule match is then
            left for the model pass.

    Returns:
        ``rule`` when a rule set the category, ``llm`` when the model pass
        handled the row, and ``skip`` when nothing was decided.
    """
    if await apply_reference_self_transfer_rule(session, txn):
        return "rule"

    account_type = await resolve_account_type(session, txn)
    payload = build_input_payload(txn, account_type)
    input_hash = compute_input_hash(payload)
    fields = {
        "counterparty": txn.counterparty,
        "raw_description": txn.raw_description,
        "channel": txn.channel,
        "email_type": txn.email_type,
        "direction": txn.direction,
        "amount": str(txn.amount),
        "currency": txn.currency or "INR",
        # The bank identifies a "<Bank> FD" fixed-deposit counterparty label.
        "bank": txn.bank,
        # None when the transaction has no linked account. The rules layer needs
        # it: what a credit can possibly mean depends on the account it lands on.
        "account_type": account_type,
        "note": txn.note,
        "family_card": is_family_spend(await load_family_cards(session), txn),
    }

    rule_hit = match_rules(fields, load_rule_config())
    if rule_hit is not None:
        txn.category = rule_hit.slug
        txn.category_method = "rule"
        txn.category_confidence = rule_hit.confidence
        txn.category_model = RULESET_VERSION
        txn.category_input_hash = input_hash
        txn.category_vocab_version = get_vocab_version()
        txn.categorized_at = utc_now()
        txn.review_status = None
        await supersede_active_decisions(session, txn.id)
        return "rule"

    if not use_llm:
        # Rule pass found no match. Mark the row 'pending_llm' (not left NULL) so
        # the rule pass never re-evaluates it and the "never-touched" set strictly
        # shrinks — this is what lets the backfill terminate with full coverage.
        # The LLM pass selects 'pending_llm' rows explicitly.
        txn.category_method = "pending_llm"
        txn.category_input_hash = input_hash
        txn.category_vocab_version = get_vocab_version()
        return "skip"

    # Empty input → don't spend an LLM call. Mark as method='llm'/unknown (NOT
    # 'rule') so the stale-vocab requeue in select_needs_work_stmt reconsiders it
    # after a new slug is added; the guard above re-skips cheaply (no API call)
    # unless enrichment later populated text.
    if not (txn.counterparty or txn.raw_description or txn.note):
        txn.category = "unknown"
        txn.category_method = "llm"
        txn.category_confidence = 0.0
        txn.category_model = "empty-input"
        txn.category_input_hash = input_hash
        txn.category_vocab_version = get_vocab_version()
        txn.categorized_at = utc_now()
        txn.review_status = None
        return "llm"

    active_slugs = [
        s
        for s in (await get_active_slugs(session))
        if s != "self_transfer" and s not in MANUAL_ONLY_SLUGS
    ]
    examples = await get_similar_examples(
        session, counterparty=txn.counterparty, direction=txn.direction, limit=5
    )
    before: dict[str, object] = {
        "category": txn.category,
        "confidence": txn.category_confidence,
        "method": txn.category_method,
    }
    expected_state = compute_transaction_confirmation_hash(txn, account_type)
    result = await _llm_classify(
        fields=fields,
        examples=examples,
        active_slugs=active_slugs,
    )
    # SQLite's legacy SELECT does not start a transaction. Take a write lock on
    # a non-projection setting before reloading and applying the model result.
    await session.execute(
        update(Setting)
        .where(Setting.key == "category_vocab_version")
        .values(value=Setting.value)
    )
    current = await session.get(Transaction, txn.id, populate_existing=True)
    if current is None:
        return "skip"
    account_type = await resolve_account_type(session, current)
    if (
        current.category_method != before["method"]
        or compute_transaction_confirmation_hash(current, account_type)
        != expected_state
    ):
        await _record_merchant_lookup(
            session,
            current,
            result,
            before=before,
            input_hash=input_hash,
            gate_reason="transaction changed during categorization",
            stale=True,
        )
        return "skip"
    was_notified = txn.review_status == "notified"
    active_decision = await session.scalar(
        select(CategoryReviewDecision).where(
            CategoryReviewDecision.transaction_id == txn.id,
            CategoryReviewDecision.status == "active",
        )
    )
    active_decision_id = active_decision.id if active_decision else None
    # A background prompt owns its delivery. An assistant proposal is sent
    # by the interaction that made it.
    if active_decision is not None and await session.scalar(
        select(TelegramOutboundDelivery.id)
        .where(
            TelegramOutboundDelivery.category_review_decision_id == active_decision.id
            if active_decision.source_interaction_id is None
            else TelegramOutboundDelivery.interaction_id
            == active_decision.source_interaction_id,
            TelegramOutboundDelivery.status.in_(("abandoned", "cancelled")),
        )
        .limit(1)
    ):
        # The prompt was never sent. A new decision gets a new delivery.
        await supersede_active_decisions(session, txn.id)
        was_notified = False
    txn.category_method = "llm"
    txn.category_model = _active_model_name()
    txn.category_confidence = result.confidence
    txn.category_input_hash = input_hash
    txn.category_vocab_version = get_vocab_version()
    txn.categorized_at = utc_now()

    proposed_slug: str | None = None
    gate_reason: str | None = None
    threshold = _confidence_threshold()
    if result.slug == NEEDS_REVIEW or result.confidence < threshold:
        resolved, _ = resolve_direction("unknown", txn.direction, account_type)
        if result.slug != NEEDS_REVIEW:
            proposed, proposal_changed = resolve_direction(
                result.slug, txn.direction, account_type
            )
            proposed_slug = None if proposal_changed else proposed
        txn.category = resolved
        if result.slug == NEEDS_REVIEW:
            # The model chose no category, so the stored fallback has no support.
            txn.category_confidence = 0.0
        txn.review_status = "pending"
        txn.review_reason = result.reason
        gate_reason = (
            result.reason
            if result.slug == NEEDS_REVIEW
            and result.reason.startswith("invalid model category slug:")
            else "model abstained"
            if result.slug == NEEDS_REVIEW
            else f"confidence {result.confidence:.2f} below {threshold:.2f}"
        )
    else:
        resolved, changed = resolve_direction(result.slug, txn.direction, account_type)
        proposed_slug = resolved
        txn.category = resolved
        if changed:
            # The model gave a directionally-impossible slug — it was confused,
            # so drop confidence and queue for human review instead of storing
            # the coerced fallback silently.
            txn.review_reason = f"direction fallback: model said {result.slug}"
            txn.category_confidence = min(result.confidence, 0.4)
            txn.review_status = "pending"
            gate_reason = f"{result.slug} is incompatible with {txn.direction}"
        else:
            txn.review_status = None
            await supersede_active_decisions(session, txn.id)
    await _record_merchant_lookup(
        session,
        txn,
        result,
        before=before,
        input_hash=input_hash,
        gate_reason=gate_reason,
    )
    if txn.review_status == "pending":
        compatible_candidates = [
            candidate
            for candidate in candidates_from_result(result)
            if resolve_direction(
                str(candidate["category"]), txn.direction, account_type
            ).slug
            == candidate["category"]
        ]
        if (
            was_notified
            and active_decision is not None
            and shows_same_prompt(
                active_decision, txn, json.dumps(compatible_candidates), proposed_slug
            )
        ):
            now = utc_now()
            if (
                active_decision.expires_at is not None
                and as_utc(active_decision.expires_at) <= now
            ):
                active_decision.expires_at = now + DECISION_TTL
            txn.review_status = "notified"
            return "llm"
        decision = await create_or_reuse_decision(
            session,
            txn,
            candidates=compatible_candidates,
            gate_reason=gate_reason,
            proposed_slug=proposed_slug,
            confidence=result.confidence,
            threshold=threshold,
        )
        if was_notified and active_decision_id in (None, decision.id):
            # The user already has a prompt with the same candidates. A row
            # notified before decisions existed also keeps its old prompt.
            txn.review_status = "notified"
        else:
            txn.notify_attempts = 0
    return "llm"


def select_needs_work_stmt(*, llm: bool, limit: int) -> Select[Transaction]:
    """Rows needing (re)categorization.

    State machine for category_method:
      NULL          -> never evaluated (rule pass picks it up)
      'pending_llm' -> rule pass ran, no rule hit, awaiting the LLM pass
      'rule'/'llm'/'manual' -> categorized (rule/manual are authoritative)

    llm=False: rule pass — rows never evaluated (method IS NULL).
    llm=True: LLM pass — 'pending_llm' rows, brand-new NULL rows, OR a prior LLM
    'unknown' or unresolved review whose vocabulary is now stale (a new slug
    may now fit). Review rows already have direction-default categories.

    Args:
        llm: True to select for the model pass. False to select for the rule pass.
        limit: The maximum number of rows to select.

    Returns:
        The select statement, in id order.
    """
    current_vocab = get_vocab_version()
    if not llm:
        # Rule pass: only rows never evaluated at all.
        return (
            select(Transaction)
            .where(Transaction.category_method.is_(None))
            .order_by(Transaction.id)
            .limit(limit)
        )
    return (
        select(Transaction)
        .where(
            Transaction.category_method.is_(None)
            | (Transaction.category_method == "pending_llm")
            | (
                (
                    (Transaction.category == "unknown")
                    | Transaction.review_status.in_(("pending", "notified"))
                )
                & (Transaction.category_method == "llm")
                & (
                    Transaction.category_vocab_version.is_(None)
                    | (Transaction.category_vocab_version < current_vocab)
                )
            )
        )
        # Stable order so a persistently-failing head row can't monopolise the
        # LIMIT and starve the rest of the backlog every poll cycle.
        .order_by(Transaction.id)
        .limit(limit)
    )
