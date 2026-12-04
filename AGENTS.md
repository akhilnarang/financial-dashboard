# AGENTS.md — AI assistant instructions for financial-dashboard

## Project layout

```text
financial_dashboard/
  main.py                 FastAPI app factory + lifespan wiring
  api/                    JSON routes
  web/
    __init__.py           HTML router aggregation
    auth.py               /auth/* passkey sign-in, enrollment, sign-out
    dashboard.py
    accounts.py
    sources.py
    rules.py
    transactions.py
    emails.py
    statements.py
    bank_statements.py    Included before statements.py
    settings.py
    polling.py
    networth.py           /networth + /networth/manual
    cas.py                /cas/upload
  services/
    accounts.py
    auth.py               API tokens, passkeys, WebAuthn ceremonies
    emails.py
    fetch.py
    linker.py
    reminders.py
    rules.py
    settings.py
    sources.py
    telegram.py
    transactions.py
    networth.py           current_networth + monthly_trend (forward-fill)
    snapshots.py          balance_snapshot upsert + emit helpers
    cas_ingestion.py      ingest_cas_payload (idempotent, NSDL-canonical)
    cas_emails.py         auto-fetch CAS emails via ensure_cas_fetch_rules
    manual_items.py
    statements/
      __init__.py
      cc.py
      bank.py
      shared.py
      dates.py
  integrations/
    parsers.py
    email/
      base.py
      body.py
      parsing.py
      imap_gmail.py
      jmap_fastmail.py
      orchestrator.py
  core/                   Shared templating, date, auth, crypto, deps helpers
    auth.py               AuthMiddleware: token or session on every route
  db/                     Engine/session setup, models, enums, init_db glue
  templates/              Jinja templates
  static/                 CSS and JS assets
  data/
    failed/               Failed parse spools (.eml files, max 7 days old)
    statements/           Saved statement PDFs

scripts/
  main.py                 Raw-email dev CLI
  seed.py
  populate.py
  synth/                  Deterministic synthetic seed (generate/load/verify/reset)
  categorize_backfill.py  Drain the rule and LLM categorization sweeps by hand
  auth.py                 Passkey enroll code + API token create/list/revoke
```

## How to run

```bash
uv run uvicorn financial_dashboard.main:create_app --factory --reload
uv run python scripts/seed.py
uv run pytest -q          # parallel; warnings fail the run
uv run pytest -q -n 0     # serial
# optional, dev-only — never touches a production DB:
uv run python -m scripts.synth generate
```

## Service conventions

### Session handling

- Route handlers get `session: AsyncSession = Depends(get_session)` from `core/deps.py`.
- Services take `session: AsyncSession` as a required first parameter when the caller already owns the request session.
- Background tasks (fetch polling, Telegram handlers, reminders) open their own session with `async with async_session() as session:` and pass it onward where applicable.
- Do not add `async_session_factory` fallback parameters.

## Synthetic seed

- `scripts/synth/` writes only to a dedicated
  `data/synthetic/<profile>/synthetic.db` guarded by path checks. It never
  touches a production database.

## Style conventions

- **No `from __future__ import annotations`.** Python 3.15 + PEP 649
  makes lazy annotation evaluation the default, so the future import is
  a no-op. Don't add it to new files; existing files have it stripped.
- **Multi-value returns use `typing.NamedTuple`**, not anonymous
  tuples and not frozen dataclasses (for the typical 2–4-field case).
  NamedTuple keeps positional unpacking (`a, b = func()` and `result[0]`)
  working at every call site while giving named attribute access
  (`result.field`) for readability. Reserve `@dataclass(frozen=True)`
  for value objects with methods or many fields; reserve `BaseModel`
  for things that cross an API boundary (already the convention in
  `schemas/`). Examples in the repo: `CasEmailProcessResult`,
  `FetchSourceResult`, `MergeTransactionResult`, `ProcessedEmailParse`,
  `PdfAttachment`, `SmsIngestResult`, `RawEmailResult`.
- **Annotate every parameter and the return type** on a new function,
  including `session: AsyncSession` and ORM row parameters. A public
  helper takes a Google-style docstring with `Args:` and `Returns:`
  sections. A one-line summary alone is enough for a private helper
  whose signature already says everything.
- **No defensive `getattr(obj, "attr", default)`** for ORM columns or
  any attribute that is always present on the typed object. Use direct
  attribute access; let attribute errors surface. The only legitimate
  uses are: `request.app.state.<attr>` (state attrs may be unset before
  startup), dynamic-name `getattr(obj, field_name_variable)`, and
  module-level `def __getattr__` for lazy imports.
  A field that a pinned sibling parser does not carry yet is NOT a
  reason: bump the pin in `uv.lock` instead. A test stub that omits the
  field is not a reason either: give the stub the field.
- **Typed models, not raw dicts, for fixed-shape data.** Persisted JSON
  (for example a stored pending confirmation) is one Pydantic model, with
  a discriminated union where the shape varies by `kind`. Write it from
  the model, and parse it with the model at every read site.
- **No exceptions as control flow.** For a dry run, open a savepoint and
  roll it back in `finally`. Do not raise a private exception to undo it.
- **Precise types.** Do not write `object` or `Any` when the type is
  known; name the union. Reuse the existing formatters, such as
  `core.templating.format_inr_exact` for rupee text.
- **Inline a helper that has one caller.** A helper that several modules
  use goes in its own shared module, not in the middle of a service file.
- **Module layout:** imports, then constants, type aliases and classes
  (NamedTuples, models), then functions. Do not define a class between
  functions.
- **Use `match` over a closed set of types or kinds**, not an
  `isinstance` if/elif chain. A single `isinstance` takes `A | B`, not a
  tuple.
- **Use a walrus when it removes a line and stays readable**, as in
  `if (row := await session.get(...)) is not None: return row`.
- **Docstrings on helpers too.** A private helper whose name and signature
  do not say everything gets a real summary of what it does and why.
- **Comment only a rare why.** Do not write comments that narrate
  history, compatibility or what the code does. Put that reason in the
  commit or PR text.

## Compatibility rules

- Preserve current HTTP routes, JSON response shapes, template behavior, parser-derived `email_type` values, and script entrypoints unless a task explicitly allows a breaking change.
- Shared poll state belongs on `app.state.fetch_service`; avoid new module-level poll loops or duplicate status dicts.
- Keep `bank_statements.router` registered before `statements.router`.

## Database schema docs

- The Mermaid ER diagram in `README.md` is documentation for `financial_dashboard/db/models.py`; when models change, update the diagram, the model summary table, and the key-constraints notes together.
- Keep every ORM table in the diagram, including standalone tables such as `settings`, and include every real foreign-key edge from `cards`, `fetch_rules`, `emails`, `statement_uploads`, `bank_statement_uploads`, and `transactions`.
- If a field is only a parser/linker hint (`card_mask`, `account_mask`, similar denormalized values), describe it in nearby prose instead of drawing a fake foreign-key relationship.

## Local cross-repo development

**The committed state always uses git/PyPI-tagged sibling versions.**
`pyproject.toml`'s `[tool.uv.sources]` pins each sibling to its
`git = "https://github.com/..."` URL, and `uv.lock` records the exact SHA
that CI, deploys, and reviewers see.

When you're actively developing a change that spans this repo and a
sibling (`bank-email-parser`, `bank-statement-parser`, `cc-parser`,
`cas-parser`), you can **temporarily** swap those git sources for local
path sources so edits in the sibling are picked up immediately — no
reinstall, no version bump, no lockfile churn. The siblings live at
`../<name>` relative to this repo.

Temporary dev-only block (do NOT commit this):

```toml
[tool.uv.sources]
bank-email-parser = { path = "../bank-email-parser", editable = true }
bank-statement-parser = { path = "../bank-statement-parser", editable = true }
cc-parser = { path = "../cc-parser", editable = true }
cas-parser = { path = "../cas-parser", editable = true }
```

Rules:

- **Before pushing or opening a PR**: revert `[tool.uv.sources]` to the
  `git = "..."` form and run `uv lock` so the lockfile pins the new SHA
  (tag the sibling repo first if the change isn't already on `main`).
  Deploys run off these git sources; path sources would break CI.
- **Never commit path sources.** If `git diff pyproject.toml uv.lock` shows
  path entries or a stale lockfile, fix that before pushing.
- Sibling repo SHAs pinned by the committed lockfile can be inspected in
  `uv.lock` under the relevant `[[package]]` block.

## Testing

- Strongly avoid creating new tests. Extend an existing focused test when it can
  cover the changed behavior; add a case only for an otherwise uncovered contract.
- Require behavioral contract coverage: assert public response values, observable
  side effects, and user-visible HTTP behavior. Each case must identify the
  regression it protects against. Check this with a negative control: break the
  guard, and the case must fail.
- Cover the hot path and, at most, one meaningful failure case per contract.
  Parameterized variations count as cases; retain them only for distinct behavior.
- A money path is the exception. A duplicate or phantom ledger row is the worst
  failure in this repo, so a matcher or merge path keeps its zero-candidate,
  many-candidate, and idempotence cases.
- Do not test implementation details, private structure, or facts already checked
  by the typechecker. Stored transaction fields, amounts, categories, and cashflow
  figures are contracts.
- Test adapters at project-owned boundaries. Mock external dependencies or service
  boundaries, and verify meaningful data crosses them. A canned fake answer alone
  does not prove the integration works.
- Give a test stub every field the real object carries. An incomplete fake drives
  defensive `getattr` into production code. Fix the stub, not the caller.
- Keep UI tests limited to critical user-visible behavior, such as the figures a
  page shows and rejection of unsafe input. Avoid exact markup or CSS assertions.
- Prefer product behavior over isolated tests of test helpers.
- Request changes for excessive, redundant, or non-contract tests. When pruning,
  preserve distinct behavior rather than optimizing test counts or coverage scores.

When reporting before/after performance, use equivalent test selections and
dependencies, repeated fresh processes, and explicitly state which caches were
disabled. Measure coverage separately from timing. Report line and branch deltas;
execution coverage does not establish assertion strength, and small timing
differences within run-to-run variation do not establish a speedup or slowdown.

## Quality gates

While you work, run the test files that cover what you changed. Run the
whole suite once before you finish, and let CI catch the rest. The full
suite takes under a minute, so run it before you finish, not after every edit.

Run all of these before finishing a refactor:

- `uv run ruff check financial_dashboard tests scripts`
- `uv run ruff format --check financial_dashboard tests scripts`
- `uv run ty check financial_dashboard`
- `uv run pytest -q`

Use `uv run` for every command. PEP 758 parenthesis-free `except X, Y:` syntax is valid in this repo. Prefer `python-dateutil` helpers from `core/dates.py`.
