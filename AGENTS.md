# AGENTS.md

Run all four gates before you finish. CI runs the same commands.

- `uv run ruff check financial_dashboard tests scripts`
- `uv run ruff format --check financial_dashboard tests scripts`
- `uv run ty check financial_dashboard`
- `uv run pytest -q`

Facts that no check can tell you:

- The committed `[tool.uv.sources]` pins each sibling parser by git URL. Use a
  `path = "../<name>"` source for local work only. Revert it and run `uv lock`
  before you push. CI refuses a path source.
- `except X, Y:` without parentheses is valid here (PEP 758). The formatter
  writes it.
- A dry run opens a savepoint and rolls it back in `finally`.
- Reuse `core.templating.format_inr_exact` for rupee text and the
  `core/dates.py` helpers for dates.
- Keep HTTP routes, JSON response shapes and parser `email_type` values
  unless the task allows a breaking change.

## Testing

- Extend an existing test. Add a new test only for a contract that no test
  covers.
- Test behavior: response values, side effects and visible output. Do not
  test private structure, markup or facts the type checker proves.
- Keep one failure case per contract.
- A duplicate or phantom ledger row is the worst failure. A matcher, merge or
  reconciler path keeps its zero-candidate, many-candidate and idempotence
  cases.
