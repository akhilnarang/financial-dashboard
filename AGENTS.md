# AGENTS.md

Run all four gates before you finish. CI runs the same commands.

- `uv run ruff check .`
- `uv run ruff format --check .`
- `uv run ty check financial_dashboard`
- `uv run pytest -q`

Two facts that no check can tell you:

- The committed `[tool.uv.sources]` pins each sibling parser by git URL. Use a
  `path = "../<name>"` source for local work only. Revert it and run `uv lock`
  before you push. CI refuses a path source.
- `except X, Y:` without parentheses is valid here (PEP 758). The formatter
  writes it.
