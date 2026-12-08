# Scripts and dev tools

## Synthetic seed

`scripts/synth/` builds a **deterministic, offline** synthetic dashboard seed. It never touches a production database — the loader writes only to a dedicated `data/synthetic/<profile>/synthetic.db` guarded by path checks and a destructive-reset confirmation.

```bash
uv run python -m scripts.synth generate   # write the scenario manifest
uv run python -m scripts.synth load       # load the scenario into the synthetic DB
uv run python -m scripts.synth verify     # recompute counts; detect tampering
uv run python -m scripts.synth reset --reset --confirm-reset yes-delete-the-synthetic-db
```

## Seed Scripts

### scripts/seed.py
Seeds all default fetch rules for supported banks. Safe to run multiple times (idempotent — skips rules that already exist by `(provider, sender, subject)`). After adding email sources via the web UI, re-running `seed.py` will also auto-assign `source_id` to any unlinked rules that match by provider.

```bash
uv run python scripts/seed.py
```

## Dev Tools

- `scripts/main.py` — CLI tool for listing/dumping emails from Gmail or Fastmail directly
- `scripts/populate.py` — Seed transactions from local `.eml` files in `data/`
- `scripts/seed.py` — Seed fetch rules for all known bank senders (idempotent)
- `scripts/synth/` — Deterministic synthetic seed (`uv run python -m scripts.synth …`; see [Synthetic seed](#synthetic-seed))
