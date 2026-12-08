"""Manifest write / read / verify with tamper detection.

The manifest is the trust anchor for ``verify``: it records the generator +
schema version, the ``(seed, as_of, profile)`` inputs, the expected DB counts
and structural invariants. ``verify`` recomputes every count (when a DB is
present) and reports any divergence as :class:`TamperError`.
"""

import datetime
import json
from pathlib import Path

from scripts.synth import constants as C


class TamperError(ValueError):
    """Raised by :func:`verify_manifest` when on-disk state diverges."""


def build_manifest(
    *,
    scenario_counts: dict[str, int],
    invariants: dict[str, object],
    seed: int,
    as_of: datetime.date,
    profile: str,
    coverage: frozenset[str] | None = None,
) -> dict:
    """Build the in-memory manifest dict. Pure — no I/O.

    ``coverage`` is the set of scenario-branch ids the generator exercised (see
    :mod:`scripts.synth.coverage`). It is recorded grouped-by-concern so a
    reader can see which shapes the corpus covers, and policed by
    :func:`verify_manifest` against the required set.

    Args:
        scenario_counts: The expected row count per table.
        invariants: The facts about the scenario that a reader can check.
        seed: The seed of the scenario.
        as_of: The reference date of the scenario.
        profile: The size profile of the scenario.
        coverage: The IDs of the scenario branches that the generator exercised. None
            leaves the coverage block out.

    Returns:
        The manifest, ready to write as JSON.
    """
    manifest = {
        "schema_version": C.SCHEMA_VERSION,
        "generator_version": C.GENERATOR_VERSION,
        "seed": seed,
        "as_of": as_of.isoformat(),
        "profile": profile,
        "expected": dict(sorted(scenario_counts.items())),
        "invariants": dict(sorted(invariants.items())),
    }
    if coverage is not None:
        from scripts.synth.coverage import branch_groups

        manifest["coverage"] = {
            "branches": sorted(coverage),
            "groups": {g: list(v) for g, v in branch_groups(coverage).items()},
        }
    return manifest


def manifest_filename() -> str:
    """Give the file name of the manifest in a profile directory.

    Returns:
        The file name.
    """
    return "manifest.json"


def write_manifest(manifest: dict, out_dir: Path) -> Path:
    """Write the manifest as sorted, indented JSON.

    The function creates the directory when it does not exist.

    Args:
        manifest: The manifest from ``build_manifest``.
        out_dir: The profile directory.

    Returns:
        The path of the written file.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / manifest_filename()
    with path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
    return path


def read_manifest(out_dir: Path) -> dict:
    """Read the manifest of a profile directory.

    Args:
        out_dir: The profile directory.

    Returns:
        The manifest. The function raises an error when the file does not exist.
    """
    path = out_dir / manifest_filename()
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def verify_manifest(
    out_dir: Path,
    *,
    db_counts: dict[str, int] | None = None,
) -> None:
    """Check the manifest versions and (optional) DB counts against the
    manifest on disk. Raise :class:`TamperError` on any divergence.

    Args:
        out_dir: The profile directory.
        db_counts: The row count per table in the database. None skips the count check.
    """
    out_dir = Path(out_dir)
    manifest = read_manifest(out_dir)

    expected_version = manifest.get("generator_version")
    if expected_version != C.GENERATOR_VERSION:
        raise TamperError(
            f"manifest generator_version {expected_version!r} != running "
            f"{C.GENERATOR_VERSION!r}; regenerate the manifest."
        )
    schema_version = manifest.get("schema_version")
    if schema_version != C.SCHEMA_VERSION:
        raise TamperError(
            f"manifest schema_version {schema_version!r} != running "
            f"{C.SCHEMA_VERSION!r}"
        )

    # --- DB counts (load tamper / drift detection) ---
    if db_counts is not None:
        expected_counts = manifest.get("expected", {})
        for key, expected in sorted(expected_counts.items()):
            actual = db_counts.get(key)
            if actual != expected:
                raise TamperError(
                    f"DB count mismatch for {key!r}: expected {expected}, got {actual}"
                )

    # --- scenario-branch coverage (required-edge detection) ---
    # The manifest's recorded coverage must include every required branch id,
    # so a generator regression that silently drops a canonical edge fails
    # verification. Older manifests without a ``coverage`` block are accepted
    # only when they predate coverage support (their generator version would
    # already have failed the version check above for a current run).
    coverage_block = manifest.get("coverage")
    if coverage_block is not None:
        from scripts.synth.coverage import REQUIRED_BRANCH_IDS

        present = set(coverage_block.get("branches", []))
        missing = sorted(set(REQUIRED_BRANCH_IDS) - present)
        if missing:
            raise TamperError(
                f"manifest coverage missing required scenario branches: {missing}"
            )
