"""Repository conventions that a machine can check.

The ratchet counts each convention break per source file. A count must not
rise above ``conventions_baseline.json``. When a count falls, run
``uv run python -m tests.test_conventions`` to lower the baseline.

A genuine exception carries a marker on the line of the finding. For a
finding in a function signature, any line of the signature will do::

    def narrow(value: object) -> str:  # convention: allow object-annotation (why)

The reason is mandatory. An allowed finding does not count.
"""

import ast
import json
import re
import subprocess
import sys
import tokenize
from collections import Counter
from collections.abc import Iterator
from io import StringIO
from pathlib import Path
from typing import NamedTuple

from financial_dashboard.db.models import Base

REPO = Path(__file__).resolve().parent.parent
BASELINE = Path(__file__).with_name("conventions_baseline.json")
SCHEMA_DOC = REPO / "docs" / "database.md"
SOURCE_ROOTS = ("financial_dashboard", "scripts")
ROUTER_DIRS = ("financial_dashboard/api", "financial_dashboard/web")
RUFF_RULES = ("ANN001", "ANN201", "ANN202", "ANN401")
AST_RULES = (
    "class-after-function",
    "getattr-default",
    "isinstance-tuple",
    "object-annotation",
    "public-docstring",
    "route-opens-session",
    "session-factory-parameter",
    "tuple-signature",
)
ALLOW_MARKER_RULE = "allow-marker"
ALLOW_MARKER = re.compile(r"convention:\s*allow\b[ \t]*([\w-]*)[ \t]*(?:\(([^)]*)\))?")
ER_ENTITY = re.compile(r"^\s+([A-Z_]+) \{$")
ER_EDGE = re.compile(r"^\s+([A-Z_]+) \S+ ([A-Z_]+) :")
MODEL_TABLE_ROW = re.compile(r"^\| `\w+` \| `(\w+)` \|", re.M)

type Counts = dict[str, dict[str, int]]
type FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef


class Finding(NamedTuple):
    rule: str
    path: str
    line: int


class AllowMarker(NamedTuple):
    rule: str
    path: str
    lines: frozenset[int]
    reason: str


class ErDiagram(NamedTuple):
    columns: dict[str, set[str]]
    edges: set[frozenset[str]]


def _has_fixed_tuple(annotation: ast.expr | None) -> bool:
    """Tell if an annotation holds a fixed-size tuple at any depth.

    Args:
        annotation: A parameter or return annotation, or None.

    Returns:
        True for ``tuple[A, B]`` and ``list[tuple[A, B]]``. False for the
        variadic ``tuple[A, ...]``.
    """
    if annotation is None:
        return False
    for node in ast.walk(annotation):
        match node:
            case ast.Subscript(value=ast.Name(id="tuple"), slice=items):
                match items:
                    case ast.Tuple(elts=[*_, ast.Constant(value=last)]):
                        variadic = last is Ellipsis
                    case _:
                        variadic = False
                if not variadic:
                    return True
    return False


def _lacks_docstring_sections(node: FunctionNode) -> bool:
    """Tell if a public function lacks a docstring with its sections.

    Args:
        node: A function definition.

    Returns:
        True when the function is public and has no docstring, has parameters
        but no ``Args:`` section, or returns a value but has no ``Returns:``
        or ``Yields:`` section.
    """
    if node.name.startswith("_"):
        return False
    doc = ast.get_docstring(node)
    if doc is None:
        return True
    params = [
        arg.arg
        for arg in node.args.posonlyargs + node.args.args + node.args.kwonlyargs
        if arg.arg not in ("self", "cls")
    ]
    returns_value = node.returns is not None and ast.unparse(node.returns) != "None"
    return (bool(params) and "Args:" not in doc) or (
        returns_value and "Returns:" not in doc and "Yields:" not in doc
    )


def _call_findings(node: ast.Call, in_router: bool) -> Iterator[str]:
    """Yield the rules that one call expression breaks.

    Args:
        node: A call expression.
        in_router: True when the file is an API or web route module.

    Yields:
        The name of each broken rule.
    """
    if not isinstance(node.func, ast.Name):
        return
    match node.func.id, node.args:
        case "getattr", [target, ast.Constant(), _]:
            if not ast.unparse(target).endswith(".state"):
                yield "getattr-default"
        case "isinstance", [_, ast.Tuple()]:
            yield "isinstance-tuple"
        case "async_session", _ if in_router:
            yield "route-opens-session"


def _function_findings(node: FunctionNode) -> Iterator[str]:
    """Yield the rules that one function signature or docstring breaks.

    Args:
        node: A function definition.

    Yields:
        The name of each broken rule.
    """
    args = node.args.posonlyargs + node.args.args + node.args.kwonlyargs
    annotations = [arg.annotation for arg in args] + [node.returns]
    if any(_has_fixed_tuple(annotation) for annotation in annotations):
        yield "tuple-signature"
    for annotation in annotations:
        if isinstance(annotation, ast.Name) and annotation.id == "object":
            yield "object-annotation"
    if any(arg.arg == "async_session_factory" for arg in args):
        yield "session-factory-parameter"
    if _lacks_docstring_sections(node):
        yield "public-docstring"


def _ast_findings(path: str, tree: ast.Module) -> Iterator[Finding]:
    """Yield each convention break that the syntax tree of one file shows.

    Args:
        path: The file path, relative to the repository root.
        tree: The parsed module.

    Yields:
        One finding per break.
    """
    seen_function = False
    for statement in tree.body:
        if isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef):
            seen_function = True
        elif isinstance(statement, ast.ClassDef) and seen_function:
            yield Finding("class-after-function", path, statement.lineno)
    in_router = path.startswith(ROUTER_DIRS)
    for node in ast.walk(tree):
        match node:
            case ast.Call():
                rules = _call_findings(node, in_router)
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                rules = _function_findings(node)
            case _:
                continue
        for rule in rules:
            yield Finding(rule, path, node.lineno)


def _ruff_findings() -> Iterator[Finding]:
    """Yield each break of the ratcheted ruff rules.

    Yields:
        One finding per ruff diagnostic.
    """
    result = subprocess.run(
        [sys.executable, "-m", "ruff", "check", "--output-format", "json"]
        + ["--select", ",".join(RUFF_RULES), *SOURCE_ROOTS],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    for item in json.loads(result.stdout):
        path = Path(item["filename"]).relative_to(REPO).as_posix()
        yield Finding(item["code"], path, item["location"]["row"])


def _marker_spans(tree: ast.Module) -> dict[int, frozenset[int]]:
    """Map each line of a signature or a call to the lines that a marker covers.

    Args:
        tree: The parsed module.

    Returns:
        For a line in a function signature, the lines from ``def`` to the line
        before the body. For a line in a wrapped call, the line itself and the
        first line of the smallest wrapped call that holds it, where the
        checker reports a call. A line in both gets the lines of both. The
        formatter can move a comment to any of these lines.
    """
    signatures: dict[int, frozenset[int]] = {}
    calls: dict[int, tuple[int, int]] = {}
    for node in ast.walk(tree):
        match node:
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                end = max(node.lineno, node.body[0].lineno - 1)
                span = frozenset(range(node.lineno, end + 1))
                signatures.update(dict.fromkeys(span, span))
            case ast.Call(end_lineno=int(end)) if end > node.lineno:
                for line in range(node.lineno, end + 1):
                    if line not in calls or calls[line][1] - calls[line][0] >= (
                        end - node.lineno
                    ):
                        calls[line] = (node.lineno, end)
    return {
        line: signatures.get(line, frozenset())
        | frozenset({line, calls.get(line, (line,))[0]})
        for line in signatures.keys() | calls.keys()
    }


def _allow_markers(path: str, source: str) -> Iterator[AllowMarker]:
    """Yield each allow marker in the comments of one file.

    Args:
        path: The file path, relative to the repository root.
        source: The text of the file.

    Yields:
        One marker per ``convention: allow`` comment. The rule or the reason
        is empty when the comment does not give it. A marker in a function
        signature or a wrapped call covers the lines of that node.
    """
    spans = _marker_spans(ast.parse(source))
    for token in tokenize.generate_tokens(StringIO(source).readline):
        if token.type != tokenize.COMMENT:
            continue
        line = token.start[0]
        for found in ALLOW_MARKER.finditer(token.string):
            reason = (found.group(2) or "").strip()
            lines = spans.get(line, frozenset({line}))
            yield AllowMarker(found.group(1), path, lines, reason)


def _apply_allow_markers(
    findings: list[Finding], markers: list[AllowMarker]
) -> list[Finding]:
    """Drop each allowed finding and report each bad marker.

    Args:
        findings: The findings of all rules.
        markers: The allow markers of the same files.

    Returns:
        The findings that still count. A marker is a finding itself when it
        names an unknown rule, gives no reason, or allows nothing.
    """
    kept: list[Finding] = []
    allowed: set[Finding] = set()
    for marker in markers:
        covered = {
            finding
            for finding in findings
            if (finding.rule, finding.path) == (marker.rule, marker.path)
            and finding.line in marker.lines
        }
        if marker.rule in RUFF_RULES + AST_RULES and marker.reason and covered:
            allowed |= covered
        else:
            kept.append(Finding(ALLOW_MARKER_RULE, marker.path, min(marker.lines)))
    kept.extend(finding for finding in findings if finding not in allowed)
    return kept


def collect_findings() -> list[Finding]:
    """Collect every convention break in the source roots.

    Returns:
        The findings of the syntax-tree rules and the ruff rules, without the
        findings that an allow marker covers.
    """
    findings = list(_ruff_findings())
    markers: list[AllowMarker] = []
    for root in SOURCE_ROOTS:
        for file in sorted((REPO / root).rglob("*.py")):
            path = file.relative_to(REPO).as_posix()
            source = file.read_text()
            findings.extend(_ast_findings(path, ast.parse(source)))
            markers.extend(_allow_markers(path, source))
    return _apply_allow_markers(findings, markers)


def count_findings(findings: list[Finding]) -> Counts:
    """Count findings per rule and file.

    Args:
        findings: The findings to count.

    Returns:
        A mapping of rule to file path to count, in sorted order.
    """
    counter = Counter((finding.rule, finding.path) for finding in findings)
    counts: Counts = {}
    for (rule, path), count in sorted(counter.items()):
        counts.setdefault(rule, {})[path] = count
    return counts


def _docs_er_diagram() -> ErDiagram:
    """Parse the Mermaid schema diagram in docs/database.md.

    Returns:
        The columns of each entity, and each drawn relationship as a pair of
        table names.
    """
    doc = SCHEMA_DOC.read_text()
    block = doc.split("```mermaid\nerDiagram\n")[1].split("```")[0]
    columns: dict[str, set[str]] = {}
    edges: set[frozenset[str]] = set()
    entity: str | None = None
    for line in block.splitlines():
        if found := ER_ENTITY.match(line):
            entity = found.group(1).lower()
            columns[entity] = set()
        elif line.strip() == "}":
            entity = None
        elif entity is not None and line.strip():
            columns[entity].add(line.split()[1])
        elif found := ER_EDGE.match(line):
            edges.add(frozenset((found.group(1).lower(), found.group(2).lower())))
    return ErDiagram(columns, edges)


def test_convention_breaks_match_the_baseline() -> None:
    findings = collect_findings()
    current = count_findings(findings)
    baseline: Counts = json.loads(BASELINE.read_text())
    grown = [
        f"{rule} {path}: lines "
        f"{[f.line for f in findings if (f.rule, f.path) == (rule, path)]}"
        for rule, by_path in current.items()
        for path, count in by_path.items()
        if count > baseline.get(rule, {}).get(path, 0)
    ]
    fallen = [
        f"{rule} {path}"
        for rule, by_path in baseline.items()
        for path, allowed in by_path.items()
        if current.get(rule, {}).get(path, 0) < allowed
    ]

    assert not grown, (
        "New convention breaks. Fix them. If you moved or renamed a file, move "
        "its counts to the new path in tests/conventions_baseline.json:\n"
        + "\n".join(grown)
    )
    assert not fallen, (
        "Fewer breaks than the baseline. Run "
        "`uv run python -m tests.test_conventions` to lower it:\n" + "\n".join(fallen)
    )


def _rules_in(source: str) -> list[str]:
    """Check one source text with the syntax-tree rules and its allow markers.

    Args:
        source: The text of a Python module.

    Returns:
        The rule of each finding that still counts.
    """
    findings = list(_ast_findings("sample.py", ast.parse(source)))
    markers = list(_allow_markers("sample.py", source))
    return sorted(finding.rule for finding in _apply_allow_markers(findings, markers))


def test_allow_marker_with_a_reason_drops_the_finding() -> None:
    body = "\n    return str(value)\n"
    signature = "def _narrow(value: object) -> str:"
    allowed = "  # convention: allow object-annotation (narrows any value)"

    assert _rules_in(signature + allowed + body) == []
    # The formatter moves the comment of a long signature to its last line.
    assert (
        _rules_in("def _narrow(\n    value: object,\n) -> str:" + allowed + body) == []
    )
    assert _rules_in(signature + body) == ["object-annotation"]
    assert (
        _rules_in(
            "x = getattr(\n    v, 'x', None\n)  # convention: allow getattr-default (why)\n"
        )
        == []
    )
    # A marker in one wrapped call does not cover a nested or a next call.
    assert _rules_in(
        "x = getattr(\n    getattr(v, 'a', None),\n    'b',\n    None,\n)"
        "  # convention: allow getattr-default (why)\n"
    ) == ["getattr-default"]
    assert _rules_in(
        "x = f(\n    getattr(\n        v, 'x', None\n    ),  # convention: allow"
        " getattr-default (why)\n    getattr(\n        v, 'y', None\n    ),\n)\n"
    ) == ["getattr-default"]
    assert (
        _rules_in(
            "def _narrow(\n    value: object = dict(\n        a=1\n    ),"
            + allowed
            + "\n) -> str:"
            + body
        )
        == []
    )
    assert _rules_in(signature + "  # convention: allow object-annotation" + body) == [
        ALLOW_MARKER_RULE,
        "object-annotation",
    ]
    assert _rules_in(signature + "  # convention: allow no-such-rule (why)" + body) == [
        ALLOW_MARKER_RULE,
        "object-annotation",
    ]
    assert _rules_in(
        signature + "  # convention: allow tuple-signature (why)" + body
    ) == [
        ALLOW_MARKER_RULE,
        "object-annotation",
    ]


def test_docs_schema_matches_the_models() -> None:
    diagram = _docs_er_diagram()
    tables = Base.metadata.tables
    model_columns = {name: set(table.columns.keys()) for name, table in tables.items()}
    foreign_keys = {
        frozenset((table.name, key.column.table.name))
        for table in tables.values()
        for key in table.foreign_keys
    }
    doc = SCHEMA_DOC.read_text()
    summary = doc.split("## Database Models\n")[1].split("### Schema Diagram")[0]

    assert diagram.columns == model_columns
    assert diagram.edges == foreign_keys
    assert set(MODEL_TABLE_ROW.findall(summary)) == set(tables)


def lower_baseline() -> None:
    """Write the baseline with each count lowered to the current count.

    A count never rises here. A new break must be fixed, not recorded.
    """
    current = count_findings(collect_findings())
    old: Counts = json.loads(BASELINE.read_text()) if BASELINE.exists() else current
    lowered: Counts = {}
    for rule, by_path in old.items():
        for path, allowed in by_path.items():
            if count := min(allowed, current.get(rule, {}).get(path, 0)):
                lowered.setdefault(rule, {})[path] = count
    BASELINE.write_text(json.dumps(lowered, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    lower_baseline()
