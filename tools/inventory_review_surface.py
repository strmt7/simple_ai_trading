"""Inventory Git paths and parse Python syntax without executing project code.

This is mechanical coverage, not a semantic review or a security certification.
Data, raw captures, credentials, and non-code files are metadata-only entries.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tokenize


ROOT = Path(__file__).resolve().parents[1]
CODE_ROOTS = frozenset({"src", "tools", "tests", "scripts"})
_FUNCTION_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef)
_CONTRACT_FIELDS = (
    "public_functions",
    "missing_docstrings",
    "missing_args_sections",
    "missing_result_sections",
)


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=ROOT)


def _public_function_contracts(tree: ast.Module) -> dict[str, int]:
    """Count function contracts without executing the source.

    Args:
        tree: The parsed Python module.

    Returns:
        Counts for publicly named module functions and direct methods of
        publicly named top-level classes.
    """
    counts = dict.fromkeys(_CONTRACT_FIELDS, 0)
    functions = [
        node
        for node in tree.body
        if isinstance(node, _FUNCTION_TYPES) and not node.name.startswith("_")
    ]
    functions.extend(
        method
        for node in tree.body
        if isinstance(node, ast.ClassDef) and not node.name.startswith("_")
        for method in node.body
        if isinstance(method, _FUNCTION_TYPES) and not method.name.startswith("_")
    )
    for node in functions:
        doc = ast.get_docstring(node) or ""
        sections = {line.strip() for line in doc.splitlines()}
        args = node.args
        has_arguments = (
            args.vararg
            or args.kwarg
            or any(
                arg.arg not in {"self", "cls"}
                for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs)
            )
        )
        has_result = node.returns is not None and not (
            isinstance(node.returns, ast.Constant) and node.returns.value is None
        )
        counts["public_functions"] += 1
        counts["missing_docstrings"] += not doc
        counts["missing_args_sections"] += (
            bool(has_arguments) and "Args:" not in sections
        )
        counts["missing_result_sections"] += has_result and sections.isdisjoint(
            {"Returns:", "Yields:"}
        )
    return counts


def inspect_python(
    raw: bytes, path: str, *, include_function_contracts: bool = False
) -> dict[str, object]:
    """Parse an inspected module using its declared encoding.

    Args:
        raw: Original Python source bytes.
        path: The tracked path used for diagnostics.
        include_function_contracts: Also count public documentation sections.

    Returns:
        Mechanical inspection status and available source metrics.
    """
    try:
        encoding, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
        source = raw.decode(encoding)
        tree = ast.parse(source, filename=path)
    except (SyntaxError, UnicodeError, LookupError) as exc:
        return {"mechanical_status": "parse_error", "error_type": type(exc).__name__}
    nodes = list(ast.walk(tree))
    result: dict[str, object] = {
        "mechanical_status": "ast_parsed_not_semantically_reviewed",
        "lines": len(source.splitlines()),
        "functions": sum(
            isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) for n in nodes
        ),
        "bare_except": sum(
            isinstance(n, ast.ExceptHandler) and n.type is None for n in nodes
        ),
    }
    if include_function_contracts:
        result.update(_public_function_contracts(tree))
    return result


def build_inventory(
    *, include_function_contracts: bool = False
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Inventory tracked paths and read the selected Python sources.

    Args:
        include_function_contracts: Include application docstring counts.

    Returns:
        Path records and a summary tied to the selected Git checkout.
    """
    rows: list[dict[str, object]] = []
    counts: dict[str, int] = {}
    # ls-files includes staged changes, but deliberately excludes all untracked
    # paths. Each row binds the index blob and, only for safe Python, worktree bytes.
    for record in git("ls-files", "--stage", "-z").split(b"\0"):
        if not record:
            continue
        metadata, raw_path = record.split(b"\t", 1)
        mode, blob, stage = metadata.decode("ascii").split()
        path = raw_path.decode("utf-8")
        if stage != "0":
            raise ValueError(
                "Resolve unmerged index entries before taking a review inventory"
            )
        parts = Path(path).parts
        row: dict[str, object] = {
            "path": path,
            "index_blob": blob,
            "mechanical_status": "metadata_only_not_reviewed",
        }
        safe_python = (
            mode in {"100644", "100755"}
            and path.endswith(".py")
            and parts[0] in CODE_ROOTS
            and not any(p.lower() in {"data", "raw", "secrets", ".env"} for p in parts)
        )
        if safe_python:
            target = ROOT / path
            if target.is_symlink() or not target.resolve().is_relative_to(ROOT):
                raise ValueError(f"Code path escapes the review root: {path}")
            if not target.is_file():
                row["mechanical_status"] = "missing_worktree_file"
            else:
                raw = target.read_bytes()
                row["working_sha256"] = hashlib.sha256(raw).hexdigest()
                row.update(
                    inspect_python(
                        raw,
                        path,
                        include_function_contracts=(
                            include_function_contracts
                            and parts[:2] == ("src", "simple_ai_trading")
                        ),
                    )
                )
        status = str(row["mechanical_status"])
        counts[status] = counts.get(status, 0) + 1
        rows.append(row)
    summary: dict[str, object] = {
        "schema_version": "review-surface-inventory-v1",
        "base_head": git("rev-parse", "HEAD").decode().strip(),
        "scope": "index paths at invocation; Python worktree bytes only in src/tools/tests/scripts",
        "untracked_paths_included": False,
        "project_modules_executed": False,
        "protected_data_contents_read": False,
        "semantic_review_complete": False,
        "tracked_path_count": len(rows),
        "mechanical_status_counts": counts,
        "python_lines": sum(int(r.get("lines", 0)) for r in rows),
        "python_functions": sum(int(r.get("functions", 0)) for r in rows),
    }
    if include_function_contracts:
        summary["public_function_contracts"] = {
            "scope": "Public module functions and direct public methods in src/simple_ai_trading",
            "modules": sum(bool(row.get("public_functions")) for row in rows),
            "counts": {
                field: sum(int(row.get(field, 0)) for row in rows)
                for field in _CONTRACT_FIELDS
            },
        }
    return rows, summary


def main() -> None:
    """Write the requested source inventory and summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--function-contracts",
        action="store_true",
        help="count public application functions and missing docstring sections",
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if not output.is_relative_to(ROOT / "docs" / "review"):
        raise ValueError("Review outputs must remain under docs/review")
    paths = (output / "inventory.tsv", output / "summary.json")
    if any(p.exists() for p in paths):
        raise FileExistsError(
            "Review snapshots are immutable; use a distinct output directory"
        )
    rows, summary = build_inventory(include_function_contracts=args.function_contracts)
    output.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO(newline="")
    fields = [
        "path",
        "index_blob",
        "working_sha256",
        "mechanical_status",
        "lines",
        "functions",
        "bare_except",
        "error_type",
    ]
    if args.function_contracts:
        fields.extend(_CONTRACT_FIELDS)
    writer = csv.DictWriter(
        buffer, fieldnames=fields, delimiter="\t", lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(rows)
    encoded = buffer.getvalue().encode("utf-8")
    summary["inventory_sha256"] = hashlib.sha256(encoded).hexdigest()
    summary_text = json.dumps(summary, indent=2)
    artifacts = (
        (paths[0], encoded),
        (paths[1], (summary_text + "\n").encode("utf-8")),
    )
    created: list[Path] = []
    try:
        for path, content in artifacts:
            with path.open("xb") as handle:
                created.append(path)
                handle.write(content)
    except (OSError, KeyboardInterrupt) as error:
        for path in reversed(created):
            try:
                path.unlink(missing_ok=True)
            except OSError as cleanup_error:
                error.add_note(
                    f"Could not remove incomplete inventory {path}: {cleanup_error}"
                )
        raise
    print(summary_text)


if __name__ == "__main__":
    main()
