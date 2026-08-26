#!/usr/bin/env python3
"""Create a no-hash, full tracked-file coverage ledger for reference repos."""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
from collections import Counter
from pathlib import Path


TEXT_SUFFIXES = {
    "", ".cfg", ".csv", ".gitignore", ".json", ".md", ".py", ".sh",
    ".toml", ".txt", ".yaml", ".yml",
}
CONTROL_KEYWORDS = (
    "action", "command", "contact", "curriculum", "distill", "grasp",
    "heading", "hierarch", "option", "place", "ppo", "release", "reward",
    "skill", "stability", "state machine", "teacher", "termination", "wheel",
)


def tracked_files(repo: Path, prefix: str) -> list[str]:
    command = [
        "git", "-C", str(repo), "-c", "core.quotePath=false", "ls-files", "-z",
    ]
    if prefix:
        command.extend(["--", f"{prefix.rstrip('/')}/**"])
    raw = subprocess.check_output(command)
    return [item.decode("utf-8") for item in raw.split(b"\0") if item]


def python_structure(text: str) -> dict[str, object]:
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        return {"parse_status": "syntax_error", "error": str(exc)}
    classes: list[str] = []
    functions: list[str] = []
    imports: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            classes.append(node.name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append(node.name)
        elif isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.append(node.module or "")
    return {
        "parse_status": "ok",
        "module_docstring": ast.get_docstring(tree),
        "classes": classes,
        "functions": functions,
        "imports": imports,
    }


def inspect_file(repo: Path, relative: str) -> dict[str, object]:
    path = repo / relative
    row: dict[str, object] = {"path": relative, "exists": path.is_file()}
    if not path.is_file():
        row["read_status"] = "missing_from_sparse_worktree"
        return row
    data = path.read_bytes()
    suffix = path.suffix.lower()
    row.update({"bytes": len(data), "suffix": suffix or "[none]"})
    is_text = suffix in TEXT_SUFFIXES and b"\0" not in data[:8192]
    if not is_text:
        row["read_status"] = "binary_metadata_only"
        return row
    text = data.decode("utf-8", errors="replace")
    lower = text.lower()
    row.update(
        {
            "read_status": "full_text_read",
            "line_count": len(text.splitlines()),
            "replacement_character_count": text.count("\ufffd"),
            "headings": [
                line.strip() for line in text.splitlines()
                if re.match(r"^#{1,6}\s+", line)
            ],
            "keyword_counts": {
                keyword: lower.count(keyword) for keyword in CONTROL_KEYWORDS
                if keyword in lower
            },
        }
    )
    if suffix == ".py":
        row["python"] = python_structure(text)
        row["manager_term_counts"] = {
            token: text.count(token)
            for token in ("ObsTerm(", "RewTerm(", "EventTerm(", "DoneTerm(", "CurrTerm(")
            if token in text
        }
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--prefix", default="")
    parser.add_argument("--name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    repo = args.repo.resolve()
    files = tracked_files(repo, args.prefix)
    rows = [inspect_file(repo, relative) for relative in files]
    status_counts = Counter(str(row["read_status"]) for row in rows)
    suffix_counts = Counter(str(row.get("suffix", "[missing]")) for row in rows)
    branch = subprocess.check_output(
        ["git", "-C", str(repo), "branch", "--show-current"], text=True
    ).strip()
    commit = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    license_candidates = [
        row["path"] for row in rows
        if Path(str(row["path"])).name.lower().startswith(("license", "copying"))
    ]
    payload = {
        "schema_version": 1,
        "audit_kind": "full_git_tracked_file_coverage_without_hash_verification",
        "repository_name": args.name,
        "repository_root": str(repo),
        "path_prefix": args.prefix,
        "branch": branch,
        "commit": commit,
        "tracked_file_count": len(files),
        "read_status_counts": dict(sorted(status_counts.items())),
        "suffix_counts": dict(sorted(suffix_counts.items())),
        "license_candidates": license_candidates,
        "files": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "repository": args.name,
                "tracked": len(files),
                "statuses": dict(status_counts),
                "output": str(args.output),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
