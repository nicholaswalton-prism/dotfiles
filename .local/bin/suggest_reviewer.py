#!/usr/bin/env python3
"""Rank teammates by how little they know the area a PR touches.

Familiarity comes from Git history, decayed by age, on two axes:
  area:   commits that touch the PR's files (full weight) or nearby files
          (partial weight by shared directory depth);
  domain: commits that touch the same domains as the PR: for Python files,
          the modules they import (boto3, pydantic, ...), except the
          standard library and modules only tests import; for
          other files, their suffix (.tf, .proto, ...) or their name when
          there is none (Dockerfile, Makefile).
The people at the top know the area and domain least, so reviewing the PR
teaches them the most. Docs, lock files and generated files say little about
either, so they are ignored by default (see --ignore and --no-default-ignores).

Usage (from inside the repo, on the PR branch):
    suggest_reviewer.py                      # PR = origin/main...HEAD
    suggest_reviewer.py --base parent-branch # stacked PR
"""

import argparse
import ast
import fnmatch
import functools
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path, PurePosixPath

DAY = 86400
REPO_ROOT = "."  # set in main()
# Matched against file names, not paths.
DEFAULT_IGNORES = [
    "*.md",                                   # docs
    "*.lock", "*-lock.json", "*-lock.yaml",   # uv, buf, Cargo, npm, pnpm, ...
    "*_pb2.py", "*_pb2.pyi",                  # generated protobuf stubs
    "*_pb2_grpc.py", "*_pb2_grpc.pyi",
]


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], check=True, capture_output=True, text=True
    ).stdout


def ignored(f: PurePosixPath, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(f.name, pat) for pat in patterns)


def changed_files(base: str, ignores: list[str]) -> list[PurePosixPath]:
    out = git("diff", "--name-only", f"{base}...HEAD")
    paths = (PurePosixPath(f) for f in out.splitlines() if f)
    return [f for f in paths if not ignored(f, ignores)]


def commits(since_days: int, ignores: list[str]):
    """Yield (email, name, timestamp, files) for non-merge commits."""
    out = git(
        "log", "--use-mailmap", "--no-merges", f"--since={since_days}.days",
        "--format=\x1e%aE\x1f%aN\x1f%at", "--name-only",
    )
    for record in out.split("\x1e")[1:]:
        header, _, body = record.partition("\n")
        email, name, ts = header.split("\x1f")
        files = [PurePosixPath(f) for f in body.splitlines() if f]
        files = [f for f in files if not ignored(f, ignores)]
        yield email.lower(), name, int(ts), files


def proximity(f: PurePosixPath, pr_file: PurePosixPath) -> float:
    """1 for the same file, up to 0.5 for files sharing its directories."""
    if f == pr_file:
        return 1.0
    pr_dirs = pr_file.parent.parts
    if not pr_dirs:
        return 0.0
    shared = 0
    for a, b in zip(f.parent.parts, pr_dirs):
        if a != b:
            break
        shared += 1
    return 0.5 * shared / len(pr_dirs)


PYTHON = (".py", ".pyi")
# Test libraries, dropped even where a script outside tests uses them.
TEST_TOOLING = {
    "pytest", "_pytest", "testcontainers", "hypothesis", "moto", "faker",
    "freezegun", "time_machine", "respx", "responses", "syrupy",
}


def is_test(f: PurePosixPath) -> bool:
    return (
        any(d in ("test", "tests") or d.endswith("_testing") for d in f.parent.parts)
        or f.name.startswith("test_")
        or f.stem.endswith("_test")
        or f.name == "conftest.py"
    )


@functools.cache
def imports(f: PurePosixPath) -> frozenset[str]:
    """Non-stdlib top-level modules the file imports, as it is now."""
    try:
        tree = ast.parse(Path(REPO_ROOT, f).read_bytes())
    except (OSError, SyntaxError, ValueError):
        return frozenset()  # deleted since, or not parseable
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            modules.add(node.module)
    return frozenset({m.partition(".")[0] for m in modules} - sys.stdlib_module_names)


@functools.cache
def non_test_imports() -> frozenset[str]:
    """Modules imported somewhere outside tests: the rest are test tooling."""
    files = git("ls-files", "--", "*.py", "*.pyi").splitlines()
    return frozenset().union(
        *(imports(PurePosixPath(f)) for f in files if not is_test(PurePosixPath(f)))
    ) - TEST_TOOLING


@functools.cache
def domains(f: PurePosixPath) -> frozenset[str]:
    """The file's domains.

    Python is too common to tell anyone apart, so a Python file's domains are
    the modules it imports, leaving out the standard library and modules only
    tests import (pytest, test helpers). Any other file's domain is its
    suffix, or its name when it has none.
    """
    if f.suffix not in PYTHON:
        return frozenset({f.suffix or f.name})
    return frozenset(f"import {m}" for m in imports(f) & non_test_imports())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base", default="origin/main",
                        help="ref the PR merges into (default: origin/main)")
    parser.add_argument("--history-days", type=int, default=365,
                        help="how far back familiarity counts (default: 365)")
    parser.add_argument("--active-days", type=int, default=90,
                        help="a teammate is anyone who committed in this many days (default: 90)")
    parser.add_argument("--half-life", type=float, default=120,
                        help="days for a commit's weight to halve (default: 120)")
    parser.add_argument("--domain-weight", type=float, default=0.1,
                        help="how much domain counts against area in the ranking (default: 0.1)")
    parser.add_argument("--exclude", action="append", default=[],
                        help="email to leave out (repeatable); you are always left out")
    parser.add_argument("--ignore", action="append", default=[], metavar="GLOB",
                        help="file-name glob to ignore, e.g. '*.snap' (repeatable)")
    parser.add_argument("--no-default-ignores", action="store_true",
                        help="count docs, lock files and generated files: "
                             + " ".join(DEFAULT_IGNORES))
    args = parser.parse_args()

    global REPO_ROOT
    REPO_ROOT = git("rev-parse", "--show-toplevel").strip()
    ignores = args.ignore +([] if args.no_default_ignores else DEFAULT_IGNORES)
    pr_files = changed_files(args.base, ignores)
    if not pr_files:
        raise SystemExit(f"No changes between {args.base} and HEAD "
                         "once ignored files are left out.")
    pr_domains = frozenset().union(*map(domains, pr_files))

    me = git("config", "user.email").strip().lower()
    excluded = {me, *(e.lower() for e in args.exclude)}
    now = time.time()

    area: dict[str, float] = defaultdict(float)
    domain: dict[str, float] = defaultdict(float)
    last_seen: dict[str, int] = {}
    last_in_area: dict[str, int] = {}
    names: dict[str, str] = {}

    for email, name, ts, files in commits(args.history_days, ignores):
        names.setdefault(email, name)
        last_seen[email] = max(last_seen.get(email, 0), ts)
        decay = 0.5 ** ((now - ts) / DAY / args.half_life)
        # Take the commit's best match, so one sweeping commit counts once.
        weight = max(
            (proximity(f, p) for f in files for p in pr_files), default=0.0
        )
        if weight:
            area[email] += weight * decay
            last_in_area[email] = max(last_in_area.get(email, 0), ts)
        # Share of the PR's domains this commit touched.
        if pr_domains:
            shared = pr_domains & frozenset().union(*map(domains, files))
            domain[email] += len(shared) / len(pr_domains) * decay

    team = [
        e for e, ts in last_seen.items()
        if e not in excluded
        and "[bot]" not in names[e]
        and now - ts <= args.active_days * DAY
    ]
    def total(e: str) -> float:
        return area[e] + args.domain_weight * domain[e]

    team.sort(key=lambda e: (total(e), last_in_area.get(e, 0)))

    print(f"{len(pr_files)} changed files vs {args.base}")
    print(f"domains: {', '.join(sorted(pr_domains)) or 'none'}\n")
    print("least familiar first:")
    print(f"{'total':>7}  {'area':>7}  {'domain':>7}  {'last in area':<12}  teammate")
    for e in team:
        seen = last_in_area.get(e)
        when = time.strftime("%Y-%m-%d", time.localtime(seen)) if seen else "never"
        print(f"{total(e):>7.2f}  {area[e]:>7.2f}  {domain[e]:>7.2f}  "
              f"{when:<12}  {names[e]} <{e}>")


if __name__ == "__main__":
    main()
