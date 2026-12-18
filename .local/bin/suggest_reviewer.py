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

Usage (from inside the repo):
    suggest_reviewer.py 2746 2744            # these PRs, each against its base
    suggest_reviewer.py --mine               # my ready PRs with no assignee
    suggest_reviewer.py                      # HEAD against origin/main
    suggest_reviewer.py --base parent-branch # HEAD against a stacked PR's base

PRs are read from their pushed branches (origin/<head> against origin/<base>),
so nothing is checked out and a stale local branch doesn't matter.

People to leave out, one per line (name, email or GitHub login; # comments),
go in ~/.config/suggest_reviewer/exclude; --exclude adds more per run.
Teammates show with their GitHub login, looked up from their newest commit
and cached in ~/.cache/suggest_reviewer/logins.json. --request asks each
PR's top teammate for a review. A score marked = ties with its neighbour.
"""

import argparse
import ast
import fnmatch
import functools
import json
import os
import re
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


def changed_files(
    base: str, head: str, ignores: list[str]
) -> list[PurePosixPath]:
    out = git("diff", "--name-only", f"{base}...{head}")
    paths = (PurePosixPath(f) for f in out.splitlines() if f)
    return [f for f in paths if not ignored(f, ignores)]


@functools.cache
def commits(since_days: int, ignores: tuple[str, ...]):
    """(email, name, timestamp, files) for non-merge commits, read once and
    shared by every PR in a run."""
    return list(_commits(since_days, list(ignores)))


def _commits(since_days: int, ignores: list[str]):
    out = git(
        "log", "--use-mailmap", "--no-merges", f"--since={since_days}.days",
        "--format=\x1e%aE\x1f%aN\x1f%at\x1f%H", "--name-only",
    )
    for record in out.split("\x1e")[1:]:
        header, _, body = record.partition("\n")
        email, name, ts, sha = header.split("\x1f")
        LATEST_SHA.setdefault(email.lower(), sha)  # git log runs newest first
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


def read(f: PurePosixPath, ref: str | None) -> bytes:
    """The file at ref, or in the working tree when ref is None."""
    if ref is None:
        return Path(REPO_ROOT, f).read_bytes()
    return subprocess.run(
        ["git", "show", f"{ref}:{f}"], check=True, capture_output=True
    ).stdout


@functools.cache
def imports(f: PurePosixPath, ref: str | None = None) -> frozenset[str]:
    """Non-stdlib top-level modules the file imports, at ref (a PR's head) or
    as it is now in the working tree."""
    try:
        tree = ast.parse(read(f, ref))
    except (OSError, SyntaxError, ValueError, subprocess.CalledProcessError):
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
def domains(f: PurePosixPath, ref: str | None = None) -> frozenset[str]:
    """The file's domains.

    Python is too common to tell anyone apart, so a Python file's domains are
    the modules it imports, leaving out the standard library and modules only
    tests import (pytest, test helpers). Any other file's domain is its
    suffix, or its name when it has none.
    """
    if f.suffix not in PYTHON:
        return frozenset({f.suffix or f.name})
    return frozenset(f"import {m}" for m in imports(f, ref) & non_test_imports())


NOREPLY = re.compile(r"^(?:\d+\+)?([^@]+)@users\.noreply\.github\.com$")
EXCLUDE_FILE = (
    Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    / "suggest_reviewer"
    / "exclude"
)


LATEST_SHA: dict[str, str] = {}  # each author's newest commit
LOGIN_CACHE = (
    Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    / "suggest_reviewer"
    / "logins.json"
)


def login(email: str) -> str | None:
    """The GitHub login in a noreply email, if it is one."""
    m = NOREPLY.match(email)
    return m.group(1).lower() if m else None


@functools.cache
def _login_cache() -> dict[str, str | None]:
    try:
        return json.loads(LOGIN_CACHE.read_text())
    except (FileNotFoundError, ValueError):
        return {}


@functools.cache
def repo_name() -> str:
    return gh_json("repo", "view", "--json", "nameWithOwner")["nameWithOwner"]


def github_login(email: str) -> str | None:
    """The author's GitHub login: from a noreply email, else from GitHub's
    record of their newest commit here, cached in LOGIN_CACHE. None if
    GitHub doesn't tie the commit's email to an account."""
    if found := login(email):
        return found
    cache = _login_cache()
    if email not in cache and email in LATEST_SHA:
        try:
            commit = gh_json("api", f"repos/{repo_name()}/commits/{LATEST_SHA[email]}")
        except subprocess.CalledProcessError:
            return None  # not pushed, or GitHub unreachable: try again next run
        author = commit.get("author") or {}
        cache[email] = author.get("login", "").lower() or None
        LOGIN_CACHE.parent.mkdir(parents=True, exist_ok=True)
        LOGIN_CACHE.write_text(json.dumps(cache, indent=1, sort_keys=True))
    return cache.get(email)


def saved_excludes() -> list[str]:
    try:
        lines = EXCLUDE_FILE.read_text().splitlines()
    except FileNotFoundError:
        return []
    return [line.split("#")[0].strip() for line in lines if line.split("#")[0].strip()]


def gh_json(*args: str):
    return json.loads(subprocess.run(
        ["gh", *args], check=True, capture_output=True, text=True
    ).stdout)


PR_FIELDS = "number,title,headRefName,baseRefName,isDraft,assignees"


def pull_requests(numbers: list[int], mine: bool) -> list[dict]:
    if mine:
        prs = gh_json("pr", "list", "--author", "@me", "--state", "open",
                      "--limit", "200", "--json", PR_FIELDS)
        prs = [p for p in prs if not p["isDraft"] and not p["assignees"]]
        return sorted(prs, key=lambda p: p["number"])
    return [gh_json("pr", "view", str(n), "--json", PR_FIELDS) for n in numbers]


def rank(args, base: str, head: str | None, ignores: list[str],
         excluded: set[str]):
    """(changed files, domains, teammates least familiar first), each
    teammate as (email, total, area, domain, last in area), or None when the
    PR changes nothing that counts."""
    pr_files = changed_files(base, head or "HEAD", ignores)
    if not pr_files:
        return None
    pr_domains = frozenset().union(*(domains(f, head) for f in pr_files))
    now = time.time()

    area: dict[str, float] = defaultdict(float)
    domain: dict[str, float] = defaultdict(float)
    last_seen: dict[str, int] = {}
    last_in_area: dict[str, int] = {}

    for email, name, ts, files in commits(args.history_days, tuple(ignores)):
        NAMES.setdefault(email, name)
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

    def is_excluded(e: str) -> bool:
        return bool({e, NAMES[e].lower(), login(e), _login_cache().get(e)} & excluded)

    team = [
        e for e, ts in last_seen.items()
        if not is_excluded(e)
        and "[bot]" not in NAMES[e]
        and now - ts <= args.active_days * DAY
    ]

    def total(e: str) -> float:
        return area[e] + args.domain_weight * domain[e]

    team.sort(key=lambda e: (total(e), last_in_area.get(e, 0)))
    ranked = [(e, total(e), area[e], domain[e], last_in_area.get(e)) for e in team]
    return pr_files, pr_domains, ranked


NAMES: dict[str, str] = {}


def who(e: str) -> str:
    gh_login = github_login(e)
    return f"{NAMES[e]} (@{gh_login})" if gh_login else NAMES[e]


NO_AREA = "nobody ranked has touched these files: ranked by domain alone"


def no_area(ranked) -> bool:
    """Whether area tells nobody apart, so domain alone ranks them."""
    return bool(ranked) and all(a == 0 for _, _, a, _, _ in ranked)


def score(ranked, i: int) -> str:
    """Teammate i's total, marked with = when a neighbour shows the same."""
    shown = f"{ranked[i][1]:.2f}"
    tied = any(
        0 <= j < len(ranked) and f"{ranked[j][1]:.2f}" == shown for j in (i - 1, i + 1)
    )
    return f"={shown}" if tied else shown


def print_table(base: str, result) -> None:
    pr_files, pr_domains, ranked = result
    print(f"{len(pr_files)} changed files vs {base}")
    print(f"domains: {', '.join(sorted(pr_domains)) or 'none'}\n")
    if no_area(ranked):
        print(f"{NO_AREA}\n")
    print("least familiar first (= marks a tie):")
    print(f"{'total':>7}  {'area':>7}  {'domain':>7}  {'last in area':<12}  teammate")
    for i, (e, t, a, d, seen) in enumerate(ranked):
        when = time.strftime("%Y-%m-%d", time.localtime(seen)) if seen else "never"
        print(f"{score(ranked, i):>7}  {a:>7.2f}  {d:>7.2f}  {when:<12}  {who(e)} <{e}>")


def summary(ranked, top: int) -> str:
    line = ", ".join(
        f"{who(e)} {score(ranked, i)}" for i, (e, *_) in enumerate(ranked[:top])
    ) or "nobody left"
    return f"{line}  ({NO_AREA})" if no_area(ranked) else line


def request_review(number: int, ranked) -> None:
    """Ask the top-ranked teammate with a GitHub login to review the PR."""
    for e, *_ in ranked:
        if gh_login := github_login(e):
            subprocess.run(
                ["gh", "pr", "edit", str(number), "--add-reviewer", gh_login],
                check=True, capture_output=True,
            )
            print(f"    requested a review from @{gh_login}")
            return
    print("    nobody ranked has a GitHub login to request")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("prs", nargs="*", type=int, metavar="PR",
                        help="PR numbers, each read against its own base")
    parser.add_argument("--mine", action="store_true",
                        help="my open, ready PRs that have no assignee")
    parser.add_argument("--base", default="origin/main",
                        help="without PRs: ref HEAD merges into (default: origin/main)")
    parser.add_argument("--top", type=int, default=3,
                        help="teammates to show per PR (default: 3)")
    parser.add_argument("--request", action="store_true",
                        help="with PRs: request a review from each PR's top "
                             "teammate who has a GitHub login")
    parser.add_argument("--verbose", action="store_true",
                        help="the full ranking per PR, with scores and emails")
    parser.add_argument("--history-days", type=int, default=365,
                        help="how far back familiarity counts (default: 365)")
    parser.add_argument("--active-days", type=int, default=90,
                        help="a teammate is anyone who committed in this many days (default: 90)")
    parser.add_argument("--half-life", type=float, default=120,
                        help="days for a commit's weight to halve (default: 120)")
    parser.add_argument("--domain-weight", type=float, default=0.1,
                        help="how much domain counts against area in the ranking (default: 0.1)")
    parser.add_argument("--exclude", action="append", default=[],
                        help="name, email or GitHub login to leave out (repeatable), "
                             f"on top of {EXCLUDE_FILE}; you are always left out")
    parser.add_argument("--ignore", action="append", default=[], metavar="GLOB",
                        help="file-name glob to ignore, e.g. '*.snap' (repeatable)")
    parser.add_argument("--no-default-ignores", action="store_true",
                        help="count docs, lock files and generated files: "
                             + " ".join(DEFAULT_IGNORES))
    args = parser.parse_args()

    global REPO_ROOT
    REPO_ROOT = git("rev-parse", "--show-toplevel").strip()
    ignores = args.ignore + ([] if args.no_default_ignores else DEFAULT_IGNORES)
    me = git("config", "user.email").strip().lower()
    excluded = {me, *(e.lower() for e in saved_excludes() + args.exclude)}

    if args.request and not (args.prs or args.mine):
        parser.error("--request needs PR numbers or --mine")
    if not (args.prs or args.mine):
        result = rank(args, args.base, None, ignores, excluded)
        if result is None:
            raise SystemExit(f"No changes between {args.base} and HEAD "
                             "once ignored files are left out.")
        if args.verbose:
            print_table(args.base, result)
        else:
            print(summary(result[2], args.top))
        return

    prs = pull_requests(args.prs, args.mine)
    if not prs:
        raise SystemExit("No matching PRs.")
    git("fetch", "--quiet", "origin")
    for pr in prs:
        base, head = f"origin/{pr['baseRefName']}", f"origin/{pr['headRefName']}"
        result = rank(args, base, head, ignores, excluded)
        if args.verbose:
            print(f"===== #{pr['number']} {pr['title']}\n{head} vs {base}")
            print_table(base, result) if result else print("no counted changes")
            print()
        else:
            ranked = summary(result[2], args.top) if result else "no counted changes"
            print(f"#{pr['number']}  {ranked}")
        if args.request and result:
            request_review(pr["number"], result[2])


if __name__ == "__main__":
    main()
