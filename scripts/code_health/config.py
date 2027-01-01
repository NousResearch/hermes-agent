"""Targets, file scope and the rule table: the one place a rule's id, scope and fix text live.

A rule's ``fix`` is the text the agent reads at the moment it trips the rule, so it names the
repo-specific remedy rather than restating the rule.
"""

from __future__ import annotations

from dataclasses import dataclass
from fnmatch import fnmatch

from hermes_agent.compat.paths import current_path, original_path

# Master switch, honoured everywhere the ratchet runs (CI, `scripts/check`, the git hooks). It is
# read from main, never from the branch under test, so a PR cannot relax its own check: CI reads
# the merge commit's first parent; local runs read `origin/main` (falling back to the merge-base).
# A flip reaches an open PR on its next CI run (a re-run reuses the old merge commit). "blocking": findings fail;
# "advisory": findings print, the run passes; "off": the ratchet is skipped. Flip it with a
# one-line commit to main; a single rule can instead be demoted with ``blocking=False`` below.
ENFORCEMENT = "blocking"

# Per-unit targets. A unit already over its target keeps its own current value as its cap
# (measured on the base revision) and may only go down; new units must meet the target.
TARGETS = {
    "CC": 20,  # cyclomatic complexity per function (ruff C901 numbers for Python)
    "FUNC_LINES": 300,
    "NESTING": 6,  # nested control-flow blocks inside one function
    "FILE_LINES": 2000,
}

# Packages held to tighter targets than the rest of the tree: directory -> targets for every Python file
# under it. The ratchet is unchanged: a unit already over its strict target keeps its base value as its cap,
# and code moved in from elsewhere keeps the cap it had.
STRICT_TARGETS: dict[str, dict[str, int]] = {
    "agent/compaction": {"CC": 10, "FUNC_LINES": 80, "NESTING": 4, "FILE_LINES": 500},
}

METRIC_FIX = {
    "CC": "split it: extract phases into a topic module (in the `<stem>/` folder, see"
    " FILE_LINES), or replace a branch ladder with a dict/table -> handler",
    "FUNC_LINES": "extract phases into named helpers or a topic module in the `<stem>/` folder",
    "NESTING": "return early, or extract the inner block into a helper",
    "FILE_LINES": "offset the growth in the same PR: turn `<stem>.py` into a `<stem>/` package and"
    " move an existing function or class into a topic module there (moved code keeps its cap)."
    " A root or `acp_adapter/` module's new package joins pyproject's `packages.find` include, or"
    " the wheel drops it. A test file splits into `tests/<area>/<stem>/test_<topic>.py` files"
    " (with `__init__.py`). Flat siblings, tools and facades: root AGENTS.md § Packages and"
    " Python shape",
    "MEASURE": "the file must parse and measure (a file that cannot be measured cannot be"
    " judged); fix the syntax, or report the measurer bug",
}

PY_EXCLUDE = ("apps/docs/*", "*/node_modules/*", "node_modules/*")
TS_EXCLUDE = PY_EXCLUDE + ("*.d.ts", "*/dist/*", "*/build/*", "*/generated/*", "*.generated.ts")
TESTS = ("tests/*", "*/tests/*", "tests-js/*", "*/conftest.py")
# One-shot processes that serve a single profile (CI/release scripts, skill scripts run as a
# child with a scoped env, installers): the profile-scope rules don't apply to them.
SINGLE_PROFILE = TESTS + ("scripts/*", "skills/*", "optional-skills/*", "evals/*", "setup.py")


@dataclass(frozen=True)
class Rule:
    id: str
    title: str
    fix: str
    source: str  # "ruff" | "ast" | "regex"
    exclude: tuple[str, ...] = TESTS
    blocking: bool = True
    include: tuple[str, ...] = ()  # when set, the rule applies only to these paths
    pattern_id: str = ""  # regex rules: id in scripts/ci/profile_scope_patterns.json


# Heuristic rules print as warnings until a frozen replay (`python -m scripts.code_health.replay`)
# shows most of their hits on merged PRs are real problems; flip a rule to blocking with that
# evidence in the PR. Reviewers' samples put these between ~12% and ~60% precision.
WARN_UNTIL_REPLAYED = False

RULES: tuple[Rule, ...] = (
    # Swallowed exceptions: the top statically-catchable bug cause in the fix sample.
    Rule("S110", "try/except/pass", "log it or narrow the except; a silent pass hides the"
         " failure the next bug report is about", "ruff"),
    # ruff (pinned, --ignore-noqa) passes a handler that re-raises or logs the traceback; a
    # message-only log such as `logger.warning("...: %s", e)` still counts as swallowed.
    Rule("BLE001", "blind `except Exception`", "catch the exceptions this code can actually"
         " raise; a deliberate catch-all boundary must re-raise or log the traceback"
         " (`logger.exception(...)` or `exc_info=True`; `logger.warning(..., e)` is not enough)."
         " `# noqa` is ignored here: waive with `# health: allow BLE001 -- <why>`", "ruff"),
    Rule("E722", "bare `except:`", "catch a named exception (bare except also swallows"
         " KeyboardInterrupt/SystemExit)", "ruff"),
    # Correctness basics.
    # tui_gateway method modules get the server's names injected (`bind_module(globals(), ...)`).
    Rule("F821", "undefined name", "import or define it", "ruff", exclude=("tui_gateway/*",)),
    Rule("F823", "local used before assignment", "assign before use or declare global",
         "ruff", exclude=()),
    Rule("F811", "redefinition of unused name", "remove the shadowed definition", "ruff",
         exclude=()),
    Rule("F841", "unused local variable", "delete it or use it", "ruff", exclude=()),
    Rule("RUF006", "dangling asyncio task", "keep a reference to the task (it can be garbage"
         " collected mid-run) and handle its exception", "ruff"),
    # Hangs.
    Rule("ASYNC230", "blocking open() in async def", "`await asyncio.to_thread(...)`", "ruff"),
    Rule("ASYNC240", "blocking path call in async def", "`await asyncio.to_thread(...)`",
         "ruff"),
    Rule("S113", "HTTP request without timeout", "pass `timeout=`", "ruff"),
    Rule("HX006", "subprocess/urlopen without timeout", "pass `timeout=`; an asyncio"
         " `proc.communicate()` goes inside `asyncio.wait_for(..., timeout=...)` (a child or"
         " socket that never answers hangs forever); after `proc.kill()` reap with `proc.wait()`,"
         " never a bare `communicate()` (it blocks while a grandchild holds the pipe)", "ast"),
    Rule("HX007", "sync config I/O inside async def", "`await asyncio.to_thread(load_config)`"
         " or read it before entering the event loop", "ast"),
    Rule("HX008", "asyncio.get_event_loop()", "`asyncio.get_running_loop()` inside a"
         " coroutine; `asyncio.run()` at an entry point", "ast"),
    Rule("HX009", "isinstance(r, Exception) on gather results", "check `BaseException`:"
         " `gather(return_exceptions=True)` also returns CancelledError", "ast"),
    # Profile scope (one process serves many profiles).
    Rule("HX001", "hardcoded Hermes home", "`get_hermes_home()` for paths,"
         " `display_hermes_home()` for user-facing text (`hermes_constants`); a path that"
         " deliberately lives under the user's home, not the profile (e.g. the profiles root),"
         " takes `# health: allow HX001 -- <why>`", "ast",
         blocking=WARN_UNTIL_REPLAYED,
         exclude=SINGLE_PROFILE + ("hermes_constants.py",)),
    Rule("HX002", "new HERMES_* environment variable", "behavioural settings go in"
         " config.yaml, secrets through the secret scope; `.env` is for credentials only",
         "ast", exclude=SINGLE_PROFILE),
    Rule("HX004", "UnscopedSecretError falls back to os.getenv", "bind the owning profile's"
         " secret scope at the spawn site; never read the launch profile's environment",
         "ast", exclude=SINGLE_PROFILE),
    Rule("HX005", "home/config/env captured at import time", "resolve it at call time"
         " (`get_hermes_home()`, `load_config()`) or key the slot by `hermes_home_key()`;"
         " module constants hold the launch profile's value", "ast",
         exclude=SINGLE_PROFILE),
    Rule("HX012", "raw threading.Thread", "`spawn_context_thread(...)` so the thread keeps"
         " the caller's profile scope (ContextVars do not cross a bare Thread)", "ast",
         blocking=WARN_UNTIL_REPLAYED,
         exclude=SINGLE_PROFILE),
    Rule("PS-P05", "child env built from os.environ", "`served_profile_child_env()`; the"
         " child otherwise inherits the launch profile's home and secrets", "regex",
         exclude=SINGLE_PROFILE, blocking=WARN_UNTIL_REPLAYED, pattern_id="P05"),
    Rule("PS-P06", "raw platform credential getenv", "read it through the profile's secret"
         " scope (`get_secret`)", "regex", exclude=SINGLE_PROFILE,
         blocking=WARN_UNTIL_REPLAYED, pattern_id="P06"),
    Rule("HX016", "legacy profile setter", "bind a scope:"
         " `agent.runtime_scope.bind_profile_scope(home)` moves home, secrets and terminal policy"
         " together (`bind_turn(session_id, turn_id, fence)` inside it for a turn); `bind_state(scope, ...)` for a host"
         " that binds less on purpose. A raw `set_hermes_home_override` / `set_secret_scope` /"
         " `set_terminal_scope` / `install_profile_terminal_scope` call blocks only when it is new: an"
         " existing call stays until someone migrates it", "ast",
         exclude=SINGLE_PROFILE + ("agent/runtime_scope.py", "hermes_constants.py",
                                   "agent/secret_scope.py", "tools/terminal_scope.py")),
    # Process identity.
    Rule("HX003", "process identity from argv substrings", "use"
         " `gateway.status.looks_like_gateway_command_line` /"
         " `hermes_cli.update_cmd._hermes_holder_subcommand` and match full cmdlines", "ast",
         blocking=WARN_UNTIL_REPLAYED),
    # Config truthiness.
    Rule("HX010", "bool() of a config/env string", "`bool(\"false\")` is True. Is it set?"
         " `os.getenv(\"X\") is not None` (or `!= \"\"` to treat empty as unset). A boolean"
         " flag? `is_truthy_value(...)`, which is False for any non-flag string such as a key",
         "ast", blocking=WARN_UNTIL_REPLAYED),
    # Structure.
    # An import inside a function hides a dependency, usually one a module-level cycle forced.
    # Scoped to tools/ while its rework removes those cycles.
    Rule("PLC0415", "import inside a function", "import it at module top. When that makes a cycle,"
         " the cycle is the bug: move the names both modules need down into a module both import."
         " A deliberate lazy import (an optional extra, a measured startup cost) takes"
         " `# health: allow PLC0415 -- <why>`", "ruff", include=("tools/*",)),
    Rule("HX011", "if/elif ladder on one name", "use a dict/table -> handler (`_SLASH_DISPATCH`"
         " is the shape)", "ast", exclude=()),
    # Session store: an fd the lock-safety registry cannot see (closing any raw fd on the file
    # cancels the process's POSIX locks on it; see `_HEADER_PROBE_FDS` in hermes_state_dbfile.py).
    Rule("HX015", "untracked sqlite3.connect on state.db", "open it with"
         " `hermes_cli.sqlite_safe_read.connect_tracked(..., tracking_path=<the db path>)`"
         " so `has_live_connection()` / `offline_file_access()` see the fd; a deliberately offline"
         " file (snapshot, scratch copy, quarantined file) takes `# health: allow HX015 -- <why>`",
         "ast", blocking=WARN_UNTIL_REPLAYED, exclude=TESTS + ("evals/*",)),
    # Tests: a fixed delay is a race against the runner's load (the usual flake).
    Rule("HX013", "wall-clock sleep in a test", "wait for the condition, not the clock: an"
         " Event the code under test sets (`threading.Event` / `asyncio.Event`, `.wait(timeout=)`),"
         " or poll with `tests.waiting.wait_until(predicate, timeout=...)` (`async_wait_until` in a"
         " coroutine; a poll loop's interval under a deadline or a `range(n)` bound passes); a stand-in that must hang"
         " blocks on an Event the test sets at teardown."
         " `sleep(0)` to yield is fine. A delay that IS the behaviour under test takes"
         " `# health: allow HX013 -- <why>`", "ast", include=TESTS, exclude=()),
    Rule("HX014", "private API-error predicate", "use `classify_api_error` (`agent.auxiliary_error_policy`"
         " on the aux path); add the phrasing to its pattern tables", "ast",
         include=("agent/auxiliary*.py", "agent/context_compressor*.py", "agent/turn_*.py",
                  "agent/compaction/context_compressor*.py", "agent/compaction/turn_*.py",
                  "agent/conversation_loop.py", "agent/chat_completion_helpers.py",
                  "agent/retry_utils.py", "agent/codex_persistent_turn.py")),
    # Logs reach `hermes debug share` and bug reports: user content and identities stay out of INFO+.
    Rule("HX017", "user content or identity logged at INFO+", "log the metadata, not the value:"
         " `len(text)`, an id or a short hash (`gateway.platforms.helpers.hash_for_log`), or a"
         " redacted form (`redact_phone`); the verbatim value goes to `logger.debug`. A content-named"
         " value that holds no user data (a config string) takes `# health: allow HX017 -- <why>`",
         "ast", include=("gateway/*", "plugins/platforms/*")),
    # utils is importable from every package only while it pulls none of the product in.
    Rule("HX018", "utils reaches product code", "`utils/` imports only the standard library,"
         " third-party packages, other `utils` modules, `hermes_constants`, `hermes_platform` and"
         " `hermes_yaml`, and never looks a module up in `sys.modules`: pass the value in"
         " as an argument, or keep the helper in the package that owns the knowledge. A real"
         " exception takes `# health: allow HX018 -- <why>`; see utils/AGENTS.md", "ast",
         include=("utils/*",)),
    # Decision-owner and explicit-time ratchets (W6).
    Rule("HX019", "wall-clock duration comparison", "use `hermes_time.deadline_clock()` (or"
         " `time.monotonic()`) for elapsed durations and deadlines; `time.time()` jumps on"
         " NTP/clock steps. A deliberate wall-clock check takes `# health: allow HX019 -- <why>`",
         "ast", exclude=TESTS),
    Rule("HX020", "ambient clock read beside injected time", "use the injected `now` / `clock`"
         " parameter instead of reading an ambient clock directly", "ast", exclude=TESTS),
    Rule("HX021", "foreign deadline field compared against clock", "ask the module that arms"
         " that deadline field (e.g. `agent.fallback_cooldown.is_rate_limit_cooldown_active`)"
         " instead of comparing its private field against a clock", "ast", exclude=TESTS),
    Rule("HX022", "frozen compaction fact built outside its owner", "build frozen compaction"
         " facts through their owning module/builder instead of constructing them in a consumer",
         "ast", exclude=TESTS),
    Rule("HX023", "usage projection rebuilt outside its owner", "project from"
         " `agent.compaction.facts.usage_fields()` instead of rebuilding its key shape by hand",
         "ast", exclude=TESTS),
    Rule("HX024", "owned execution/session ID prefix spelled outside its owner", "use the"
         " builder/parser in `persistence/workers/vocabulary.py` instead of hand-coding"
         " `'admission-worker:'` or `'/child:'`", "ast", exclude=TESTS + ("scripts/code_health/*",)),
)

RULES_BY_ID = {rule.id: rule for rule in RULES}
RUFF_CODES = tuple(rule.id for rule in RULES if rule.source == "ruff")
ALLOW_SYNTAX = "# health: allow <RULE> -- <why>"


def _matches(path: str, globs: tuple[str, ...]) -> bool:
    path = original_path(path)
    return any(fnmatch(path, glob) for glob in globs)


def strict_package(path: str) -> str | None:
    """The ``STRICT_TARGETS`` package that holds ``path``, or None when the repo-wide targets apply.

    Judged by where the file lives now, not by ``_matches``: most of ``agent/compaction/`` was moved there, and
    ``original_path`` would name those files by the flat ``agent/`` path they had before."""
    if in_scope(path) != "py":
        return None
    return next((package for package in STRICT_TARGETS if path.startswith(current_path(package) + "/")), None)


def targets_for(path: str) -> dict[str, int]:
    """The per-unit targets that judge ``path``."""
    package = strict_package(path)
    return TARGETS if package is None else STRICT_TARGETS[package]


def rule_applies(rule: Rule, path: str) -> bool:
    if rule.include and not _matches(path, rule.include):
        return False
    return not _matches(path, rule.exclude)


def rule_applies_after_a_move(rule: Rule, path: str) -> bool:
    """Whether a base file's hits of ``rule`` are counted: its ``include`` scope aside, because code that moves
    from outside that scope into it keeps the violations it had. A hit counts only for the head unit the
    comparison pairs it with, so a file that stays where it is is judged by ``rule_applies`` alone."""
    return not _matches(path, rule.exclude)


def in_scope(path: str) -> str | None:
    """Language of a tracked path the engine measures, or None."""
    if path.endswith(".py"):
        return None if _matches(path, PY_EXCLUDE) else "py"
    if path.endswith((".ts", ".tsx", ".mts", ".cts")):
        return None if _matches(path, TS_EXCLUDE) else "ts"
    return None
