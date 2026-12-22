from io import StringIO
from pathlib import PurePath, PurePosixPath

from hermes_upgrade.engine.api import HomeView
from hermes_upgrade.lib.writers import since
from hermes_upgrade.passes.skills_stock_memory import State

from .cleanup import apply, candidates

ROUTINE = "skills-clean-bundled-provenance"
SINCE = "0.21.6"


# v0.21.6 agent/skill_utils.py:23-51; add DIST_SWAP_DIR from v0.22.7.
_EXCLUDED = frozenset(
    [
        ".git",
        ".github",
        ".hub",
        ".archive",
        ".curator_backups",
        ".locks",
        ".venv",
        "venv",
        "node_modules",
        "site-packages",
        "__pycache__",
        ".tox",
        ".nox",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
    ]
)
_SUPPORT = {"references", "templates", "assets", "scripts"}


# Copied from hermes-agent v0.21.6 tools/skill_usage.py:246-257; changes: bounded overlay read.
def _name(home: HomeView, path: str) -> str:
    fallback = PurePosixPath(path).parent.name
    try:
        raw = home.read_prefix(path, 16003)
    except OSError:
        return fallback
    text = StringIO(raw.decode("utf-8-sig", "replace"), newline=None).read(4000)
    inside = False
    for line in text.split("\n"):
        line = line.strip()
        if line == "---":
            if inside:
                break
            inside = True
        elif inside and line.startswith("name:"):
            value = line.partition(":")[2].strip().strip("\"'")
            if value:
                return value
    return fallback


# v1.0.2 tools/skills_sync.py:90-100 scans absolute paths. Only probe support parents in the home.
# Copied from hermes-agent v1.0.2 agent/skill_utils.py:38-56; changes: overlay parents, era exclusions.
def _active(state: State, path: str) -> bool:
    parts = PurePath(state.home.location()).parts + PurePosixPath(path).parts
    if _EXCLUDED.intersection(parts) or (since(state.target, "0.22.7") and ".hermes-dist" in parts):
        return False
    return not any(
        parent.name in _SUPPORT and state.home.exists(str(parent.parent / "SKILL.md"))
        for parent in PurePosixPath(path).parents
    )


# Copied from hermes-agent v0.21.6 tools/skills_sync.py:438-444; changes: overlay enumeration, return set.
def _cleaned(work: dict[str, str], state: State) -> set[str]:
    removed = candidates(work, state)
    if removed:
        home = state.home
        pattern = "skills/**/SKILL.md"
        if state.machine.family == "win32":
            pattern = "skills/**/[sS][kK][iI][lL][lL].[mM][dD]"
        for md in home.glob(pattern):
            if _active(state, md):
                removed.discard(_name(home, md))
        archive = "skills/.archive"
        if home.is_dir(archive):
            removed.difference_update(PurePosixPath(p).name for p in home.iterdir(archive) if home.is_dir(p))
    return removed


# A ValueError is a native entry name the engine's portable path policy cannot address (e.g. a POSIX
# backslash): its skill name is unknowable, so it may retain any candidate; the manifest is kept whole
# and reported (SK06).
# Original: a failed enumeration must reach the action for scoped reporting.
def pending(work: dict[str, str], state: State) -> bool:
    try:
        return bool(state.extra.error or _cleaned(work, state))
    except OSError, ValueError:
        return True


# Copied from hermes-agent v0.21.6 tools/skills_sync.py:438-450; changes: scope errors, save separately.
def run(work: dict[str, str], state: State) -> None:
    try:
        cleaned = _cleaned(work, state)
    except OSError:
        state.stop("H06", f"{state.key}: Cannot enumerate active or archived skills.")
    except ValueError:
        state.stop("H06", f"{state.key}: A skill entry name the tool cannot address may keep any entry.")
    apply(work, state, cleaned)
