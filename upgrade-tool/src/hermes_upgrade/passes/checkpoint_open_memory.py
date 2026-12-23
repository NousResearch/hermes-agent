"""The checkpoint store's first open: archive pre-v2 children, refresh the shared excludes.

Trigger: ``_init_store`` runs on every automatic snapshot of a file-mutating turn
(v2026.8.3:tools/checkpoint_manager.py:421-436,1000-1004; v1.0.2:agent/checkpoints/manager.py:580-598,
1039-1067,1552-1559). Coordinator ruling C1 (2026-12-16, owner premise Q6: the Desktop starts after
every upgrade): the conversion runs only where the automatic path a Desktop start reaches would run
with the stored configuration. A Desktop-created agent enables checkpoints from
``HERMES_TUI_CHECKPOINTS`` alone through 0.21.5 (v2026.9.24:tui_gateway/server.py:2471; the Desktop
never sets it, so nothing is converted at those targets) and from 0.21.6 from the home's
``checkpoints`` section, the legacy bool form included, default disabled
(v0.21.6:tui_gateway/checkpoints.py:17-43, identical through v1.0.2; v1.0.2:hermes_cli/
config_defaults.py:486-487). ``/rollback`` also reaches ``_take`` (v1.0.2 manager.py:1406): a user
action, not a start. Unknown configuration never authorises a write.

Classification (PASS-BRIEF (c)) under that gate: both conversions write a new representation of what
is stored (the archived pre-v2 layout; the store's ``info/exclude`` at the release's list) from stored
data, release constants and the clock only, so they are done eagerly. Not done: ``git init`` of a
missing store and its directories (a Git program and the caller's working directory, never
fabricated), so a missing ``store/`` stays missing and the archive of a later start finds nothing
left to move.

The release catches a failed archive mkdir, each failed child move and a failed excludes write and
goes on: each operation is made only where the original operation would succeed
(``HomeView.permits``).

Readers at the target and at 1.0.2: ``_migrate_legacy_store`` skips ``legacy-*`` and the store; the
retention sweep accepts archives (v1.0.2:agent/checkpoints/manager.py:535-578; maintenance.py:590);
git reads ``info/exclude`` of the store.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import PurePath

from ruamel.yaml import YAMLError

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.engine.versions import index_of
from hermes_upgrade.lib import effective_config, envfile, yamlio
from hermes_upgrade.passes.api import Member, PassState
from hermes_upgrade.passes.machine import Machine

BASE = "checkpoints"
STORE = f"{BASE}/store"
EXCLUDE = f"{STORE}/info/exclude"
H16 = "H16"
EXCLUDES = "checkpoints-refresh-excludes"


@dataclass(frozen=True, slots=True)
class Work:
    home: HomeView
    enabled: bool = True


State = PassState[None]


# Copied from hermes-agent v2026.8.3 tools/checkpoint_manager.py:75-80,1371; changes: one set.
# Unchanged through v1.0.2:agent/checkpoints/manager.py:82-90.
RESERVED = frozenset({"store", ".last_prune"})
LEGACY_PREFIX = "legacy-"


# Original: the member is the home's checkpoint base.
def members(ctx: StepContext) -> Iterator[Member]:
    yield Member(ctx.home, BASE)


# Original: one instant per member: the tagged code stamps the archive name once per call.
def invocation(ctx: StepContext, member: Member, machine: Machine) -> datetime:
    return machine.now()


# Copied from hermes-agent v0.21.6 tui_gateway/checkpoints.py:17-43; changes: the home's cold
# configuration from the shared reader; the Desktop never sets HERMES_TUI_CHECKPOINTS (launch
# override, stock absent); before 0.21.6 that variable alone decides (v2026.9.24:tui_gateway/
# server.py:2471), so a Desktop start never enables; unknown is None.
def enabled(target: str, home: HomeView, machine: Machine) -> bool | None:
    if index_of(target) < index_of("0.21.6"):
        return False
    try:
        kinds = ("empty", "comments", "mapping")
        if home.exists("config.yaml") and yamlio.load(home.read_text("config.yaml")).kind not in kinds:
            return None
        config = effective_config.read_home(target, home, machine)
    except OSError, YAMLError, ValueError, TypeError:
        return None
    if config is effective_config.NOT_REPRODUCIBLE:
        return None
    section = effective_config.lookup(config, "checkpoints")
    if section is envfile.UNRESOLVED:
        return None
    if isinstance(section, bool):
        return section
    if not isinstance(section, dict):
        return False
    value = section.get("enabled", False)
    return None if value is envfile.UNRESOLVED else bool(value)


# Original: no staged object; the overlay is written directly. The gate is read per open.
@contextmanager
def open_work(ctx: StepContext, member: Member, write: bool, machine: Machine) -> Iterator[tuple[Work, None]]:
    yield Work(member.home, enabled(ctx.target, member.home, machine) is True), None


# Copied from hermes-agent v2026.8.3 tools/checkpoint_manager.py:389-400; changes: names only.
# v2026.9.14:tools/checkpoint_manager.py:387-390 and v1.0.2:agent/checkpoints/manager.py:549-553 select
# the same children.
def eligible(home: HomeView) -> list[str]:
    """Direct children the archive moves; empty unless the store is absent (``store.exists()``)."""
    if not home.is_dir(BASE) or home.exists(STORE):
        return []
    names = (child.rsplit("/", 1)[-1] for child in home.iterdir(BASE))
    return [n for n in names if n not in RESERVED and not n.startswith(LEGACY_PREFIX)]


# Copied from hermes-agent v2026.8.3 tools/checkpoint_manager.py:401-405; changes: the machine's clock
# in its local zone replaces time.strftime (the C library's local time).
def archive_name(state: State) -> str:
    instant = state.invocation if isinstance(state.invocation, datetime) else state.machine.now()
    return f"{BASE}/{LEGACY_PREFIX}{instant.astimezone(state.machine.local_zone).strftime('%Y%m%d-%H%M%S')}"


@dataclass(slots=True)
class Archive:
    path: str
    mkdir: bool = False
    moves: list[str] = field(default_factory=list)
    unsafe: list[str] = field(default_factory=list)


# Copied from hermes-agent v1.0.2 agent/checkpoints/manager.py:548-570 (same selection and moves at
# v2026.8.3 tools/checkpoint_manager.py:389-418); changes: a decision only. The archive is made with
# ``mkdir(parents=True, exist_ok=True)``: an existing directory of that name is used, anything else
# there (or a mkdir that is not allowed) ends the archive with nothing moved, as the release logs and
# returns. Each child moves unless its move is not allowed (caught, logged); a child whose
# destination name already exists in the archive (shutil.move would nest into or overwrite it) or
# that lies on another filesystem (shutil.move would copy then delete) is left and reported (H16).
def plan_archive(work: Work, state: State) -> Archive | None:
    home = work.home
    if not work.enabled:
        return None
    names = eligible(home)
    if not names:
        return None
    result = Archive(archive_name(state))
    followed = home.info(result.path)
    if followed is not None:
        if followed.kind != "dir":
            return None  # FileExistsError: logged, nothing moved
    elif home.info(result.path, follow_symlinks=False) is not None:
        return None  # a dangling link: FileExistsError, logged
    elif home.permits("create", result.path) is True:
        result.mkdir = True
    else:
        return None  # OSError: logged, nothing moved
    anchor = followed if followed is not None else home.info(BASE)
    for name in names:
        source, dest = f"{BASE}/{name}", f"{result.path}/{name}"
        if home.info(dest, follow_symlinks=False) is not None:
            result.unsafe.append(name)
            continue
        child = home.info(source, follow_symlinks=False)
        if child is None or anchor is None or child.dev != anchor.dev:
            result.unsafe.append(name)
            continue
        if home.permits("move", source, dest) is not True:
            continue  # OSError: logged, the child stays
        result.moves.append(name)
    return result


# Original: true when the archive would write or has a child to report.
def archive_pending(work: Work, state: State) -> bool:
    result = plan_archive(work, state)
    return result is not None and bool(result.mkdir or result.moves or result.unsafe)


# Original: performs the archive in the release's order; unsafe children are reported (H16).
def archive(work: Work, state: State) -> None:
    result = plan_archive(work, state)
    if result is None:
        return
    home = work.home
    if result.mkdir:
        home.mkdir(result.path, mode=state.machine.created_mode(0o777))
    for name in result.moves:
        home.move(f"{BASE}/{name}", f"{result.path}/{name}")
    if result.unsafe:
        listed = ", ".join(f"{BASE}/{name}" for name in result.unsafe)
        state.hold(H16, f"{listed} not archived into {result.path} (the name is taken there or it is on "
                        "another filesystem); left in place.")


# Original: where a dangling link leads: the home-relative target when it lies inside the home, else
# None (outside, a loop, a reserved name).
def through(home: HomeView, rel: str) -> str | None:
    try:
        target, base = PurePath(home.location(rel)), PurePath(home.location(""))
    except OSError, ValueError:
        return None
    if not target.is_relative_to(base) or target == base:
        return None
    return target.relative_to(base).as_posix()
