"""Desktop plugin-root discovery: lift ``profiles/<name>/desktop-plugins/<id>`` into the app root.

Every Desktop start resolves the standalone desktop-plugin root ``<HERMES_HOME>/desktop-plugins``: it
creates it (``ensureDir``, best effort), then moves each profile-scoped plugin folder up and removes
emptied profile roots (v2026.9.11:apps/desktop/electron/fs-ipc.ts:102-108; desktop-plugins-root.ts:
70-136; v0.23.4 and v1.0.2 desktop-plugins-root.ts:100-214, the lift identical). The start reaches it
through bundled-plugin discovery (v2026.9.11:apps/desktop/src/app/contrib/controller.tsx:412 ->
src/contrib/plugins.ts:83 -> src/contrib/runtime-loader.ts:248-251,443-455 -> electron/fs-ipc.ts:
102-105; v1.0.2 controller.tsx:517, plugins.ts:90, runtime-loader.ts:591-595,940,1112,1184, fs-ipc.ts:
150-153). Classification: the root directory is a START effect (PASS-BRIEF (a); the owner's premise of
2026-12-16: the Desktop starts after every upgrade), so it is created even with nothing to move; the
move depends only on the stored folders (PASS-BRIEF (c)), so it is done eagerly. The installation root
is the Desktop's home; the app root is used only where it resolves inside the installation
(home-layout.md#desktop-lift-profile-plugins). Readers at the target and at 1.0.2 load desktop plugins
only from the app root.

The release catches every failed rename and rmdir and goes on, and its rmdir refuses any directory
that still has an entry: each operation is made only where the original operation would succeed
(``HomeView.permits``), and an emptied profile root is removed with ``HomeView.rmdir``.

Not done (left to the Desktop, home-layout.md §6): the copied desktop halves of unified agent
packages with their markers, and any external client state. Where two profiles hold the same plugin
id and the root has none, the winner is the first directory the OS lists: unknowable, so neither
moves and the conflict is reported (D11) once per invocation, even when nothing else is written.

From 0.23.4 a profile whose home a sandbox can write is skipped: launched by a plugin (the Desktop's
own connection configuration outside the home: the declared Machine fact
``external_client('desktop-launched.<profile>')``, stock absent, MACHINE-FACTS.md
``external_client_state``) or marked by core in ``profiles_run_elsewhere/``
(v0.23.4:apps/desktop/electron/launched-profile-host.ts:62-64,213-215; profile-runs-elsewhere.ts:13-78).
"""

import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import PurePath

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import Member, PassState
from hermes_upgrade.passes.machine import Machine

ROOT = "desktop-plugins"
D11 = "D11"


@dataclass(frozen=True, slots=True)
class Work:
    home: HomeView
    held: frozenset[str]
    machine: Machine | None = None


@dataclass(slots=True)
class Plan:
    mkdir_root: bool = False
    moves: list[tuple[str, str]] = field(default_factory=list)
    removals: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)


State = PassState[None]


# Original: the root home's app root is the member; profiles are read through the root view.
def members(ctx: StepContext) -> Iterator[Member]:
    yield Member(ctx.home, ROOT)


# Original: the profile roots this lift may change, as outputs the framework checks (held homes are
# left by the plan itself, as StepContext.held asks of a step that works across homes).
def writes(ctx: StepContext, member: Member) -> Iterator[Member]:
    for view in ctx.homes:
        if view.profile is not None and view.id not in ctx.held and member.home.exists(
            f"profiles/{view.profile}/{ROOT}"
        ):
            yield Member(view, ROOT)


# Original: one set per invocation: the D11 conflicts already reported (a report, not a write).
def invocation(ctx: StepContext, member: Member, machine: Machine) -> set[str]:
    return set()


# Original: no staged object; the overlay is written directly.
@contextmanager
def open_work(ctx: StepContext, member: Member, write: bool, machine: Machine) -> Iterator[tuple[Work, None]]:
    yield Work(member.home, frozenset(ctx.held), machine), None


# Copied from hermes-agent v2026.9.11 apps/desktop/electron/desktop-plugins-root.ts:81-89; changes:
# Python; a Dirent is a directory only when the entry itself is one (links are not followed).
def list_dirs(home: HomeView, rel: str) -> list[str]:
    try:
        children = list(home.iterdir(rel)) if home.is_dir(rel) else []
    except OSError, ValueError:
        return []
    names = []
    for child in children:
        info = home.info(child, follow_symlinks=False)
        if info is not None and info.kind == "dir":
            names.append(child.rsplit("/", 1)[-1])
    return names


# Copied from hermes-agent v0.23.4 apps/desktop/electron/profile-runs-elsewhere.ts:13-78; changes:
# Python; marks are evaluated once for the whole lift.
PROFILE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
RUN_ELSEWHERE = "profiles_run_elsewhere"


# Copied from hermes-agent v0.23.4 apps/desktop/electron/profile-runs-elsewhere.ts:26-40; changes:
# readdirSync's outcome from the overlay: missing or denied marks nothing, anything else (a file in
# the folder's place, a link loop, an I/O error) marks every profile (None).
def _marked(home: HomeView) -> set[str] | None:
    try:
        info = home.info(RUN_ELSEWHERE)
        if info is None:
            return set()  # ENOENT, a dangling link included
        if info.kind != "dir":
            return None  # ENOTDIR
        names = [c.rsplit("/", 1)[-1] for c in home.iterdir(RUN_ELSEWHERE)]
        return {name[: -len(".json")] for name in names if name.endswith(".json")}
    except PermissionError:
        return set()  # EACCES / EPERM
    except OSError, ValueError:
        return None  # ELOOP (the engine's link-loop ValueError) and every other error


# Copied from hermes-agent v0.23.4 apps/desktop/electron/launched-profile-host.ts:62-64,213-215 and
# profile-runs-elsewhere.ts:49-65; changes: returns homeIsSandboxed; ``isLaunched`` is the declared
# Machine fact (the Desktop's connection configuration is outside the home; stock: none launched).
def sandboxed(home: HomeView, machine: Machine | None) -> Callable[[str], bool]:
    marked = _marked(home)

    def is_launched(profile: str) -> bool:
        return machine is not None and machine.external_client(f"desktop-launched.{profile}")

    def is_marked(profile: str) -> bool:
        ident = profile.strip().lower() or "default"
        if ident != "default" and not PROFILE_ID_RE.fullmatch(ident):
            return False
        return marked is None or ident in marked

    return lambda profile: is_launched(profile) or is_marked(profile)


# Original: the app root is used only where it resolves inside the installation.
def _inside(home: HomeView, rel: str) -> bool:
    try:
        return PurePath(home.location(rel)).is_relative_to(PurePath(home.location("")))
    except OSError, ValueError:
        return False


# Original: the physical roots of the profiles the lift leaves (held, or a sandbox can write them).
def _physical_roots(home: HomeView, profiles: list[str]) -> tuple[PurePath, ...]:
    roots = []
    for profile in profiles:
        try:
            roots.append(PurePath(home.location(f"profiles/{profile}")))
        except OSError, ValueError:
            roots.append(PurePath(home.location("")) / "profiles" / profile)
    return tuple(roots)


# Original: the entry an operation on ``rel`` reaches (its parent resolved, the leaf itself not
# followed) overlaps one of ``roots``: it is a root, lies below one, or (a real directory moves its
# descendants along) contains one; an alias that cannot be resolved counts as reaching one. The
# release decides by profile name only; the tool must not move a left profile's data through an alias
# of another (home-layout.md#desktop-lift-profile-plugins, the launched profile's root stays whole).
def _reaches(home: HomeView, rel: str, roots: tuple[PurePath, ...]) -> bool:
    if not roots:
        return False
    parent, _, name = rel.rpartition("/")
    try:
        physical = PurePath(home.location(parent)) / name
    except OSError, ValueError:
        return True
    return any(physical.is_relative_to(root) or root.is_relative_to(physical) for root in roots)


# Copied from hermes-agent v2026.9.11 apps/desktop/electron/desktop-plugins-root.ts:70-79,103-136;
# changes: an id that two eligible profiles offer and the app root lacks moves from neither
# (enumeration order unknown); each mkdir, rename and rmdir is made only where the original
# operation is allowed (``permits``), else skipped as the release catches it; a move to another
# filesystem is a failed rename. With ``write`` the plan is performed as it is made, in the release's
# order (root, then per profile: renames, then rmdir of the emptied root).
def lift(work: Work, *, sandbox: Callable[[str], bool] | None = None, write: bool = False) -> Plan:
    home, result = work.home, Plan()
    if home.info(ROOT, follow_symlinks=False) is None:
        # ensureDir: fs.mkdir(recursive) with the default mode, failures ignored.
        result.mkdir_root = home.permits("create", ROOT) is True
        app_root_ok = result.mkdir_root
        if write and result.mkdir_root:
            home.mkdir(ROOT, mode=(work.machine or Machine.current()).created_mode(0o777))
    else:
        followed = home.info(ROOT)
        app_root_ok = followed is not None and followed.kind == "dir" and _inside(home, ROOT)
    anchor = home.info("") if result.mkdir_root else home.info(ROOT)
    every = sorted(list_dirs(home, "profiles"))

    def left(p: str) -> bool:
        return f"profile:{p}" in work.held or (sandbox is not None and sandbox(p.lower()))

    profiles = [p for p in every if not left(p)]
    try:  # every entry of profiles/, links included: a left profile may itself be an alias
        names = [c.rsplit("/", 1)[-1] for c in home.iterdir("profiles")] if home.is_dir("profiles") else []
    except OSError, ValueError:
        names = list(every)
    guarded = _physical_roots(home, [p for p in names if left(p)])
    offers: dict[str, list[str]] = {}
    scoped_entries: dict[str, list[str]] = {}
    for profile in profiles:
        scoped = f"profiles/{profile}/{ROOT}"
        entries = [
            e for e in list_dirs(home, scoped)
            if not _reaches(home, f"{scoped}/{e}", guarded) and not _reaches(home, f"{ROOT}/{e}", guarded)
        ]
        scoped_entries[profile] = entries
        for entry in entries:
            offers.setdefault(entry, []).append(profile)
    for profile in profiles:
        scoped = f"profiles/{profile}/{ROOT}"
        moved = []
        for entry in scoped_entries[profile]:
            source, dest = f"{scoped}/{entry}", f"{ROOT}/{entry}"
            if home.info(dest, follow_symlinks=False) is not None:
                continue  # existsSync follows links; a dangling link makes the rename fail
            if len(offers[entry]) > 1:
                if profile == offers[entry][0]:
                    result.conflicts.append(entry)
                continue
            if not app_root_ok:
                continue  # ensureDir failed; the rename into a non-directory fails
            info = home.info(source, follow_symlinks=False)
            if info is None or anchor is None or info.dev != anchor.dev:
                continue  # EXDEV: the release leaves the folder
            if home.permits("move", source, dest) is not True:
                continue  # EACCES / EPERM: caught, the folder stays
            result.moves.append((source, dest))
            moved.append(entry)
            if write:
                home.move(source, dest)
        scoped_info = home.info(scoped, follow_symlinks=False)
        if scoped_info is None or scoped_info.kind != "dir":
            continue  # rmdir of a link or a file fails, caught
        if _reaches(home, scoped, guarded):
            continue  # an aliased profile directory leading into a home that is left
        if write or not moved:
            removable = home.permits("rmdir", scoped) is True
        else:  # read-only probe: the moves are not applied (the probe is true anyway)
            removable = not {c.rsplit("/", 1)[-1] for c in home.iterdir(scoped)} - set(moved)
        if removable:
            result.removals.append(scoped)
            if write:
                home.rmdir(scoped)
    return result


# Original: the unreported D11 conflicts of this invocation.
def unreported(result: Plan, state: State) -> list[str]:
    seen = state.invocation if isinstance(state.invocation, set) else set()
    return [entry for entry in result.conflicts if entry not in seen]


# Original: true when the start would write (root, move, emptied profile root) or a D11 conflict is
# still unreported in this invocation.
def has_work(result: Plan, state: State) -> bool:
    return bool(result.mkdir_root or result.moves or result.removals or unreported(result, state))


# Original: performs the lift in the release's order, then reports each unreported D11 conflict once.
def perform(work: Work, state: State, *, sandbox: Callable[[str], bool] | None = None) -> None:
    result = lift(work, sandbox=sandbox, write=True)
    for entry in unreported(result, state):
        message = f"{D11}: desktop plugin folder {entry!r} is in several profiles; none was moved."
        state.ctx.owe("damaged", message)
        if isinstance(state.invocation, set):
            state.invocation.add(entry)
