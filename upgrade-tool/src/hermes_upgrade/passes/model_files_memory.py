"""Machine-scoped local models: the model root and the adoption of per-profile GGUFs.

Trigger: ``ensure_local_runtime(load_config())`` at every dashboard/desktop backend start
(v2026.9.7:hermes_cli/web_server.py:227-236; v0.21.6:hermes_cli/web_server.py:287-296;
v1.0.2:hermes_cli/web_server_app.py:152-161), which returns at once unless the launch home's
``local_runtime.enabled`` is truthy (v2026.9.7:hermes_cli/local_runtime/bootstrap.py:175-182; v1.0.2
same file :410-417). A backend start of any home is modelled, as for the dashboard passes; the models
directory is the root's whatever home starts (``get_default_hermes_root() / "models"``). Unknown
configuration never authorises a write.

From 0.21.6 the start first adopts GGUFs left in ``profiles/<name>/models`` (and ``assets/``)
(v0.21.6:hermes_cli/local_runtime/bootstrap.py:92-133,413-416; unchanged through
v1.0.2:hermes_cli/local_runtime/bootstrap.py:93-133,421-424). Classification (PASS-BRIEF (a), a modelled
start under the gate the release reads from the installation). Readers at the target and at 1.0.2 list
models only in the root directory (``staged_models``).

The adoption walks and renames sequentially, so a later listing sees what an earlier rename took
(an aliased ``assets`` link included): the write is performed on the overlay as it is decided. Each
mkdir, rename and rmdir is made only where the original operation is allowed (``HomeView.permits``);
the release logs a failure and goes on. Emptied directories are removed with ``HomeView.rmdir``.

Not done: preset generation, engine install and serving (host hardware and installed engines; left
to Hermes, home-layout.md §6 'host hardware').
"""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import PurePath

from ruamel.yaml import YAMLError

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.lib import effective_config, envfile, yamlio
from hermes_upgrade.passes.api import Member, PassState
from hermes_upgrade.passes.machine import Machine

MODELS = "models"
ASSETS = f"{MODELS}/assets"
H10 = "H10"


@dataclass(frozen=True, slots=True)
class Work:
    home: HomeView
    enabled: bool
    held: frozenset[str]
    machine: Machine | None = None
    held_roots: tuple[PurePath, ...] = ()


@dataclass(slots=True)
class Plan:
    mkdirs: list[str] = field(default_factory=list)
    moves: list[tuple[str, str]] = field(default_factory=list)
    removals: list[str] = field(default_factory=list)
    blocked: list[str] = field(default_factory=list)


State = PassState[None]


# Original: the root home's model directory is the member.
def members(ctx: StepContext) -> Iterator[Member]:
    yield Member(ctx.home, MODELS)


# Original: the profile model directories the adoption may change, as outputs the framework checks
# (held homes are left by the adoption itself).
def writes(ctx: StepContext, member: Member) -> Iterator[Member]:
    for view in ctx.homes:
        if view.profile is not None and view.id not in ctx.held and member.home.is_dir(
            f"profiles/{view.profile}/{MODELS}"
        ):
            yield Member(view, MODELS)


# Original: one set per invocation: the H10 destinations already reported (a report, not a write).
def invocation(ctx: StepContext, member: Member, machine: Machine) -> set[str]:
    return set()


# Copied from hermes-agent v0.21.6 hermes_cli/local_runtime/bootstrap.py:407-408; changes: the
# start's ``load_config()`` is the shared reader; unknown (None) never enables.
def home_enabled(target: str, home: HomeView, machine: Machine) -> bool | None:
    try:
        kinds = ("empty", "comments", "mapping")
        if home.exists("config.yaml") and yamlio.load(home.read_text("config.yaml")).kind not in kinds:
            return None
        config = effective_config.read_home(target, home, machine)
    except OSError, YAMLError, ValueError, TypeError:
        return None
    if config is effective_config.NOT_REPRODUCIBLE:
        return None
    section = effective_config.lookup(config, "local_runtime")
    if section is envfile.UNRESOLVED:
        return None
    if not section:
        return False
    if not isinstance(section, Mapping):
        return False  # ``.get`` raises AttributeError; the boot thread logs it and returns
    enabled = section.get("enabled")
    if enabled is envfile.UNRESOLVED:
        return None
    return bool(enabled)


# Original: some admitted home's backend start reaches the runtime; unknown homes do not count.
def any_enabled(ctx: StepContext, machine: Machine) -> bool:
    return any(
        home_enabled(ctx.target, home, machine) is True for home in ctx.homes if home.id not in ctx.held
    )


# Original: no staged object; the overlay is written directly.
@contextmanager
def open_work(ctx: StepContext, member: Member, write: bool, machine: Machine) -> Iterator[tuple[Work, None]]:
    held_roots = []
    for view in ctx.homes:
        if view.id in ctx.held:
            try:
                held_roots.append(PurePath(view.location()))
            except OSError, ValueError:
                held_roots.append(PurePath(member.home.location()) / "profiles" / str(view.profile))
    yield Work(member.home, any_enabled(ctx, machine), frozenset(ctx.held), machine, tuple(held_roots)), None


# Copied from hermes-agent v0.21.6 hermes_constants.py:318-327; changes: overlay reads.
_PROFILE_IDENTITY_MARKERS = ("config.yaml", ".env", "SOUL.md", "profile.yaml", "auth.json", "state.db")


# Copied from hermes-agent v0.21.6 hermes_constants.py:322-327; changes: overlay reads.
def named_profile_has_identity(home: HomeView, rel: str) -> bool:
    for marker in _PROFILE_IDENTITY_MARKERS:
        info = home.info(f"{rel}/{marker}", follow_symlinks=False)
        if home.is_file(f"{rel}/{marker}") or (info is not None and info.kind == "symlink"):
            return True
    return False


# Original: ``Path.glob("*.gguf")`` lists entries of any kind, dot names included; sorted by name.
def _ggufs(home: HomeView, rel: str, *, fold: bool) -> list[str]:
    try:
        if not home.is_dir(rel):
            return []
        names = [c.rsplit("/", 1)[-1] for c in home.iterdir(rel)]
    except OSError, ValueError:
        return []
    return sorted(n for n in names if (n.casefold() if fold else n).endswith(".gguf"))


# Original: the physical directory entry a listed name is (an aliased directory lists the same one).
def _entry(home: HomeView, rel: str, name: str) -> tuple[str, str]:
    try:
        return home.location(rel), name
    except OSError, ValueError:
        return rel, name


# Original: the physical location an operation on ``rel`` reaches lies in a held home (an alias such as
# ``profiles/a/models/assets -> ../../b/models`` included); unresolvable counts as held, never written.
def _held(work: Work, rel: str) -> bool:
    if not work.held_roots:
        return False
    parent, _, name = rel.rpartition("/")
    try:
        physical = PurePath(work.home.location(parent)) / name
    except OSError, ValueError:
        return True
    return any(physical == root or physical.is_relative_to(root) for root in work.held_roots)


# Copied from hermes-agent v0.21.6 hermes_cli/local_runtime/bootstrap.py:92-133; changes: with
# ``write`` each step is performed on the overlay as it is decided (the release's sequential walk);
# read-only, the walk is simulated (consumed source entries, taken names, made directories); a failing
# mkdir, rename or rmdir is skipped as the release logs it; a dangling link at a destination is not
# replaced (H10; on Windows the rename itself fails); held profiles are left, also where an alias of
# another profile reaches into one (physical location). An unreadable or unresolvable entry affects
# only its own step: ``glob`` and ``is_dir`` swallow listing errors, the rename and rmdir are caught.
def adopt(work: Work, *, fold: bool, write: bool = False) -> Plan:
    home, result = work.home, Plan()
    machine = work.machine or Machine.current()
    walk = _Walk(work, home, result, machine, fold, write)
    try:
        if not home.is_dir("profiles"):
            return result
        homes = sorted(home.iterdir("profiles"), key=lambda r: r.casefold() if fold else r)
    except OSError, ValueError:
        return result  # an unreadable profiles directory: the start logs and goes on
    for rel in homes:
        name = rel.rsplit("/", 1)[-1]
        old = f"{rel}/{MODELS}"
        try:
            if name.startswith(".") or not home.is_dir(old) or not named_profile_has_identity(home, rel):
                continue
        except OSError, ValueError:
            continue  # ``is_dir``/``is_file`` are False on any OSError in the release
        if f"profile:{name}" in work.held:
            continue
        for src_dir, dest_dir in ((old, MODELS), (f"{old}/assets", ASSETS)):
            for gguf in _ggufs(home, src_dir, fold=fold):
                try:
                    walk.one(src_dir, dest_dir, gguf)
                except OSError, ValueError:
                    continue  # this file only: the release's per-file catch
        # rmdir the emptied assets then the old directory; a link or a non-empty one stays.
        for emptied in (f"{old}/assets", old):
            try:
                if _held(work, emptied) or not (write or not result.moves):
                    continue
                if home.permits("rmdir", emptied) is False:
                    continue
                if home.permits("rmdir", emptied) is None and not write:
                    continue  # unknown (unlistable): no planned work, the commit's rmdir decides
                if write:
                    home.rmdir(emptied)
                result.removals.append(emptied)
            except OSError, ValueError:
                continue  # ``with suppress(OSError): emptied.rmdir()``
    return result


@dataclass(slots=True)
class _Walk:
    """The per-file body of the release's loop, with the read-only simulation's memory."""

    work: Work
    home: HomeView
    result: Plan
    machine: Machine
    fold: bool
    write: bool
    consumed: set[tuple[str, str]] = field(default_factory=set)
    taken: set[str] = field(default_factory=set)
    made: set[str] = field(default_factory=set)

    def one(self, src_dir: str, dest_dir: str, gguf: str) -> None:
        home, result, write, machine = self.home, self.result, self.write, self.machine
        src, dest = f"{src_dir}/{gguf}", f"{dest_dir}/{gguf}"
        key = dest.casefold() if self.fold else dest
        if (not write and _entry(home, src_dir, gguf) in self.consumed) or home.info(
            src, follow_symlinks=False
        ) is None:
            return  # FileNotFoundError: an earlier rename took it
        if _held(self.work, src) or _held(self.work, dest):
            return  # a held home is left as it is, also through an alias
        if home.exists(dest) or (not write and key in self.taken):
            return  # logged: already exists
        parent = home.info(dest_dir)
        if parent is None and dest_dir not in self.made:
            if home.info(dest_dir, follow_symlinks=False) is not None:
                return  # a dangling link: mkdir(exist_ok=True) raises, caught
            if home.permits("create", dest_dir) is not True:
                return  # mkdir raises: logged, skipped
            if dest_dir == ASSETS and home.info(MODELS, follow_symlinks=False) is None:
                result.mkdirs.append(MODELS)
                self.made.add(MODELS)
                if write:
                    home.mkdir(MODELS, mode=machine.created_mode(0o777))
            result.mkdirs.append(dest_dir)
            self.made.add(dest_dir)
            if write:
                home.mkdir(dest_dir, mode=machine.created_mode(0o777))
        elif parent is not None and parent.kind != "dir":
            return  # mkdir raises FileExistsError: logged, skipped
        if home.info(dest, follow_symlinks=False) is not None:
            if not self.fold:
                result.blocked.append(dest)  # os.rename would replace the dangling link
            return
        anchor = home.info(dest_dir) or home.info(MODELS) or home.info("")
        source = home.info(src, follow_symlinks=False)
        if source is None or anchor is None or source.dev != anchor.dev:
            return  # EXDEV: logged, left in place
        if home.permits("move", src, dest) is not True:
            return  # EACCES / EPERM: logged, left in place
        if write:
            home.move(src, dest)
        result.moves.append((src, dest))
        self.consumed.add(_entry(home, src_dir, gguf))
        self.taken.add(key)


# Original: the unreported H10 destinations of this invocation.
def unreported(result: Plan, state: State) -> list[str]:
    seen = state.invocation if isinstance(state.invocation, set) else set()
    return [dest for dest in result.blocked if dest not in seen]


# Original: true when the start would write, or an H10 destination is still unreported.
def has_work(work: Work, state: State, *, fold: bool) -> bool:
    if not work.enabled:
        return False
    result = adopt(work, fold=fold)
    return bool(result.mkdirs or result.moves or result.removals or unreported(result, state))


# Original: performs the adoption in the release's order, then reports each H10 destination once.
def perform(work: Work, state: State, *, fold: bool) -> None:
    if not work.enabled:
        return
    result = adopt(work, fold=fold, write=True)
    for dest in unreported(result, state):
        state.ctx.owe("damaged", f"{H10}: {dest} is a dangling link; the profile's model was not moved.")
        if isinstance(state.invocation, set):
            state.invocation.add(dest)
