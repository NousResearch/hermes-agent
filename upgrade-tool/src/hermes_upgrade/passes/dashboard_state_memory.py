"""The Achievements dashboard's relocation of its three data files (shared by three passes).

The dashboard reads each file through ``_data_file(name)``: ``_data_dir()`` makes the destination
directory (a failure raises out of the request), then, when the destination under
``plugin-data/hermes-achievements/`` is absent and the same name exists under the old install tree
``plugins/hermes-achievements/``, it copies the TEXT once and keeps the old file; any failure of that
copy is caught (v2026.8.18:plugins/hermes-achievements/dashboard/plugin_api.py:146-173; v0.21.6 and
v1.0.2 same file :149-173 read ``utf-8-sig``). Every later reader (the plugin's own ``load_*``, 0.20.4
through 1.0.2) reads the destination first, so a copied file is what the target and 1.0.2 see.

Classification (PASS-BRIEF (c)): the copy depends only on the stored file and the release's
encodings, so it is done eagerly for every home. Only the bundled router performs it, so the copy
happens only where that router is mounted at a start of that home's dashboard: not where
``plugins.disabled`` names the plugin, and not where a user dashboard plugin takes its name (then
user code decides: unknown, no write). Through 0.23.3 any user manifest with the name takes it; from
0.23.4 only the user plugin directory of that very name does, a claim by another directory is
refused because the bundled plugin answers to it (v2026.8.18:hermes_cli/web_server.py:17777-17903,
18414-18470; v0.23.3:hermes_cli/web_server_dashboard.py:638-661; v0.23.4 same file :640-684,720-792,
1001-1021; v1.0.2 same file :658-681,717-789). An unreadable configuration is unknown: no write. A
request of another profile served by the root's dashboard is a live request (PASS-BRIEF (b)).

The copy is made only where the original write would succeed (``HomeView.permits``): a destination
directory that cannot be made stops the slot with a report (the release's request fails there), a
copy that cannot be written is left as the release's catch leaves it. A dangling link at the
destination is written through when its target lies inside the home (owner ruling C3 = A,
2026-12-16, as the tagged ``write_text`` does); otherwise it is left and reported once (H17).

From 0.23.4 ``_data_dir`` goes through ``mkdir_under_hermes_home``/``make_user_dir``: an elevated
Windows start (the Machine fact ``windows_elevated``, stock false) grants the token's user an
inheriting full-control ACE on each directory it creates and repairs the existing destination
directory once (v0.23.4:plugins/plugin_storage.py:27-34; hermes_constants.py:494-540;
hermes_dir_acl.py:422-477, identical at v1.0.2). That is done here only with the relocation; the
repair a request alone performs is a live request.

Not done here: the empty ``plugin-data/hermes-achievements/`` that any dashboard request creates
(``_data_dir``) when no legacy file exists. It is a side effect of a live request, not a
conversion of stored data (FRESH.md row ``plugin-data/<plugin>``); the directory is created here
only as the parent of a copy.
"""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import PurePath
from typing import Literal

from ruamel.yaml import YAMLError

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.engine.versions import index_of
from hermes_upgrade.lib import effective_config, envfile, yamlio
from hermes_upgrade.passes.api import Member, PassState
from hermes_upgrade.passes.machine import Machine

PLUGIN = "hermes-achievements"
DEST_DIR = f"plugin-data/{PLUGIN}"
LEGACY_DIR = f"plugins/{PLUGIN}"
H17 = "H17"


@dataclass(frozen=True, slots=True)
class Work:
    """One home's view of one data file. ``mounted`` is None when it cannot be established."""

    home: HomeView
    name: str
    mounted: bool | None


State = PassState[None]


# Original: until the shared reader distinguishes invalid YAML from defaults, fail closed
# (PASS-BRIEF 'UNDER REPAIR' (1)).
def known_config(target: str, home: HomeView, machine: Machine) -> dict | None:
    try:
        kinds = ("empty", "comments", "mapping")
        if home.exists("config.yaml") and yamlio.load(home.read_text("config.yaml")).kind not in kinds:
            return None
        config = effective_config.read_home(target, home, machine)
    except OSError, YAMLError, ValueError, TypeError:
        return None
    return None if config is effective_config.NOT_REPRODUCIBLE else config


# Copied from hermes-agent v2026.8.18 hermes_cli/plugins_cmd.py:1256-1268; changes: unknown values
# give None instead of an empty set; a list with an unhashable member is empty (set() raises there).
def _disabled(config: dict) -> set | None:
    plugins = effective_config.lookup(config, "plugins")
    if plugins is envfile.UNRESOLVED:
        return None
    disabled = plugins.get("disabled", []) if isinstance(plugins, dict) else []
    if disabled is envfile.UNRESOLVED:
        return None
    if not isinstance(disabled, list):
        return set()
    if any(item is envfile.UNRESOLVED for item in disabled):
        return None
    try:
        return set(disabled)
    except TypeError:
        return set()


# Copied from hermes-agent v2026.8.18 hermes_cli/web_server.py:17777-17903 (v0.23.3
# hermes_cli/web_server_dashboard.py:638-661) and v0.23.4 same file :640-684,720-792; changes: only
# answers whether a user root (the launch home's and the default root's plugins/) has a dashboard
# plugin registered under this plugin's name before the bundled copy is reached (True), from inert
# manifest data; manifests that fail to parse are skipped as there. From 0.23.4 a claim is refused
# (``_dashboard_name_taken``) unless the claiming directory owns the name: its directory name is the
# name (``plugin_spellings`` always holds it); any other directory's spellings are shared with the
# bundled plugin, which answers to that key.
# From 0.21.4 an unlistable root and an unreadable entry are caught where the release catches them
# (``Skipping unreadable dashboard plugin root``, then the per-entry ``except OSError``) and the scan goes
# on (v2026.9.21:hermes_cli/web_server_dashboard.py; v0.23.4 same file :767-775; v1.0.2 :764-772); before
# that the listing is outside any catch and the discovery raises: unknown here (OSError propagates).
def _shadowed(home: HomeView, root: HomeView, encoding: Literal["utf-8", "utf-8-sig"], target: str) -> bool:
    ownership = index_of(target) >= index_of("0.23.4")
    caught = index_of(target) >= index_of("0.21.4")
    for view in dict.fromkeys((home, root)):
        try:
            if not view.is_dir("plugins"):
                continue
            children = view.iterdir("plugins")
        except OSError, ValueError:
            if caught:
                continue  # this root only; the other roots and the bundled copy are still scanned
            raise
        for child in children:
            manifest = f"{child}/dashboard/manifest.json"
            try:
                if not view.is_dir(child) or not view.exists(manifest):
                    continue
            except OSError, ValueError:
                if caught:
                    continue
                raise
            try:
                data = json.loads(view.read_bytes(manifest).decode(encoding))
                name = data.get("name", child.rsplit("/", 1)[-1])
            except Exception:  # the release skips any bad manifest the same way
                continue
            if name != PLUGIN:
                continue
            if ownership and child.rsplit("/", 1)[-1] != PLUGIN:
                continue  # taken: the bundled plugin answers to the name; not registered
            return True
    return False


# Original: the bundled router is mounted unless disabled or shadowed; unknown is None.
def mounted(
    ctx: StepContext, home: HomeView, machine: Machine, encoding: Literal["utf-8", "utf-8-sig"]
) -> bool | None:
    config = known_config(ctx.target, home, machine)
    if config is None:
        return None
    disabled = _disabled(config)
    if disabled is None:
        return None
    if PLUGIN in disabled:
        return False
    try:
        return not _shadowed(home, ctx.root, encoding, ctx.target)
    except OSError, ValueError:
        return None


# Original: discovery reads manifests as utf-8 through 0.21.5 and utf-8-sig from 0.21.6
# (v2026.9.24:hermes_cli/web_server_dashboard.py:548ff; v0.21.6:hermes_cli/web_server_dashboard.py:558ff).
def manifest_encoding(target: str) -> Literal["utf-8", "utf-8-sig"]:
    return "utf-8-sig" if index_of(target) >= index_of("0.21.6") else "utf-8"


def opener(name: str):
    # Original: binds one data file; no stage is opened, the overlay is written directly.
    @contextmanager
    def open_work(
        ctx: StepContext, member: Member, write: bool, machine: Machine
    ) -> Iterator[tuple[Work, None]]:
        yield Work(member.home, name, mounted(ctx, member.home, machine, manifest_encoding(ctx.target))), None

    return open_work


# Original: probe for what _data_file performs (see relocate).
def pending(work: Work, state: State, encoding: Literal["utf-8", "utf-8-sig"]) -> bool:
    return _decision(work, encoding) is not None


# Original: where a dangling destination link leads: the home-relative target when it lies inside
# the home, else None (outside, a loop, a reserved name).
def _through(home: HomeView, dest: str) -> str | None:
    try:
        target, base = PurePath(home.location(dest)), PurePath(home.location(""))
    except OSError, ValueError:
        return None
    if not target.is_relative_to(base) or target == base:
        return None
    return target.relative_to(base).as_posix()


# Original: what a relocation writes besides the destination file: the directories it creates or grants,
# and the in-home target of a dangling destination link (see _decision).
def writes(ctx: StepContext, member: Member) -> Iterator[Member]:
    yield Member(member.home, "plugin-data")
    yield Member(member.home, DEST_DIR)
    target = _through(member.home, member.key)
    if target is not None and target != member.key:
        yield Member(member.home, target)


# Original: the legacy file is one the release's copy would read: a directory fails read_text inside the
# release's try, and so do unreadable bytes and text in another encoding: nothing is written.
def _copyable(home: HomeView, legacy: str, encoding: Literal["utf-8", "utf-8-sig"]) -> bool:
    try:
        if not home.exists(legacy) or not home.is_file(legacy):
            return False
        home.read_bytes(legacy).decode(encoding)
    except OSError, ValueError:
        return False
    return True


# Original: what _data_file would do now: None (nothing), ("copy", path) for a write at path (the
# destination, or the in-home target of a dangling destination link), ("report", message) for a
# dangling link leading out of the home, ("stop", message) where _data_dir raises.
def _decision(work: Work, encoding: Literal["utf-8", "utf-8-sig"]) -> tuple[str, str] | None:
    home = work.home
    dest, legacy = f"{DEST_DIR}/{work.name}", f"{LEGACY_DIR}/{work.name}"
    if work.mounted is not True:
        return None
    # A present destination link that cannot be resolved (a loop, an unreadable reparse point) is decided
    # before anything follows it: the release's ``exists()`` is False there and its ``write_text`` fails
    # inside the catch, so nothing is written; the tool leaves it and reports it once (C3 = A).
    try:
        if home.info(dest, follow_symlinks=False) is not None:
            home.location(dest)
        present = home.exists(dest)
    except OSError, ValueError:
        if not _copyable(home, legacy, encoding):
            return None
        try:
            home.info(DEST_DIR)
        except OSError, ValueError:  # _data_dir's mkdir raises out of the request
            return "stop", f"{DEST_DIR} cannot be resolved; the dashboard cannot create it."
        return "report", f"{dest} is a link that cannot be resolved; left as it is."
    # `path.exists()` follows links; a directory destination also counts as present.
    if present:
        return None
    if not _copyable(home, legacy, encoding):
        return None
    # _data_dir: mkdir(parents=True, exist_ok=True) before the copy, outside its try.
    for parent in ("plugin-data", DEST_DIR):
        info = home.info(parent)
        if info is not None and info.kind != "dir":
            return "stop", f"{parent} is not a directory; the dashboard cannot create {DEST_DIR}."
        if info is None and home.permits("create", parent) is not True:
            return "stop", f"{parent} cannot be created; the dashboard cannot create {DEST_DIR}."
    if home.info(dest, follow_symlinks=False) is None:
        return ("copy", dest) if home.permits("create", dest) is True else None
    target = _through(home, dest)
    if target is None:
        return "report", f"{dest} is a dangling link leading out of the home; left as it is."
    parent = target.rsplit("/", 1)[0] if "/" in target else ""
    parent_info = home.info(parent)
    parent_ok = parent_info is not None and parent_info.kind == "dir"
    if home.info(target, follow_symlinks=False) is not None or not parent_ok:
        return None  # write_text through the link fails (a missing parent): caught
    return ("copy", target) if home.permits("create", target) is True else None


# Copied from hermes-agent v0.23.4 hermes_dir_acl.py:422-477 (make_user_dir, _grant_dirs) and
# hermes_constants.py:494-540 (mkdir_under_hermes_home); changes: the grants are decided on the
# overlay from the engine's ``user_access`` (inherited ACEs count, as the release's check counts
# them); the token's user is ``machine.user_id``; a link on the path below the home refuses every
# grant, as the release refuses a reparse point; an unknown ACL is no write.
def _acl(home: HomeView, created: list[str], target: str, machine: Machine) -> None:
    if index_of(target) < index_of("0.23.4") or machine.family != "win32" or not machine.windows_elevated:
        return
    for rel in ("plugin-data", DEST_DIR):
        info = home.info(rel, follow_symlinks=False)
        if info is not None and info.kind != "dir":
            return  # a junction or link below the home: one warning, no grant
    sid = str(machine.user_id)
    if created:
        parent = created[0].rsplit("/", 1)[0] if "/" in created[0] else ""
        covered = home.user_access(parent, sid) is True
        for rel in created:
            if not covered:
                home.grant_user_access(rel, sid)
                covered = True
        return
    access = home.user_access(DEST_DIR, sid)
    if access is False:
        home.grant_user_access(DEST_DIR, sid, subtree=True)


# Copied from hermes-agent v2026.8.18 plugins/hermes-achievements/dashboard/plugin_api.py:164-173;
# changes: the decision is taken from the probe; parents are made with the process's directory mode
# (plugins/plugin_storage.py:54-61 mkdir(parents=True, exist_ok=True)), granted as an elevated
# Windows start grants them from 0.23.4; the text copy and its newline translation are the
# overlay's copy_text; the new file gets the process's creation mode.
def relocate(work: Work, state: State, encoding: Literal["utf-8", "utf-8-sig"]) -> None:
    decision = _decision(work, encoding)
    if decision is None:
        return
    kind, value = decision
    if kind == "stop":
        state.stop(H17, value)
    if kind == "report":
        state.hold(H17, value)
        return
    home, machine = work.home, state.machine
    created = []
    for parent in ("plugin-data", DEST_DIR):
        if home.info(parent) is None:
            home.mkdir(parent, mode=machine.created_mode(0o777))
            created.append(parent)
    _acl(home, created, state.target, machine)
    home.copy_text(f"{LEGACY_DIR}/{work.name}", value, encoding=encoding, newline=machine.platform.newline)
    home.chmod(value, machine.created_mode())
