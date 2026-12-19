"""Update-tail local adoption before config-migration, also retried on startup.

v0.21.6 hermes_cli/source_build.py:200-205 and hermes_cli/left_core_migration.py:255-289,
345-358; v1.0.2 hermes_cli/left_core_migration/migrate.py:271-326,525-542. No live install.
"""

import codecs
import io
from contextlib import contextmanager
from copy import deepcopy
from pathlib import PurePosixPath

from ruamel.yaml import YAMLError

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.lib import effective_config as effective
from hermes_upgrade.lib import envfile
from hermes_upgrade.lib.release_data import defaults
from hermes_upgrade.lib.writers import config as writer
from hermes_upgrade.lib.writers import since
from hermes_upgrade.passes import left_core_routes as routes
from hermes_upgrade.passes.api import Binding, Member, NoticePredicate
from hermes_upgrade.passes.browser_env import moves
from hermes_upgrade.passes.left_core_memory import (
    INSTALLED,
    SCOPED,
    USED,
    Memory,
    State,
    Unknown,
    camofox,
    document,
    mark,
    secrets,
)
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.scoped_write import stage
from hermes_upgrade.routines import left_core_preserve_scope, left_core_record_existing_install

CANDIDATES = (*left_core_preserve_scope.VARIANTS, *left_core_record_existing_install.VARIANTS)
# Every variant is published, 0.21.6..1.0.2 (SK01; the later targets' tag audit is in the SK01 HANDOFF).
VARIANTS = CANDIDATES
CONFIG = "config.yaml"


# An unreadable input is scoped to its home: the release reads absent/unreadable files as empty
# (v0.21.6 hermes_cli/left_core_migration.py:40-45, agent/secret_scope.py load_env_file) and its
# per-feature write then fails and is reported (:264-278). Report, convert nothing here (SK03).
@contextmanager
def open_work(ctx: StepContext, member: Member, write: bool, machine: Machine):
    try:
        work, memory = snapshot(ctx, member, machine)
    except OSError as exc:
        work, memory = {}, Memory(None, {}, {}, {}, frozenset(), False)
        memory.error = f"{CONFIG}: inputs cannot be read ({type(exc).__name__}); left unconverted."
    yield work, memory


# An empty, comment-only or null document is an empty user config (v0.21.6 hermes_cli/config.py:
# 1944-1955 `fast_safe_load(f) or {}`; require_readable_config_before_write :1980-1997 accepts None),
# so it is scoped and adopted like `{}`; only another top level or invalid YAML is refused (SK04).
def snapshot(ctx: StepContext, member: Member, machine: Machine) -> tuple[dict, Memory]:
    home = member.home
    original = home.read_bytes(CONFIG) if home.is_file(CONFIG) else None
    try:
        raw = writer.load(ctx.target, original or b"")
    except ValueError, TypeError, YAMLError, OverflowError:
        raw = None
    if raw is None or (original is None and home.exists(CONFIG)):
        return {}, Memory(original, {}, {}, {}, frozenset(), False)
    later = since(ctx.target, "0.22.6")
    # From 0.22.6 every setting the rows read comes through the gateway loader's view (routes.gateway_view).
    config = routes.gateway_view(ctx.target, home, machine) if later else effective.read_home(
        ctx.target, home, machine)
    # v1.0.2 hermes_cli/env_loader.py:539-555: managed layer sees own. HASS reads own only.
    data = home.read_bytes(".env") if home.is_file(".env") else b""
    admin = machine.managed_file(".env") or b""
    if (layer_name := _repaired_reading(ctx.target, data, admin)) is not None:
        memory = Memory(original, {}, {}, {}, frozenset(), False)
        memory.error = (f"{layer_name}: NUL bytes or a UTF-16 encoding make the release's reading depend on "
                        "the update's launch home; left unconverted.")
        return {}, memory
    data, admin = _decoded(ctx.target, data), _decoded(ctx.target, admin)
    elsewhere = since(ctx.target, "0.23.4") and _runs_elsewhere(ctx, home)
    # v1.0.1 hermes_cli/env_loader.py:570-575: a home a plugin runs elsewhere has no dotenv layer of its own
    # in the resolver (the managed layer stays); v1.0.0 and earlier still read it (:744 only gates the load).
    own = b"" if elsewhere and since(ctx.target, "1.0.1") else data
    env = layer(envfile.bindings(own, ctx.target), ctx.target)
    managed = layer(envfile.bindings(admin, ctx.target, env), ctx.target)
    managed.pop("HASS_TOKEN", None)
    env.update(managed)
    browser = {}
    if original is None and later:
        # v0.22.6 hermes_cli/config_version_stamp.py:78-94 note_first_stamp moves AGENT_BROWSER_* with
        # the first stamp (config_migrations_browser.py:22-60); None withholds the creation (C52).
        browser = moves(env, _local_values(own, admin, machine, ctx.target), machine)
    valid = config is not effective.NOT_REPRODUCIBLE and config is not effective.UNRESOLVED
    pins = effective.managed_keys(ctx.target, machine.managed_file(CONFIG))
    # v0.23.4 agent/secret_scope.py:409-412 (v1.0.2 hermes_cli/profile_env.py:164-166): the profile
    # tokenizer reads a run-elsewhere home's .env as empty (r2 #4).
    local = {} if elsewhere else secrets(data, ctx.target)
    memory = Memory(original, raw, config, env, pins, valid, browser=browser, secrets=local,
                    rows=left_core_record_existing_install.sweep(ctx.target))
    return deepcopy(raw), memory


# Copied from hermes-agent v1.0.2 hermes_cli/dotenv_parser.py:21-38 (v1.0.1 same); changes: only the
# branch lib/envfile does not share. A UTF-16 BOM file that does not decode reads as Latin-1, NULs
# stripped (r3 #10, r4 #15), where lib/envfile reads it as empty. Earlier targets: unchanged (the
# UTF-16 case is reported by _repaired_reading).
def _decoded(target: str, raw: bytes) -> bytes:
    if not since(target, "1.0.1") or not raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return raw
    try:
        with io.TextIOWrapper(io.BytesIO(raw), encoding="utf-16", newline=None) as f:
            text = f.read()
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    return text.replace("\x00", "").encode("utf-8")


# Copied from hermes-agent v0.23.4 hermes_cli/profiles_run_elsewhere.py:189-235 (`_read_folder`,
# `_home_readings`, `_entry_in`; v1.0.2 :189-293 same rule); changes: by name only (a marked profile
# whose home is a link to this one is not followed). The marker is <root>/profiles_run_elsewhere/<id>.json,
# `default` for the root home; a folder that cannot be listed (other than permission) marks every home.
def _runs_elsewhere(ctx: StepContext, home: HomeView) -> bool:
    root, folder = ctx.root, "profiles_run_elsewhere"
    try:
        if not root.exists(folder):
            return False
        if not root.is_dir(folder):
            return True
        names = {PurePosixPath(p).name for p in root.iterdir(folder)}
    except PermissionError:
        return False
    except OSError:
        return True
    return f"{'default' if home.is_root else str(home.profile).lower()}.json" in names


# The home's own browser bindings the first stamp may carry: its own dotenv layer as the resolver reads it
# (v0.22.6 hermes_cli/env_loader.py:375-417 `resolve_home_dotenv`), quoted, multi-line or commented values
# included (r1 #9, r2 #7, r3 #16); a value needing an outside variable is unresolved and not carried; a
# name the administrator's layer binds is not the home's (its value cannot be copied, C52).
# Original: replaces browser_env.local_values for left-core (plugin-defaults keeps its own reader).
def _local_values(own: bytes, admin: bytes, machine: Machine, target: str) -> dict:
    values = {k: v for k, v in layer(envfile.bindings(own, target), target).items() if isinstance(v, str)}
    for binding in envfile.bindings(admin, target):
        values.pop(binding.name, None)
        if machine.platform.fold_env_keys:
            values.pop(binding.name.upper(), None)
    return values


# Before 0.22.6 the resolver reads a dotenv as utf-8-sig (latin-1 fallback) with no repair: a NUL stays
# in the name or value it is part of, and a UTF-16 file reads as latin-1 noise (v0.22.5
# hermes_cli/env_loader.py:328-342,375-395; the same decode at v0.21.6-0.22.0 :338). Only the launch home's
# startup sanitizer strips NULs and rewrites UTF-16 (v0.22.5 env_loader.py:432-482,
# `_sanitize_env_file_if_needed`),
# and the launch home is unknown (ruling SK02). lib/envfile always repairs (the 1.0.1+ grammar), so it would
# turn `TERMINAL_\0ENV` into a positive selection. Where the repaired and the unrepaired readings differ the
# home is reported and left unconverted (SK01); a NUL in a comment changes nothing and is ignored.
# Original: the layer whose reading depends on the repair, or None.
# The same holds through 1.0.0: `resolve_home_dotenv` decodes without repair (v0.22.6 env_loader.py:350-364,
# v0.23.5 :403-417, v1.0.0 :426-436; the repairing `_dotenv_assignments` only feeds the pre-boot bootstrap)
# and so does the profile tokenizer (v0.23.6 agent/secret_scope.py:341-355, v1.0.0 :392-406). From 1.0.1
# both read through dotenv_parser.decode_dotenv_bytes, which repairs (v1.0.1 hermes_cli/dotenv_parser.py
# :21-38).
def _repaired_reading(target: str, data: bytes, admin: bytes) -> str | None:
    if since(target, "1.0.1"):
        return None
    for name, raw in ((".env", data), ("The administrator's .env", admin)):
        if raw.startswith((b"\xff\xfe", b"\xfe\xff")) and any(True for _ in envfile.bindings(raw, target)):
            return name
        if b"\0" in raw:
            kept = raw.replace(b"\0", _NUL_STANDIN)
            repaired = [(x.name, x.resolved) for x in envfile.bindings(raw, target)]
            unrepaired = [(x.name, x.resolved) for x in envfile.bindings(kept, target)]
            if repaired != unrepaired:
                return name
    return None


_NUL_STANDIN = "\uffff".encode()  # a name/value character python-dotenv keeps, never in a real key


# One dotenv layer as the loader publishes it: a final bare binding cancels an earlier value before
# 1.0.1 and is ignored from 1.0.1 (v0.22.6 hermes_cli/env_loader.py:388-417; lib/effective_config.py
# _environment keeps the same rule).
def layer(bindings, target: str) -> dict:
    keep = since(target, "1.0.1")
    values = {}
    for b in bindings:
        if b.resolved is not None or not keep:
            values[b.name] = b.resolved
    return {k: v for k, v in values.items() if v is not None}


# v0.22.0 hermes_platform/host/runtime.py container detection; same switches as config-migration.
# Copied from hermes-agent v2026.9.21 hermes_constants.py:1065-1075; changes: inject approved facts.
def secure(home: HomeView, machine: Machine):
    marker = (machine.hermes_env("HERMES_MANAGED") or "").strip().lower() or None
    if marker is None and home.is_file(".managed"):
        marker = home.read_bytes(".managed").decode(errors="replace").strip().lower()
    if marker not in (None, "brew", "homebrew", "false", "0", "no", "off"):
        return False
    if any(
        machine.hermes_env(k) for k in ("HERMES_CONTAINER", "HERMES_SKIP_CHMOD", "KUBERNETES_SERVICE_HOST")
    ):
        return False
    if any(machine.host_file(k) is not None for k in ("docker-marker", "podman-marker")):
        return False
    group = machine.host_file("init-cgroup") or b""
    if any(k in group for k in (b"docker", b"podman", b"/lxc/", b"kubepods", b"containerd", b"crio")):
        return False
    mounts = machine.host_file("self-mountinfo") or b""
    return not any(
        k in line
        for line in mounts.splitlines()
        if len(parts := line.split()) >= 5 and parts[4] == b"/"
        for k in (b"kubepods", b"containerd", b"crio")
    )


# Copied from hermes-agent v1.0.2 hermes_cli/left_core_migration/migrate.py:227-268; changes: one raw save.
def save(work: dict, state: State, stopped: bool):
    if stopped or work == state.extra.raw:
        return
    home, machine, target = state.home, state.machine, state.target
    original = state.extra.original
    stamp = {}
    if original is None and since(target, "0.22.6"):
        # A withheld first stamp is reported with its home and creates nothing (never a silent skip).
        stamp["_config_version"] = defaults(target)["_config_version"]
        try:
            if camofox(state):
                mark(stamp, USED, "camofox")
        except Unknown:
            state.hold("C55", f"{CONFIG} not created: the browser selection is unresolved.")
            return
        if state.extra.browser is None:
            state.hold("C52", f"{CONFIG} not created: browser settings cannot be carried exactly.")
            return
        if state.extra.browser:
            stamp["browser"] = state.extra.browser
    work = _ordered(work, state, stamp)
    info = home.info(CONFIG)
    image = writer.save(
        target,
        work,
        original or b"",
        platform=machine.platform,
        old=info.mode if info else None,
        raw=True,
        secure=secure(home, machine),
        umask=machine.umask,
    )
    # v0.21.6 hermes_cli/left_core_migration.py:264-278 (v0.22.5 :445-456) catches a failed config
    # write per feature, reports it and goes on with the next home: drop only this action's stage (an
    # earlier pass's staged config.yaml is put back, passes/scoped_write.py) and report, never roll back
    # the other homes (SK03). Engine policy errors are not caught.
    if (exc := stage(home, CONFIG, image.data, image.mode)) is not None:
        state.hold("left-core", f"{CONFIG}: cannot be written ({type(exc).__name__}); left unconverted.")


_ROW_KEYS = (INSTALLED, "known_plugin_toolsets", "agent", SCOPED)


# The release writes each row in sweep order (v0.22.6 hermes_cli/left_core_migration.py:896-936,948-958;
# v1.0.2 left_core_migration/migrate.py:226-234,257-260,284-288,311-314): the receipt, then
# known_plugin_toolsets, agent and the scope mark, each new key appended (utils.py:666-676 `dst[key] = ...`);
# the row that creates the file stamps it first (`_stamp_created`: _config_version, then
# config_version_stamp.note_first_stamp's _left_core_used and browser moves), so those keys follow that
# row's keys, before any later row's (r1 #8, r2 #8, r3 #17).
# Original: the two slots' additions put back in that order.
def _ordered(work: dict, state: State, stamp: dict) -> dict:
    added: dict[str, list] = {}
    for key, row in state.extra.additions.items():
        added.setdefault(row, []).append(key)
    rank = {k: i for i, k in enumerate(_ROW_KEYS)}
    result = {k: work[k] for k in state.extra.raw if k in work}
    for row in (*state.extra.rows, *sorted(added.keys() - set(state.extra.rows))):
        for key in sorted(added.get(row, ()), key=lambda k: rank.get(k, len(rank))):
            result.setdefault(key, work[key])
        if stamp and added.get(row):
            result.update(stamp)
            stamp = {}
    return {**result, **stamp, **work}


# Original: one set of refused rows per member invocation (left_core_memory.apply_row).
def _invocation(ctx: StepContext, member: Member, machine: Machine) -> set:
    return set()


# A row's write can put a later row in use (Camofox turns a string-saved platform list into a list that names
# Yuanbao, which the next row's use test reads: v0.23.5 hermes_cli/left_core_migration.py:1113-1118,
# 1206-1210; r2 #2). The release sees it in the same sweep; here the reopened member settles it in the
# next round, so the work's contents are the progress token (a dict has no default one).
BINDING = Binding(open_work, save=save, invocation=_invocation, progress_key=repr)


# Original: A26 is deliberately non-firing (coordinator ruling on SK08). Its condition is a retained
# grant with "no verified successor import receipt": no tagged successor writes a local receipt the
# tool could read, and the tagged readers name no grant shape that separates a meaningful grant from
# unrelated content in the files the adapters leave (feishu_comment_pairing.json, weixin/accounts/,
# workspace/meetings/). Neither a plugin directory nor an installer record proves an import. Without
# such proof the notice would fire on every retained file, which it must not; like H07/O16
# (LEFT-TO-HERMES-TRIAGE.md:1253) it stays silent absent explicit proof.
def adapter_grants(home: HomeView) -> bool:
    return False
# Original: H29; v0.22.0 plugins/google_meet/process_manager.py:3-4,31-42. Ignore PID-only files.
def meet_pointer(home: HomeView) -> bool:
    active = document(home, "workspace/meetings/.active.json")
    return any(str(active.get(key) or "").strip() for key in ("meeting_id", "url"))


# Original: O12; v2026.9.24 plugins/memory/honcho/cli.py:280-304,819-849. Never read global files.
def old_pin(home: HomeView) -> bool:
    config = document(home, "honcho.json")
    hosts = config.get("hosts")
    blocks = [config, *(hosts.values() if isinstance(hosts, dict) else ())]
    return any(isinstance(b, dict) and "pinPeerName" in b and "pinUserPeer" not in b for b in blocks)


# Original: O15, local legacy alias at v2026.9.21 plugins/memory/hindsight/__init__.py:691-695. Only
# the profile file is read. The scoped .env fallback (HINDSIGHT_MODE, :259-279) is reached only when
# both the profile file and the user-global ~/.hindsight/config.json are absent or empty; deciding it
# needs a read outside the home, so it is not added (coordinator ruling on SK08).
# "No replacement settings" (SK08), as far as the home can show it: the reader takes its mode from the
# first truthy file, this one (:258-266), and setup offers only cloud/local_embedded/local_external
# (:417), merging them into this same file (save_config :404-409). A replacement spelling here is the
# replacement evidence; a file still saying exactly "local" has none. Settings the external successor
# keeps outside the home (~/.hindsight/) are not read, so their absence is not claimed (catalogue O15).
def hindsight(ctx: StepContext):
    path = "hindsight/config.json"
    if document(ctx.home, path).get("mode") != "local" or not ctx.home.is_file(CONFIG):
        return
    try:
        writer.load(ctx.target, ctx.home.read_bytes(CONFIG))
    except ValueError, TypeError, YAMLError, OverflowError:
        return
    config = effective.read_home(ctx.target, ctx.home, Machine.current())
    if effective.lookup(config, "memory.provider") == "hindsight":
        yield path


# Original: O13 and O14 are deliberately non-firing (coordinator ruling on SK08; catalogue PASSES.md
# :1334-1335). The home holds no migration success or transfer record to test: v2026.8.31
# plugins/memory/honcho/session.py:1050-1080 sends prior_history.txt as the name of an upload payload
# (it is not a local file or success marker), and v2026.9.24 plugins/memory/honcho/session_migration.py
# :21-75 with __init__.py:365-379 upload MEMORY.md/USER.md/SOUL.md only for a cached session whose user
# peer is the declared owner, recording nothing locally. The presence of the files cannot prove that
# nothing was uploaded, so like H07/O16 (LEFT-TO-HERMES-TRIAGE.md:1253) no notice fires without proof.
def _no_local_transfer_proof(home: HomeView) -> bool:
    return False


NOTICES = {
    "other-stores-honcho-history": NoticePredicate(applies=_no_local_transfer_proof),
    "other-stores-honcho-memory": NoticePredicate(applies=_no_local_transfer_proof),
    "other-stores-hindsight-mode": NoticePredicate(entries=hindsight),
    "credentials-adapter-grants": NoticePredicate(applies=adapter_grants),
    "home-layout-meet-pointer": NoticePredicate(applies=meet_pointer),
    "other-stores-honcho-pin": NoticePredicate(applies=old_pin),
}
