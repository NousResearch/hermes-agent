"""Update-tail local adoption before config-migration, also retried on startup.

v0.21.6 hermes_cli/source_build.py:200-205 and hermes_cli/left_core_migration.py:255-289,
345-358; v1.0.2 hermes_cli/left_core_migration/migrate.py:271-326,525-542. No live install.
"""

import re
from contextlib import contextmanager
from copy import deepcopy

from ruamel.yaml import YAMLError

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.lib import effective_config as effective
from hermes_upgrade.lib import envfile, yamlio
from hermes_upgrade.lib.release_data import defaults
from hermes_upgrade.lib.writers import config as writer
from hermes_upgrade.lib.writers import since
from hermes_upgrade.passes.api import Binding, Member, NoticePredicate
from hermes_upgrade.passes.left_core_memory import (
    INSTALLED,
    USED,
    Memory,
    State,
    Unknown,
    camofox,
    document,
    mark,
)
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.routines import left_core_preserve_scope, left_core_record_existing_install

CANDIDATES = (*left_core_preserve_scope.VARIANTS, *left_core_record_existing_install.VARIANTS)
# Published only where the author's report claims the tested local contract complete (targets
# 0.21.6..0.22.5). The variants from 0.22.6 on are implemented and unit-tested but have known gaps
# (first-stamp browser paths, provider route resolution, unfinished plugin identity: card report,
# c-left-core/REPORT.md section 7); leaving them unregistered keeps the pass incomplete at those targets.
_PUBLISHED = frozenset({"0.21.6", "0.21.7", "0.22.0", "0.22.5"})
VARIANTS = tuple(v for v in CANDIDATES if v.since in _PUBLISHED)
CONFIG = "config.yaml"


@contextmanager
def open_work(ctx: StepContext, member: Member, write: bool, machine: Machine):
    home = member.home
    original = home.read_bytes(CONFIG) if home.is_file(CONFIG) else None
    try:
        raw = writer.load(ctx.target, original or b"")
        if (
            original
            and not raw
            and yamlio.load(original.decode("utf-8-sig"), **writer.reader_settings(ctx.target)).kind
            != "mapping"
        ):
            raw = None
    except ValueError, TypeError, YAMLError, OverflowError:
        raw = None
    if raw is None or (original is None and home.exists(CONFIG)):
        yield {}, Memory(original, {}, {}, {}, frozenset(), False)
        return
    config = effective.read_home(ctx.target, home, machine)
    # v1.0.2 hermes_cli/env_loader.py:539-555: managed layer sees own. HASS reads own only.
    data = home.read_bytes(".env") if home.is_file(".env") else b""
    bindings = list(envfile.bindings(data, ctx.target))
    env = {b.name: b.resolved for b in bindings if b.resolved is not None}
    admin = machine.managed_file(".env") or b""
    managed = {b.name: b.resolved for b in envfile.bindings(admin, ctx.target, env) if b.resolved is not None}
    managed.pop("HASS_TOKEN", None)
    env.update(managed)
    browser = {}
    if original is None and since(ctx.target, "0.22.6"):
        browser = browser_settings(data, bindings, managed)
    valid = config is not effective.NOT_REPRODUCIBLE and config is not effective.UNRESOLVED
    pins = effective.managed_keys(ctx.target, machine.managed_file(CONFIG))
    yield deepcopy(raw), Memory(original, raw, config, env, pins, valid, browser=browser)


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
    if INSTALLED in state.extra.additions:
        order = state.extra.order
        first = state.extra.additions[INSTALLED]
        earlier = {
            k: work[k]
            for k in work
            if k in state.extra.additions and order.index(state.extra.additions[k]) < order.index(first)
        }
        work = {**state.extra.raw, **earlier, INSTALLED: work[INSTALLED], **work}
    if original is None and since(target, "0.22.6"):
        work["_config_version"] = defaults(target)["_config_version"]
        try:
            if camofox(state):
                mark(work, USED, "camofox")
        except Unknown:
            state.ctx.owe("damaged", "C55: Cannot stamp config.yaml with unresolved browser selection.")
            return
    if state.extra.browser:
        work["browser"] = state.extra.browser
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
    home.write_bytes(CONFIG, image.data)
    if image.mode is not None:
        home.chmod(CONFIG, image.mode)


BINDING = Binding(open_work, save=save)


# Original: PASSES.md A26, credentials.md adapter grants. Core webhook and Teams still have readers.
# Neither an installed directory nor an installer receipt proves a successor imported a grant.
def adapter_grants(home: HomeView) -> bool:
    paths = (
        "feishu_comment_pairing.json",
        "workspace/meetings/auth.json",
        "workspace/meetings/nodes.json",
        "workspace/meetings/node_token.json",
    )
    return any(document(home, path) for path in (*paths, *home.glob("weixin/accounts/*.json")))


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


# Original: O15, local legacy alias at v2026.9.21 plugins/memory/hindsight/__init__.py:691-695.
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


NOTICES = {
    "other-stores-hindsight-mode": NoticePredicate(entries=hindsight),
    "credentials-adapter-grants": NoticePredicate(applies=adapter_grants),
    "home-layout-meet-pointer": NoticePredicate(applies=meet_pointer),
    "other-stores-honcho-pin": NoticePredicate(applies=old_pin),
}


# Copied from hermes-agent v1.0.2 hermes_cli/config_migrations_browser.py:13-67; changes: no admin carry,
# no relative path expansion or executable adoption without a provable origin (PASS-BRIEF shared readers).
def browser_settings(data, bindings, managed):
    result = {}
    try:
        lines = data.decode("utf-8-sig").split("\n")
    except UnicodeError:
        return result
    values = {}
    for binding in bindings:
        key = binding.name
        if not key.startswith("AGENT_BROWSER_") or key in managed or binding.resolved is None:
            continue
        start, end = binding.span
        values.pop(key, None)
        if start != end or not isinstance(binding.resolved, str) or start > len(lines):
            continue
        if any(c in lines[start - 1] for c in ("\r", "\\", "#", "$")):
            continue
        values[key] = binding.resolved.strip()
    args = values.get("AGENT_BROWSER_ARGS", "")
    if parsed := [x.strip() for x in re.split(r"[,\n]", args) if x.strip()]:
        result["chromium_args"] = parsed
    if values.get("AGENT_BROWSER_HEADED", "").lower() in ("1", "true", "yes", "on"):
        result["headed"] = True
    if (engine := values.get("AGENT_BROWSER_ENGINE", "").lower()) in ("auto", "lightpanda", "chrome"):
        result["engine"] = engine
    return result
