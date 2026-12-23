"""The returning-user intro latch of 0.21.6-0.21.7 (home-layout.md setup-latch-returning-user).

Trigger, under the owner's Desktop-start premise (Q6, 2026-12-16): Desktop asks `onboarding.state`
on every main-window gateway open, and the backend settles the returning-user latch before it
answers (v0.21.6 apps/desktop/src/app/contrib/wiring.tsx:389,1297-1304 ->
tui_gateway/methods_onboarding.py:51-58 -> hermes_cli/setup_profile.py:146-188; same at v0.21.7).
The request is made only when guided onboarding is enabled, which is a launch switch of the app
(`HERMES_GUEST_ONBOARDING=1` or `--guest-onboarding`; v0.21.6 apps/desktop/electron/
guest-onboarding.ts:1-22, apps/desktop/src/lib/onboarding-enabled.ts:1-3), outside the home: the
stock state (absent) is assumed and a stock start writes nothing. Declared through
`machine.hermes_env("HERMES_GUEST_ONBOARDING")`, the launch home still depends on Electron's
`userData/active-profile.json` and its profile-migration heuristics (v0.21.6
apps/desktop/electron/profile-migration.ts:73-316). The launch home is determinate when the
Desktop launch-profile machine fact is declared and names exactly one live home (`default` for the
root; coordinator ruling on HI-07), or when the root is the only home; otherwise
`home-layout-intro-owner` (H15) identifies homes whose latch depends on the launch choice, and
nothing is latched (never a guess).
"""

from dataclasses import dataclass

from hermes_upgrade.engine.api import EntryInfo, HomeView, StepContext, UpgradeError
from hermes_upgrade.lib.writers import config
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.seed_profile_env_memory import roster
from hermes_upgrade.passes.setup_adopt_memory import guided

# Copied from hermes-agent v0.21.6 hermes_cli/profiles.py (SETUP_PROFILE_MARKER) and
# hermes_cli/setup_profile.py:17-22 (RETURNING_USER_FLAG); unchanged at v0.21.7.
MARKER = ".setup-profile.json"
FLAG = "setup_intro"


@dataclass(frozen=True, slots=True)
class Memory:
    """Nothing is kept between opens."""


type State = PassState[Memory]


# Copied from hermes-agent v0.21.6 agent/onboarding.py:226-230 (is_seen) with
# hermes_cli/config.py:1944-1955; changes: treat read failure as unset for the probe only.
def latched(home: HomeView, target: str) -> bool:
    if not home.is_file("config.yaml"):
        return False
    try:
        data = config.load(target, home.read_bytes("config.yaml"))
    except Exception:
        return False
    section = data.get("onboarding") if isinstance(data, dict) else None
    seen = section.get("seen") if isinstance(section, dict) else None
    return bool(seen.get(FLAG)) if isinstance(seen, dict) else False


def _sessions(home: HomeView) -> bool:
    if not home.store_exists("state.db"):
        return False
    try:
        db = home.store_reader("state.db")
        return db.execute("SELECT 1 FROM sessions LIMIT 1").fetchone() is not None
    except Exception:
        return False


# Copied from hermes-agent v0.21.6 hermes_cli/setup_profile.py:70-76,146-188 (find_setup_profile,
# settle_returning_user, _install_has_history); changes: evaluated for one candidate launch home on
# the overlay, read-only.
def would_latch(ctx: StepContext, home: HomeView, target: str) -> bool:
    root = ctx.root
    names = roster(root, target)
    views = {h.profile: h for h in ctx.homes if not h.is_root}
    listed = [root, *(views[n] for n in names if n in views)]
    if any(v.is_file(MARKER) for v in listed):
        return False
    if latched(home, target):
        return False
    if any(not v.is_file(MARKER) for v in listed[1:]):
        return True
    return _sessions(home)


# Original: the release roster excludes deleted and skeletal profile directories.
def unique_root(ctx: StepContext) -> bool:
    return ctx.home.is_root and not roster(ctx.root, ctx.target)


# Original: the Desktop launch-profile fact (Machine.desktop_launch_profile) proves the launch
# home only when it names exactly one live home: `default` for the root, else a live named
# profile with a view. Unknown, or a name without such a home, proves nothing (None).
def declared_launch(ctx: StepContext, machine: Machine) -> HomeView | None:
    selection = machine.desktop_launch_profile
    if selection is None:
        return None
    if selection == "default":
        return ctx.root
    views = [h for h in ctx.homes if not h.is_root and h.profile == selection]
    if selection not in roster(ctx.root, ctx.target) or len(views) != 1:
        return None
    return views[0]


# Original: the launch home is this one, provably (declared fact or lone root).
def launch_home(ctx: StepContext, machine: Machine) -> bool:
    declared = declared_launch(ctx, machine)
    if declared is not None:
        return declared.id == ctx.home.id
    return unique_root(ctx)


# Copied from hermes-agent v0.21.6 agent/onboarding.py:232-252, hermes_cli/config.py:1944-1955,
# 2025-2061; changes: raw round-trip image staged via the home. Any failure is the release's
# `return False` (best-effort, retried at the next start): it is reported for this home only and the
# staged config.yaml is put back as it was before this call, keeping earlier passes' edits (HI-07).
def mark_seen(state: State) -> bool:
    home, target, machine = state.home, state.target, state.machine
    path = "config.yaml"
    try:
        info = home.info(path)
        original = home.read_bytes(path) if info is not None else b""
        data = config.load(target, original)
        if not isinstance(data.get("onboarding"), dict):
            data["onboarding"] = {}
        section = data["onboarding"]
        if not isinstance(section.get("seen"), dict):
            section["seen"] = {}
        seen = section["seen"]
        if seen.get(FLAG) is True:
            return True
        seen[FLAG] = True
        image = config.save(
            target, data, original, raw=True, platform=machine.platform,
            old=info.mode if info else None, umask=machine.umask,
        )
    except Exception:
        state.stop("H15", "Cannot safely read or round-trip config.yaml; setup introduction not latched.")
    try:
        home.write_bytes(path, image.data)
        if image.mode is not None:
            home.chmod(path, image.mode)
    except UpgradeError:
        raise  # engine safety checks are not the release's I/O failures
    except Exception:
        _restore(home, path, info, original)
        state.stop("H15", "config.yaml could not be written; setup introduction not latched "
                   "(the release's mark_seen returns False and retries at the next start).")
    return True


# Original: undo a failed publication without discarding an earlier pass's staged edit: a fresh
# stage (new identity) is discarded, an existing one gets its bytes and mode back.
def _restore(home: HomeView, path: str, before: EntryInfo | None, original: bytes) -> None:
    after = home.info(path)
    if after is None or after.kind != "file":
        return
    if before is None or (before.dev, before.ino) != (after.dev, after.ino):
        home.discard(path)
        if before is None or (after := home.info(path)) is None:
            return
        # A rewrite also gives an earlier pass's stage a new identity: put its bytes and mode back.
    if before.mode is not None and after.mode != before.mode:
        home.chmod(path, before.mode)
    if home.read_bytes(path) != original:
        home.write_bytes(path, original)


def intro_owner(machine: Machine | None, ctx: StepContext):
    machine = machine or Machine.current()
    if not guided(machine) or declared_launch(ctx, machine) is not None:
        return
    names = roster(ctx.root, ctx.target)
    if not names or (not ctx.home.is_root and ctx.home.profile not in names):
        return
    if would_latch(ctx, ctx.home, ctx.target):
        yield ctx.home.id
