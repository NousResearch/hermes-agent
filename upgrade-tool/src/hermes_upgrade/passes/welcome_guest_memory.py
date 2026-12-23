"""Desktop welcome bootstrap, 0.22.0-1.0.2 (home-layout.md onboarding-latch-first-install,
welcome-settle-reservation, welcome-mark-machine; credentials.md nous-grandfather-welcome-guest).

Trigger, under the owner's Desktop-start premise (Q6, 2026-12-16):
- 0.22.0 and 0.22.2: Desktop spawns `serve` (v0.22.0 apps/desktop/electron/main.ts:13022-13043); its
  web lifespan starts the bootstrap thread (v0.22.0 hermes_cli/web_server.py:313-325 ->
  hermes_cli/free_tier_bootstrap.py:188-221): first-install latch, then `settle_interrupted_claim`,
  then `grandfather_existing_guest`, which acts only on the local Desktop backend
  (v0.22.0 hermes_cli/anon_auth.py:202-207: `client_surface() == "desktop"`, the spawn credential).
- 0.22.1, 0.22.3, 0.22.4: Desktop runs `gateway ensure` (v0.22.1 apps/desktop/electron/main.ts:
  12170-12184); the bootstrap runs in the gateway's web lifespan, where `client_surface()` is
  "gateway" (v0.22.1 hermes_cli/anon_challenge.py:119-127), so neither latch nor grandfather runs.
- 0.22.5-1.0.2: no grandfather. The first accepted local Desktop connection sets
  serving_local_desktop(True) around the bootstrap thread (v0.22.5 tui_gateway/methods_onboarding.py:
  108-127, v1.0.2 :151-170). The new activity gate permits the latch before settlement
  (hermes_cli/anon_auth.py:202-207, free_tier_bootstrap.py:215-229; v1.0.2 :220-234).

Q6 and ruling A: assume no outside marker or other installation. Only the independent root
config latch is published; its external reservation is reported. Settlement has no reservation
offline. A successful legacy claim always calls mark_machine_used (v0.22.0 welcome_trial.py:
132-152). Withhold both auth writes and report once per eligible target invocation.

Desktop selection is unknown unless declared. Electron preserves a user choice ahead of migration
(v0.22.0 apps/desktop/electron/profile-migration.ts:170-200,240-310, main.ts:1374-1379).
Only with absent/heuristic userData would legacy sticky then gateway/DB ranking decide. We
cannot assume that, so compare root and live profiles; disagreement gets only the owner notice.
"""

import json
import sqlite3
from dataclasses import dataclass
from urllib.parse import urlparse

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.seed_profile_env_memory import roster

AUTH = "auth.json"
SHARED = "shared/nous_auth.json"
# Copied from hermes-agent v0.22.0 hermes_cli/auth_constants.py:51,55-67 and
# hermes_cli/anon_auth.py:46-49 and hermes_cli/auth_nous.py:78; unchanged at v0.22.4.
AUTH_STORE_VERSION = 1
DEFAULT_NOUS_PORTAL_URL = "https://portal.nousresearch.com"
WELCOME_CLAIM_FLAG = "welcome_claim"
ANON_AUTH_METHOD = "anonymous"
GUEST_MODEL = "nous/welcome"
STALE_PORTAL_HOSTS = frozenset({"api.nousresearch.com"})
# Releases whose stock Desktop start runs the grandfather check on the local backend.
GRANDFATHER_TARGETS = frozenset({"0.22.0", "0.22.2"})


@dataclass(slots=True)
class Memory:
    """One member invocation, including its verification probe."""

    reported: bool = False


type State = PassState[Memory]


class Undetermined(Exception):
    """An input the release would read cannot be established offline."""


def is_guest(state) -> bool:
    return isinstance(state, dict) and state.get("auth_method") == ANON_AUTH_METHOD


def _nonempty(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


# Copied from hermes-agent v0.22.0 hermes_cli/auth_nous.py:96-103; changes: none beyond names.
def _migrate_stale_portal(providers: dict) -> None:
    nous = providers.get("nous")
    if not isinstance(nous, dict):
        return
    stored = (nous.get("portal_base_url") or "").strip()
    if stored and urlparse(stored).hostname in STALE_PORTAL_HOSTS:
        nous["portal_base_url"] = DEFAULT_NOUS_PORTAL_URL


# Copied from hermes-agent v0.22.0 hermes_cli/auth.py:735-784 (_empty_auth_store, _load_auth_store);
# changes: reads the overlay; a parse failure (the release copies the file to auth.json.corrupt and
# starts empty: that copy belongs to the auth store's opener) is Undetermined.
def load_store(view: HomeView) -> dict:
    if not view.exists(AUTH):
        return {"version": AUTH_STORE_VERSION, "providers": {}}
    try:
        raw = json.loads(view.read_bytes(AUTH).decode("utf-8-sig"))
    except OSError as error:
        raise Undetermined(f"{view.id} {AUTH} cannot be read") from error
    except ValueError as error:
        raise Undetermined(f"{view.id} {AUTH} does not parse") from error
    if isinstance(raw, dict) and (isinstance(raw.get("providers"), dict)
                                  or isinstance(raw.get("credential_pool"), dict)):
        raw.setdefault("providers", {})
        if isinstance(raw.get("providers"), dict):
            _migrate_stale_portal(raw["providers"])
        return raw
    if isinstance(raw, dict) and isinstance(raw.get("systems"), dict):
        systems = raw["systems"]
        providers = {"nous": systems["nous_portal"]} if "nous_portal" in systems else {}
        return {"version": AUTH_STORE_VERSION, "providers": providers,
                "active_provider": "nous" if providers else None}
    return {"version": AUTH_STORE_VERSION, "providers": {}}


def _state_in(store: dict) -> dict | None:
    providers = store.get("providers") if store else None
    state = providers.get("nous") if isinstance(providers, dict) else None
    return dict(state) if isinstance(state, dict) else None


# Copied from hermes-agent v0.22.0 hermes_cli/auth.py:517-547 (_load_global_auth_store: a malformed
# or unreadable root store reads as {}) and :826-844 (profile first, then the root per provider).
def nous_source(ctx: StepContext, launch: HomeView) -> tuple[dict | None, HomeView | None]:
    state = _state_in(load_store(launch))
    if state is not None:
        return state, launch
    if launch.is_root:
        return None, None
    try:
        root_store = load_store(ctx.root)
    except Undetermined:
        return None, None
    state = _state_in(root_store)
    return (state, ctx.root) if state is not None else (None, None)


# Copied from hermes-agent v0.22.0 hermes_cli/auth_nous.py:477-498; changes: overlay read.
def read_shared(root: HomeView) -> dict | None:
    if not root.is_file(SHARED):
        return None
    try:
        payload = json.loads(root.read_bytes(SHARED).decode("utf-8-sig"))
    except OSError, ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    tokens = _nonempty(payload.get("anon_token")) or (
        _nonempty(payload.get("access_token")) and _nonempty(payload.get("refresh_token")))
    return payload if tokens else None


# Copied from hermes-agent v0.22.0 hermes_cli/anon_auth.py:481-486.
def _identity_key(state):
    if not isinstance(state, dict):
        return None
    return state.get("anon_token") if is_guest(state) else state.get("refresh_token")


# Copied from hermes-agent v0.22.0 hermes_cli/welcome_trial.py:155-168 (_chatted_on_welcome);
# changes: the engine's read-only reader; a missing or unreadable database is no.
def chatted(view: HomeView) -> bool:
    if not view.store_exists("state.db"):
        return False
    try:
        db = view.store_reader("state.db")
        row = db.execute(
            "SELECT 1 FROM sessions s WHERE s.model = ? "
            "AND EXISTS (SELECT 1 FROM messages m WHERE m.session_id = s.id) LIMIT 1",
            (GUEST_MODEL,)).fetchone()
    except sqlite3.Error:
        return False
    return row is not None


@dataclass(frozen=True, slots=True)
class Stamp:
    """One stopped source implies one guest and shared projection, regardless of launch."""

    source: str


# Copied from hermes-agent v0.22.0 hermes_cli/welcome_trial.py:132-152 (grandfather_existing_guest)
# with hermes_cli/anon_auth.py:995-1023 (stamp_legacy_guest_claim, _save_guest_state); changes:
# evaluated for one candidate launch home, no locks (the installation is stopped).
def stamp_for(ctx: StepContext, launch: HomeView) -> Stamp | None:
    state, source = nous_source(ctx, launch)
    if not is_guest(state) or WELCOME_CLAIM_FLAG in state:
        return None
    homes = [launch] if launch.is_root else [launch, ctx.root]
    if not any(chatted(h) for h in homes):
        return None
    shared = read_shared(ctx.root)
    if shared and _identity_key(shared) != _identity_key(state):
        return None
    return Stamp(source.id)


def launch_candidates(ctx: StepContext, target: str, selection: str | None = None) -> list[HomeView]:
    """A declared launch is authoritative; never substitute another home for a missing one."""
    if selection == "default":
        return [ctx.root]
    names = roster(ctx.root, target)
    views = {h.profile: h for h in ctx.homes if not h.is_root}
    if selection is not None:
        if selection not in names or selection not in views:
            raise Undetermined("the declared Desktop profile is not available")
        return [views[selection]]
    if any(n not in views for n in names):
        raise Undetermined("a Desktop launch candidate is not available")
    return [ctx.root, *(views[n] for n in names)]


@dataclass(frozen=True, slots=True)
class Outcome:
    stamp: Stamp | None = None
    contested: bool = False
    undetermined: str | None = None


def outcome(ctx: StepContext, target: str, machine: Machine) -> Outcome:
    if target not in GRANDFATHER_TARGETS:
        return Outcome()
    if machine.hermes_env("HERMES_SHARED_AUTH_DIR"):
        return Outcome(undetermined="the shared Nous store is redirected (HERMES_SHARED_AUTH_DIR)")
    try:
        candidates = launch_candidates(ctx, target, machine.desktop_launch_profile)
        stamps = {stamp_for(ctx, launch) for launch in candidates}
    except Undetermined as error:
        return Outcome(undetermined=str(error))
    if len(stamps) > 1:
        return Outcome(contested=True)
    stamp = stamps.pop()
    if stamp is not None and stamp.source in ctx.held:
        return Outcome()
    return Outcome(stamp)
