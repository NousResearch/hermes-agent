"""Root-only first-install probe and raw config write. No system discovery or marker access."""

import json
import re
import sqlite3

from ruamel.yaml.error import YAMLError

from hermes_upgrade.engine.api import EntryInfo, HomeView, UpgradeError
from hermes_upgrade.lib import effective_config, envfile
from hermes_upgrade.lib.release_data import defaults
from hermes_upgrade.lib.writers import config, since
from hermes_upgrade.passes.seed_profile_env_memory import roster
from hermes_upgrade.passes.welcome_guest_memory import AUTH, SHARED, State

from .user_keys import user_keys

CONFIG = "config.yaml"
LEVEL_INPUTS = (CONFIG, "state.db", AUTH, ".env")


# Copied from hermes-agent v0.22.0 hermes_cli/install_state.py:466-479; changes: overlay, size cap from :29.
def _read(root: HomeView, path: str) -> bytes:
    if not root.is_file(path):
        return b""
    info = root.info(path)
    if info and info.size is not None and info.size > 1 << 20:
        raise ValueError("oversized installation evidence")
    data = root.read_bytes(path)
    data.decode("utf-8-sig")
    return data


# See also v0.22.0 agent/secret_scope.py:258-295: escapes preserve nonempty quoted bodies.
# Copied from hermes-agent v0.22.0 agent/secret_scope.py:335-347; changes: retain only truthiness.
def _legacy_keys(raw: bytes) -> dict[str, bool]:
    keys = {}
    for line in raw.decode("utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.removeprefix("export ").partition("=")
        if not sep or not key.strip():
            continue
        value = value.strip()
        keys[key.strip()] = bool(value and not re.fullmatch(r"(?:''|\"\")\s*(?:#.*)?", value))
    return keys


# See also v0.22.0 hermes_cli/config.py:4044-4082,4136-4150; never execute plugin code.
# Copied from hermes-agent v0.22.0 hermes_cli/config.py:4180-4216; changes: user manifests via overlay.
def _manifest_key(root: HomeView, target: str, keys: set[str]) -> bool:
    for parent in ("plugins/platforms", "plugins"):
        if not root.is_dir(parent):
            continue
        for folder in root.iterdir(parent):
            name = folder.rsplit("/", 1)[-1]
            if not root.is_dir(folder) or (name.startswith("__") and name.endswith("__")):
                continue
            for ext in ("yaml", "yml"):
                path = f"{folder}/plugin.{ext}"
                if root.is_file(path):
                    break
            else:
                continue
            try:
                manifest = config.load(target, root.read_bytes(path))
            except OSError, ValueError, YAMLError:
                continue
            if parent == "plugins" and manifest.get("kind") != "platform":
                continue
            for field in ("requires_env", "optional_env"):
                for entry in manifest.get(field) or []:
                    meta = entry if isinstance(entry, dict) else {"name": entry}
                    category = meta.get("category") or "messaging"
                    if (isinstance(meta.get("name"), str) and meta["name"] in keys
                            and category in ("provider", "tool", "messaging", "skill")):
                        return True
    return False


# See also v0.23.6 agent/secret_scope.py:351-355: raw bindings without interpolation.
# Copied from hermes-agent v0.22.0 hermes_cli/install_state.py:394-410; changes: target-specific tokenizer.
def _key(root: HomeView, target: str) -> bool:
    raw = _read(root, ".env")
    if since(target, "0.23.6"):
        values = {b.name: bool(b.raw) for b in envfile.bindings(raw, target) if b.raw is not None}
    else:
        values = _legacy_keys(raw)
    keys = {k for k, v in values.items() if v and k != "HERMES_ANON_API_SECRET"}
    return bool(keys) and (not keys.isdisjoint(user_keys(target)) or _manifest_key(root, target, keys))


# See also v0.22.0 hermes_cli/install_state.py:351-360; unreadable evidence also blocks the latch.
# Copied from hermes-agent v0.22.0 hermes_cli/install_state.py:412-429; changes: read through overlay.
def _login(root: HomeView) -> bool:
    for path in (AUTH, SHARED, "nous_auth.json"):
        if not root.is_file(path):
            continue
        store = json.loads(_read(root, path).decode("utf-8-sig"))
        if not isinstance(store, dict):
            continue
        providers = store.get("providers")
        if store.get("active_provider") or (isinstance(providers, dict) and any(providers.values())):
            return True
        if store.get("auth_method") or store.get("anon_token") or store.get("refresh_token"):
            return True
        pool = store.get("credential_pool")
        rows = (row for rows in (pool.values() if isinstance(pool, dict) else ()) if isinstance(rows, list)
                for row in rows if isinstance(row, dict))
        if any(str(row.get("source", "")).split(":", 1)[0] == "manual" for row in rows):
            return True
    return False


# From v0.23.3 the persistence reader runs the same queries (v1.0.2
# persistence/sqlite/conversation/messages.py:803-809).
# Copied from hermes-agent v0.22.0 hermes_cli/install_state.py:432-452; changes: engine reader.
def _messages(root: HomeView) -> bool:
    if not root.store_exists("state.db"):
        return False
    try:
        db = root.store_reader("state.db")
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='messages'").fetchone():
            return False
        return db.execute("SELECT 1 FROM messages LIMIT 1").fetchone() is not None
    except sqlite3.OperationalError as exc:
        if getattr(exc, "sqlite_errorname", "") in ("SQLITE_BUSY", "SQLITE_LOCKED"):
            return False
        raise


# See also v0.22.0 hermes_cli/install_state.py:92-102,324-398,455-463: only this installation,
# no OS marker, shared effective reader and live roster. Unknown never permits publication.
# Copied from hermes-agent v0.22.0 hermes_cli/onboarding_run.py:32-51; changes: single root, no marker.
def pending(work: None, state: State) -> bool:
    if state.key != CONFIG:
        return False
    root, target = state.ctx.root, state.target
    # Levels (docs/ROUTINES.md): a store newer than the target is not evidence the target's probe
    # can read, so it never authorizes the latch (a fresh 1.0.2 install has no config.yaml).
    if any(state.ctx.evidence.later_than(root.id, datum, target) for datum in LEVEL_INPUTS):
        return False
    try:
        data = config.load(target, _read(root, CONFIG))
        # The tag's no-defaults reader (HI-11): `agent: 1` or any other unrelated section is never
        # coerced, and only a bool vetoes the fresh branch; a string (also one naming an unset
        # variable, UNRESOLVED here) is not a bool. A non-file backend is not reproducible: unknown.
        effective = effective_config.read_home_user(target, root, state.machine)
        if effective is effective_config.NOT_REPRODUCIBLE:
            return False
        if isinstance(effective_config.lookup(effective, "onboarding.run"), bool):
            return False
        if effective_config.lookup(data, "onboarding.run") is False or roster(root, target):
            return False
        provider = effective_config.lookup(data, "model.provider")
        if isinstance(provider, str) and provider.strip() not in ("", "auto"):
            return False
        return not (_key(root, target) or _login(root) or _messages(root))
    except OSError, ValueError, YAMLError, sqlite3.Error:
        return False


# See also v1.0.1 hermes_cli/onboarding_run.py:77-115; config migration owns first-stamp adoption.
# Copied from hermes-agent v0.22.0 hermes_cli/onboarding_run.py:41-67; changes: raw config image only.
def run(work: None, state: State) -> None:
    if not pending(work, state):
        return
    root, target, machine = state.ctx.root, state.target, state.machine
    original = _read(root, CONFIG)
    data = config.load(target, original)
    if not isinstance(data.get("onboarding"), dict):
        data["onboarding"] = {}
    data["onboarding"]["run"] = True
    info = root.info(CONFIG)
    if info is None and since(target, "1.0.1"):
        data["_config_version"] = defaults(target)["_config_version"]
    image = config.save(target, data, original, raw=True, platform=machine.platform,
                        old=info.mode if info else None, umask=machine.umask)
    try:
        root.write_bytes(CONFIG, image.data)
        if image.mode is not None:
            root.chmod(CONFIG, image.mode)
    except UpgradeError:
        raise  # engine safety checks are not the release's I/O failures
    except Exception:
        # v0.22.0 hermes_cli/free_tier_bootstrap.py:202-215: the bootstrap catches a failed latch,
        # logs it and goes on to settlement and grandfathering (the auth member, untouched here);
        # the next boot tries again. Nothing is published, earlier staged edits are kept.
        _restore(root, CONFIG, info, original)
        state.stop("onboarding-latch-first-install", "config.yaml could not be written; first-install "
                   "onboarding was not recorded (Hermes tries again at the next desktop start).")
    state.ctx.owe("external", "First-install onboarding was enabled. The trial reservation is outside "
                  "the installation and was not written.")


# A fresh stage (new identity) is discarded, an existing one gets its bytes and mode back.
# Original: undo a failed publication without discarding an earlier pass's staged edit.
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
