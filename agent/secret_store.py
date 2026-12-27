"""Built-in encrypted secret store for credentials agents may use but never read.

Secrets live in ``<HERMES_HOME>/secrets/store.json.enc`` encrypted with a locally
generated Fernet key (``store.key``, 0600, or the OS keychain when
``secret_store.key_storage: keychain``). The store is profile-scoped: each profile
has its own ciphertext and key.

Agents reference a stored secret by name through the environment variable
``HERMES_SECRET_<NAME>``. The terminal and code-execution tools resolve only the
names a command or script mentions, inject them into that child's environment,
and register the values with the exact-value redactor so tool output cannot echo
them back. Values never enter tool arguments, logs, or the session database.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import uuid
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, Optional

from hermes_constants import get_hermes_home
from hermes_dir_acl import make_user_dir
from utils import atomic_write_bytes

logger = logging.getLogger(__name__)

SECRET_ENV_PREFIX = "HERMES_SECRET_"
SECRET_ENV_BACKENDS = frozenset({"local", "docker"})
REDACTION_ORIGIN = "agent-secrets"
SERVICE = "Hermes Agent secret store"

_NAME_RE = re.compile(r"^[A-Z_][A-Z0-9_]*$")
_REFERENCE_RE = re.compile(r"\bHERMES_SECRET_([A-Z][A-Z0-9_]*)\b")
_MAX_NAME_CHARS = 128

_LOCK = threading.Lock()

# fcntl is Unix-only; Windows locks a byte range with msvcrt (same shape as agent/vault_store.py).
msvcrt = None
try:
    import fcntl
except ImportError:  # pragma: no cover - platform-specific fallback
    fcntl = None
    with suppress(ImportError):
        import msvcrt


class SecretStoreError(Exception):
    """Secret store failure that is safe to surface (never contains secret values)."""


def normalize_secret_name(name: str) -> str:
    """Validate and canonicalize a secret name (the suffix after ``HERMES_SECRET_``)."""
    if not isinstance(name, str):
        raise ValueError("secret name must be a string")
    canonical = name.strip().upper()
    if not canonical:
        raise ValueError("secret name is required")
    if canonical.startswith(SECRET_ENV_PREFIX):
        raise ValueError(
            f"store the name without the {SECRET_ENV_PREFIX} prefix (use {canonical[len(SECRET_ENV_PREFIX):]!r})"
        )
    if len(canonical) > _MAX_NAME_CHARS:
        raise ValueError(f"secret name must be at most {_MAX_NAME_CHARS} characters")
    if not _NAME_RE.match(canonical):
        raise ValueError("secret name must contain only letters, digits and underscores, and not start with a digit")
    return canonical


def secret_env_name(name: str) -> str:
    """The environment variable a child reads a stored secret from."""
    return f"{SECRET_ENV_PREFIX}{normalize_secret_name(name)}"


def referenced_secret_names(text: str) -> list[str]:
    """Secret names referenced as ``HERMES_SECRET_<NAME>`` in *text*, in first-seen order."""
    if not isinstance(text, str) or SECRET_ENV_PREFIX not in text:
        return []
    seen: dict[str, None] = {}
    for match in _REFERENCE_RE.finditer(text):
        seen.setdefault(match.group(1), None)
    return list(seen)


def configured_key_storage() -> str:
    """``secret_store.key_storage``: where a NEW store's key goes (``file`` default, or ``keychain``)."""
    try:
        from hermes_cli.config import load_config_readonly

        section = load_config_readonly().get("secret_store") or {}
        value = section.get("key_storage") if isinstance(section, dict) else None
    except Exception:  # health: allow BLE001 -- a broken config must not break the store
        value = None
    return str(value or "file").strip().lower()


class SecretStore:
    """Encrypted, profile-scoped secret store under ``<HERMES_HOME>/secrets/``."""

    def __init__(self, home: Optional[Path] = None) -> None:
        self.home = Path(home).resolve(strict=False) if home is not None else Path(get_hermes_home()).resolve(strict=False)
        self._base = self.home / "secrets"
        self._store_path = self._base / "store.json.enc"
        self._key_path = self._base / "store.key"
        self._keyref_path = self._base / "store.keyref"

    # -- key / crypto ------------------------------------------------------

    def _ensure_dir(self) -> None:
        make_user_dir(self._base, mode=0o700, parents=True, exist_ok=True)
        try:
            from hermes_cli.config import _secure_dir

            _secure_dir(self._base)
        except Exception:  # health: allow BLE001 -- best-effort directory hardening
            with suppress(OSError):
                os.chmod(self._base, 0o700)

    @contextmanager
    def _locked(self):
        """Serialize read-modify-write cycles across threads and processes."""
        with _LOCK:
            self._ensure_dir()
            lock_path = self._base / ".store.lock"
            if msvcrt and (not lock_path.exists() or lock_path.stat().st_size == 0):
                lock_path.write_text(" ", encoding="utf-8")
            with open(lock_path, "r+" if msvcrt else "a+", encoding="utf-8") as fd:
                if fcntl:
                    fcntl.flock(fd, fcntl.LOCK_EX)  # ty: ignore[missing-attribute]  # Unix-only branch
                elif msvcrt:
                    fd.seek(0)
                    msvcrt.locking(fd.fileno(), msvcrt.LK_LOCK, 1)
                try:
                    yield
                finally:
                    with suppress(OSError):
                        if fcntl:
                            fcntl.flock(fd, fcntl.LOCK_UN)  # ty: ignore[missing-attribute]  # Unix-only branch
                        elif msvcrt:
                            fd.seek(0)
                            msvcrt.locking(fd.fileno(), msvcrt.LK_UNLCK, 1)

    def _fernet(self):
        from cryptography.fernet import Fernet

        return Fernet(self._key())

    def _has_ciphertext(self) -> bool:
        return self._store_path.exists() and self._store_path.stat().st_size > 0

    def _new_ref(self) -> dict[str, Any]:
        return {
            "storage": "keychain",
            "service": SERVICE,
            "account": f"secrets-{uuid.uuid4().hex}",
            "store_dir": str(self._base.resolve()),
        }

    def _read_ref(self) -> Optional[dict[str, Any]]:
        try:
            data = json.loads(self._keyref_path.read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as exc:
            raise SecretStoreError(f"{self._keyref_path.name} is unreadable ({type(exc).__name__})") from exc
        if not isinstance(data, dict) or data.get("storage") != "keychain" or not data.get("account"):
            raise SecretStoreError(f"{self._keyref_path.name} does not describe a keychain entry")
        return data

    def _key(self) -> bytes:
        from agent import vault_keychain as kc

        self._ensure_dir()
        if self._key_path.exists():
            with suppress(OSError):
                os.chmod(self._key_path, 0o600)
            return self._key_path.read_bytes().strip()
        ref = self._read_ref()
        if ref is not None:
            try:
                key = kc.load_key(ref)
            except kc.KeychainUnavailable as exc:
                key, why = None, f"the OS keychain is not reachable here: {exc}"
            else:
                why = f"the keychain entry {ref.get('service')!r} / {ref['account']!r} is gone"
            if key:
                return key
        else:
            why = f"{self._key_path.name} is missing"
        if self._has_ciphertext():
            raise SecretStoreError(self._missing_key_message(why))
        return self._create_key()

    def _missing_key_message(self, why: str) -> str:
        return (
            f"The secret store key could not be found ({why}). store.json.enc in {self._base} was left "
            "untouched. Restore the key, or delete store.json.enc to start over (its secrets are lost)."
        )

    def _create_key(self) -> bytes:
        from cryptography.fernet import Fernet

        from agent import vault_keychain as kc

        key = Fernet.generate_key()
        if configured_key_storage() == "keychain":
            ref = self._new_ref()
            try:
                kc.store_key(ref, key)
                kc.write_ref(self._keyref_path, ref)
            except (kc.KeychainUnavailable, OSError) as exc:
                logger.warning("secret_store.key_storage is keychain, but %s; using %s instead", exc, self._key_path)
                with suppress(Exception):
                    kc.delete_key(ref)
            else:
                return key
        kc.remove_file(self._keyref_path)
        self._write_key_file(key)
        return key

    def _write_key_file(self, key: bytes) -> None:
        atomic_write_bytes(self._key_path, key, mode=0o600, fsync_dir=True)

    def key_location(self) -> dict[str, Any]:
        """Where this store's key lives (never the key itself)."""
        ref = self._read_ref()
        if self._key_path.exists():
            where: dict[str, Any] = {"storage": "file", "path": str(self._key_path)}
            if ref is not None:
                where["keychain_entry_left"] = ref["account"]
            return where
        return dict(ref) if ref else {"storage": "none", "path": str(self._key_path)}

    # -- persistence -------------------------------------------------------

    def _read_all(self) -> dict[str, str]:
        if not self._store_path.exists():
            return {}
        blob = self._store_path.read_bytes()
        if not blob:
            return {}
        from cryptography.fernet import InvalidToken

        try:
            raw = self._fernet().decrypt(blob)
        except InvalidToken as exc:
            raise SecretStoreError("the secret store could not be decrypted (key mismatch or corruption)") from exc
        try:
            data = json.loads(raw.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise SecretStoreError("the secret store is corrupted (invalid JSON)") from exc
        if not isinstance(data, dict):
            raise SecretStoreError("the secret store is corrupted (unexpected shape)")
        secrets = data.get("secrets", {})
        if not isinstance(secrets, dict) or any(
            not isinstance(key, str) or not isinstance(value, str) for key, value in secrets.items()
        ):
            raise SecretStoreError("the secret store is corrupted (unexpected shape)")
        return dict(secrets)

    def _write_all(self, secrets: dict[str, str]) -> None:
        self._ensure_dir()
        payload = json.dumps({"version": 1, "secrets": secrets}).encode("utf-8")
        blob = self._fernet().encrypt(payload)
        atomic_write_bytes(self._store_path, blob, mode=0o600, fsync_dir=True)

    # -- public API --------------------------------------------------------

    def set(self, name: str, value: str) -> None:
        """Create or replace a secret."""
        name = normalize_secret_name(name)
        if not isinstance(value, str) or value == "":
            raise ValueError("secret value must be a non-empty string")
        try:
            with self._locked():
                secrets = self._read_all()
                secrets[name] = value
                self._write_all(secrets)
        except SecretStoreError:
            raise
        except Exception:  # health: allow BLE001 -- writer errors may embed the value
            raise SecretStoreError(f"could not store secret {name!r}") from None
        finally:
            del value

    def get(self, name: str) -> Optional[str]:
        """Return the secret value, or None when absent."""
        name = normalize_secret_name(name)
        with self._locked():
            return self._read_all().get(name)

    def delete(self, name: str) -> bool:
        """Remove a secret; True when it existed."""
        name = normalize_secret_name(name)
        with self._locked():
            secrets = self._read_all()
            if name not in secrets:
                return False
            del secrets[name]
            self._write_all(secrets)
            return True

    def names(self) -> list[str]:
        """Sorted secret names (never values)."""
        with self._locked():
            return sorted(self._read_all())

    def snapshot(self) -> dict[str, str]:
        """All secrets from one locked read (server-side use only)."""
        with self._locked():
            return self._read_all()

    def resolve_names(self, names: list[str]) -> dict[str, str]:
        """Resolve *names* together; raise a value-free error when any is missing."""
        canonical = [normalize_secret_name(name) for name in names]
        with self._locked():
            secrets = self._read_all()
        missing = [name for name in canonical if name not in secrets]
        if missing:
            available = ", ".join(sorted(secrets)) or "none"
            raise SecretStoreError(f"no stored secret named {missing[0]!r} (available: {available})")
        return {name: secrets[name] for name in canonical}

    def publish_for_redaction(self, values: dict[str, str]) -> None:
        """Register values with the exact-value redactor for this profile."""
        from agent.redact_secret_sources import MIN_KNOWN_SECRET_CHARS, publish_secret_source_values

        publish_secret_source_values(
            self.home,
            values,
            origin=REDACTION_ORIGIN,
            min_chars=MIN_KNOWN_SECRET_CHARS,
            force=True,
        )


def get_secret_store() -> SecretStore:
    """The active profile's built-in secret store."""
    return SecretStore()


def resolve_secret_env(text: str, *, env_type: str | None = None) -> dict[str, str]:
    """Environment variables for the stored secrets *text* references.

    Returns ``{}`` when *text* mentions no ``HERMES_SECRET_<NAME>`` reference.
    Raises :class:`SecretStoreError` when a referenced name is not stored or when
    *env_type* names a terminal backend that cannot receive stored secrets.
    """
    names = referenced_secret_names(text)
    if not names:
        return {}
    store = get_secret_store()
    values = store.resolve_names(names)
    if env_type is not None and env_type not in SECRET_ENV_BACKENDS:
        raise SecretStoreError(
            f"Stored secrets are not supported on the {env_type} terminal backend; use the local or Docker backend."
        )
    env = {secret_env_name(name): value for name, value in values.items()}
    store.publish_for_redaction(env)
    return env
