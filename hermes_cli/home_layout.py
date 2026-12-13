"""Pure, immutable store-path layout for one Hermes home (#151791 Step 10).

Declares every config, secret, durable data, evictable cache/scratch, runtime, and root-shared
path in ONE owner (:class:`HomeLayout`).

Design invariants:
- **Zero I/O on construction:** creating a ``HomeLayout`` never calls ``mkdir``, never touches
  disk, and never resurrects a deleted/tombstoned named profile. Use :meth:`initialize` when
  a caller explicitly wants the directory skeleton created.
- **Logical spelling preserved:** :attr:`home` keeps the caller/env path as spelled (including
  operator-owned symlinks); use :attr:`home_key` for canonical equality/cache keys so symlinked
  homes never suffer dual-key mismatches or broken containment checks.
- **Explicit store categories:** config/secrets, durable user data, evictable cache/scratch,
  and runtime/root-shared paths are separated so cache sweeps never touch durable user state.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Optional

from hermes_cli.home_data_layout import PROXY_TOKEN_FILE
from hermes_constants import (
    CONNECTOR_DOWNLOADS_SUBDIR,
    assert_named_profile_home_live,
    get_default_hermes_root,
    get_hermes_dir,
    get_hermes_home,
    get_scratch_dir,
    hermes_home_key,
    profile_name_for_home,
    profile_tombstone_path,
)

if TYPE_CHECKING:
    from hermes_cli.config_store import ConfigStore

PathLike = str | os.PathLike[str]


@dataclass(frozen=True)
class HomeLayout:
    """Single source of truth for every path inside one Hermes home."""

    home: Path

    REQUIRED_SUBDIRS: ClassVar[tuple[str, ...]] = (
        "cron",
        "sessions",
        "logs",
        "logs/curator",
        "memories",
        "pairing",
        "hooks",
        "image_cache",
        "audio_cache",
        "skills",
    )
    MANAGED_REQUIRED_SUBDIRS: ClassVar[tuple[str, ...]] = (
        "cron",
        "sessions",
        "logs",
        "memories",
    )

    # Canonical (new_subpath, legacy_old_name) pairs resolved via ``get_hermes_dir``.
    LEGACY_DIR_PAIRS: ClassVar[dict[str, tuple[str, str]]] = {
        "images": ("cache/images", "image_cache"),
        "audio": ("cache/audio", "audio_cache"),
        "videos": ("cache/videos", "video_cache"),
        "documents": ("cache/documents", "document_cache"),
        "screenshots": ("cache/screenshots", "browser_screenshots"),
        "web": ("cache/web", "web_cache"),
        "exec": ("cache/exec", "exec_spill"),
        "delegation": ("cache/delegation", "delegation_cache"),
        "piper_voices": ("cache/piper-voices", "piper_voices_cache"),
        "pairing": ("platforms/pairing", "pairing"),
        "whatsapp_session": ("platforms/whatsapp/session", "whatsapp/session"),
        "whatsapp_cloud_media": ("platforms/whatsapp_cloud/media", "whatsapp_cloud/media"),
        "matrix_store": ("platforms/matrix/store", "matrix/store"),
    }
    MEDIA_CACHE_KEYS: ClassVar[tuple[str, ...]] = (
        "images",
        "audio",
        "videos",
        "documents",
        "screenshots",
    )

    def __post_init__(self) -> None:
        if not isinstance(self.home, Path):
            object.__setattr__(self, "home", Path(self.home))

    # ---- Factories (pure, zero I/O) ----------------------------------------------------------

    @classmethod
    def active(cls) -> HomeLayout:
        """Layout for the active Hermes home (respects ``HERMES_HOME`` and context overrides)."""
        return cls(get_hermes_home())

    @classmethod
    def root(cls, *, home: Optional[PathLike] = None) -> HomeLayout:
        """Layout for the root Hermes home (``~/.hermes`` or custom installation root)."""
        return cls(get_default_hermes_root(home=None if home is None else Path(home)))

    @classmethod
    def for_home(cls, home: PathLike) -> HomeLayout:
        """Layout for an explicit *home* directory (preserves logical symlink spelling)."""
        return cls(Path(home))

    @classmethod
    def for_profile(cls, name: str, *, root: Optional[PathLike] = None) -> HomeLayout:
        """Layout for profile *name* (``"default"`` resolves to the root home).

        Validates *name* via :mod:`hermes_cli.profiles` so path traversal or invalid profile ids
        always fail closed with ``ValueError``.
        """
        from hermes_cli.profiles import (
            _PROFILE_ID_RE,
            _invalid_profile_name_error,
            get_profile_dir,
            normalize_profile_name,
        )

        if root is None:
            return cls(get_profile_dir(name))
        canon = normalize_profile_name(name)
        root_path = Path(root)
        if canon == "default":
            return cls(root_path)
        if not _PROFILE_ID_RE.match(canon):
            raise _invalid_profile_name_error(canon)
        return cls(root_path / "profiles" / canon)

    # ---- Identity & scope --------------------------------------------------------------------

    @property
    def home_key(self) -> str:
        """Canonical string key for caches/equality (separate from logical :attr:`home`)."""
        return hermes_home_key(self.home)

    @property
    def root_home(self) -> Path:
        """Installation root home that owns this home (or ``self.home`` when standalone)."""
        return get_default_hermes_root(home=self.home)

    @property
    def profile_name(self) -> Optional[str]:
        """Canonical profile id (``"default"`` for the root home, ``<name>`` for a named profile,
        or ``None`` for an unrelated standalone path)."""
        return profile_name_for_home(self.home)

    @property
    def is_named_profile(self) -> bool:
        """Whether this home is a non-default named profile (``<root>/profiles/<name>``)."""
        name = self.profile_name
        return name is not None and name != "default"

    @property
    def tombstone_file(self) -> Path:
        return profile_tombstone_path(self.home)

    # ---- 1. Config & secrets -----------------------------------------------------------------

    @property
    def config_file(self) -> Path:
        return self.home / "config.yaml"

    @property
    def env_file(self) -> Path:
        return self.home / ".env"

    @property
    def op_env_file(self) -> Path:
        return self.home / ".op.env"

    @property
    def auth_file(self) -> Path:
        return self.home / "auth.json"

    @property
    def soul_file(self) -> Path:
        return self.home / "SOUL.md"

    @property
    def proxy_token_file(self) -> Path:
        return self.home / PROXY_TOKEN_FILE

    @property
    def backups_dir(self) -> Path:
        return self.home / "backups"

    @property
    def config_backups_dir(self) -> Path:
        return self.home / "backups" / "config"

    @property
    def vault_dir(self) -> Path:
        return self.home / "vault"

    @property
    def mcp_tokens_dir(self) -> Path:
        return self.home / "mcp-tokens"

    # ---- 2. Durable user data ----------------------------------------------------------------

    @property
    def state_db(self) -> Path:
        return self.home / "state.db"

    @property
    def sessions_dir(self) -> Path:
        return self.home / "sessions"

    @property
    def memories_dir(self) -> Path:
        return self.home / "memories"

    @property
    def skills_dir(self) -> Path:
        return self.home / "skills"

    @property
    def plugins_dir(self) -> Path:
        return self.home / "plugins"

    @property
    def skins_dir(self) -> Path:
        return self.home / "skins"

    @property
    def hooks_dir(self) -> Path:
        return self.home / "hooks"

    @property
    def cron_dir(self) -> Path:
        return self.home / "cron"

    @property
    def webapp_dir(self) -> Path:
        return self.home / "webapp"

    @property
    def browser_profile_dir(self) -> Path:
        return self.home / "browser-profile"

    @property
    def sticker_cache_file(self) -> Path:
        return self.home / "sticker_cache.json"

    # ---- 3. Evictable cache & scratch (legacy-dir aware) -------------------------------------

    @property
    def cache_dir(self) -> Path:
        return self.home / "cache"

    def scratch_dir(self, *, prune: bool = False) -> Path:
        """Ephemeral scratch directory under ``cache/scratch``.

        Pure when ``prune=False`` (zero I/O); pass ``prune=True`` to create and prune stale
        entries via :func:`hermes_constants.get_scratch_dir`.
        """
        if prune:
            return get_scratch_dir(self.home, prune=True)
        return self.home / "cache" / "scratch"

    def dir_for(self, key: str) -> Path:
        """Resolve a legacy-paired store from :attr:`LEGACY_DIR_PAIRS` via ``get_hermes_dir``."""
        new_subpath, old_name = self.LEGACY_DIR_PAIRS[key]
        return get_hermes_dir(new_subpath, old_name, home=self.home)

    def media_cache_dirs(self) -> tuple[Path, ...]:
        """All host media cache directories (images, audio, videos, documents, screenshots)."""
        return tuple(self.dir_for(key) for key in self.MEDIA_CACHE_KEYS)

    @property
    def image_cache_dir(self) -> Path:
        return self.dir_for("images")

    @property
    def audio_cache_dir(self) -> Path:
        return self.dir_for("audio")

    @property
    def video_cache_dir(self) -> Path:
        return self.dir_for("videos")

    @property
    def document_cache_dir(self) -> Path:
        return self.dir_for("documents")

    @property
    def screenshot_cache_dir(self) -> Path:
        return self.dir_for("screenshots")

    @property
    def web_cache_dir(self) -> Path:
        return self.dir_for("web")

    @property
    def exec_cache_dir(self) -> Path:
        return self.dir_for("exec")

    @property
    def delegation_cache_dir(self) -> Path:
        return self.dir_for("delegation")

    @property
    def pairing_dir(self) -> Path:
        return self.dir_for("pairing")

    @property
    def whatsapp_session_dir(self) -> Path:
        return self.dir_for("whatsapp_session")

    @property
    def matrix_store_dir(self) -> Path:
        return self.dir_for("matrix_store")

    # ---- 4. Runtime & root-shared ------------------------------------------------------------

    @property
    def logs_dir(self) -> Path:
        return self.home / "logs"

    @property
    def curator_logs_dir(self) -> Path:
        return self.home / "logs" / "curator"

    @property
    def runtime_dir(self) -> Path:
        return self.home / "runtime"

    @property
    def connector_downloads_dir(self) -> Path:
        return self.home / CONNECTOR_DOWNLOADS_SUBDIR

    @property
    def profiles_dir(self) -> Path:
        """Root-shared ``<root>/profiles`` directory (never nested inside a named profile)."""
        return self.root_home / "profiles"

    # ---- Composed owners & explicit initialization -------------------------------------------

    def config_store(self) -> ConfigStore:
        """Return a :class:`ConfigStore` bound to this home."""
        from hermes_cli.config_store import ConfigStore

        return ConfigStore.for_home(self.home)

    def initialize(self, ensured: Optional[set[str]] = None) -> None:
        """Explicitly create and secure the directory skeleton for this home.

        Checks named-profile tombstones before memo lookup so a retired profile is never
        silently recreated.
        """
        assert_named_profile_home_live(self.home)
        key = str(self.home)
        if ensured is not None and key in ensured and self.home.is_dir():
            return
        from hermes_cli.config_home import initialize_home

        initialize_home(self.home, self.REQUIRED_SUBDIRS, ensured if ensured is not None else set())
