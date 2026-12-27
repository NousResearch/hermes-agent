"""Pure, immutable store-path layout for one Hermes home (#151791 Step 10).

Declares config, credential/platform-store, durable data, evictable cache/scratch, runtime, and
root-shared paths on one value object (:class:`HomeLayout`). Callers migrate onto it incrementally
behind existing compatibility facades.

Design invariants:
- **Zero I/O on construction:** creating a ``HomeLayout`` never calls ``mkdir``, never touches
  disk, and never resurrects a deleted/tombstoned named profile. Use :meth:`initialize` when
  a caller explicitly wants the directory skeleton created.
- **Logical spelling preserved:** :attr:`home` keeps the caller/env path as spelled (including
  operator-owned symlinks); use :attr:`home_key` for canonical equality/cache keys so symlinked
  homes never suffer dual-key mismatches or broken containment checks.
- **Strict cache-vs-credential separation:** :attr:`CACHE_DIR_PAIRS` contains ONLY evictable
  caches; credential/platform stores live separately in :attr:`PLATFORM_STORE_PAIRS` so cache
  sweeps can never touch pairing approvals or messaging sessions.
- **Late module lookup:** resolves :mod:`hermes_constants` helpers at call time rather than
  capturing them on import so test monkeypatches and partial-update imports stay safe.
"""

from __future__ import annotations

import enum
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Optional

import hermes_constants
from hermes_cli.config_home import MANAGED_REQUIRED_SUBDIRS as _MANAGED_REQUIRED_SUBDIRS
from hermes_cli.home_data_layout import PROXY_TOKEN_FILE

PathLike = str | os.PathLike[str]


class ProfileState(str, enum.Enum):
    """On-disk lifecycle state of a Hermes home or named profile directory."""

    LIVE = "live"
    ABSENT = "absent"
    SHELL = "shell"
    RETIRED = "retired"
    DELETE_INCOMPLETE = "delete_incomplete"
    RETIRED_SHELL = "retired_shell"


@dataclass(frozen=True)
class HomeLayout:
    """Immutable store-path layout for one Hermes home."""

    home: Path
    _explicit_root: Optional[Path] = field(default=None, repr=False, compare=False)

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
    MANAGED_REQUIRED_SUBDIRS: ClassVar[tuple[str, ...]] = _MANAGED_REQUIRED_SUBDIRS

    # Evictable cache directories resolved via ``get_hermes_dir(new_subpath, old_name)``.
    # INVARIANT: must NEVER include any credential or protected store from ``home_data_layout``.
    CACHE_DIR_PAIRS: ClassVar[dict[str, tuple[str, str]]] = {
        "images": ("cache/images", "image_cache"),
        "audio": ("cache/audio", "audio_cache"),
        "videos": ("cache/videos", "video_cache"),
        "documents": ("cache/documents", "document_cache"),
        "screenshots": ("cache/screenshots", "browser_screenshots"),
        "web": ("cache/web", "web_cache"),
        "exec": ("cache/exec", "exec_spill"),
        "delegation": ("cache/delegation", "delegation_cache"),
        "piper_voices": ("cache/piper-voices", "piper_voices_cache"),
    }
    # Durable platform/credential stores resolved via ``get_hermes_dir(new_subpath, old_name)``.
    PLATFORM_STORE_PAIRS: ClassVar[dict[str, tuple[str, str]]] = {
        "pairing": ("platforms/pairing", "pairing"),
        "whatsapp_session": ("platforms/whatsapp/session", "whatsapp/session"),
        "whatsapp_cloud_media": ("platforms/whatsapp_cloud/media", "whatsapp_cloud/media"),
        "matrix_store": ("platforms/matrix/store", "matrix/store"),
    }
    LEGACY_DIR_PAIRS: ClassVar[dict[str, tuple[str, str]]] = {
        **CACHE_DIR_PAIRS,
        **PLATFORM_STORE_PAIRS,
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
        if self._explicit_root is not None and not isinstance(self._explicit_root, Path):
            object.__setattr__(self, "_explicit_root", Path(self._explicit_root))

    # ---- Factories (pure, zero I/O) ----------------------------------------------------------

    @classmethod
    def active(cls) -> HomeLayout:
        """Layout for the active Hermes home (respects ``HERMES_HOME`` and context overrides)."""
        return cls(hermes_constants.get_hermes_home())

    @classmethod
    def root(cls, *, home: Optional[PathLike] = None) -> HomeLayout:
        """Layout for the root Hermes home (``~/.hermes`` or custom installation root)."""
        resolved_root = hermes_constants.get_default_hermes_root(
            home=None if home is None else Path(home)
        )
        return cls(resolved_root, _explicit_root=resolved_root)

    @classmethod
    def for_home(cls, home: PathLike) -> HomeLayout:
        """Layout for an explicit *home* directory (preserves logical symlink spelling)."""
        return cls(home if isinstance(home, Path) else Path(home))

    @classmethod
    def for_profile(cls, name: str, *, root: Optional[PathLike] = None) -> HomeLayout:
        """Layout for profile *name* (``"default"`` resolves to the root home).

        Delegates name normalization and fail-closed validation to
        :func:`hermes_cli.profiles.get_profile_dir` so profile rules have one owner.
        """
        from hermes_cli.profiles import get_profile_dir, normalize_profile_name

        resolved = get_profile_dir(name)
        if root is None:
            return cls(resolved)
        root_path = Path(root)
        target = (
            root_path
            if normalize_profile_name(name) == "default"
            else root_path / "profiles" / resolved.name
        )
        return cls(target, _explicit_root=root_path)

    # ---- Identity & scope --------------------------------------------------------------------

    @property
    def home_key(self) -> str:
        """Canonical string key for caches/equality (separate from logical :attr:`home`)."""
        return hermes_constants.hermes_home_key(self.home)

    @property
    def root_home(self) -> Path:
        """Installation root home that owns this home (or ``self.home`` when standalone)."""
        if self._explicit_root is not None:
            return self._explicit_root
        return hermes_constants.get_default_hermes_root(home=self.home)

    @property
    def profile_name(self) -> Optional[str]:
        """Canonical profile id (``"default"`` for the root home, ``<name>`` for a named profile,
        or ``None`` for an unrelated standalone path)."""
        if self._explicit_root is not None and (
            hermes_constants.hermes_home_key(self.home)
            == hermes_constants.hermes_home_key(self._explicit_root)
        ):
            return "default"
        return hermes_constants.profile_name_for_home(self.home)

    @property
    def is_named_profile(self) -> bool:
        """Whether this home is a non-default named profile (``<root>/profiles/<name>``)."""
        name = self.profile_name
        return name is not None and name != "default"

    @property
    def tombstone_file(self) -> Path:
        return hermes_constants.profile_tombstone_path(self.home)

    # ---- 1. Config, secrets & platform credential stores ------------------------------------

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
        return self.backups_dir / "config"

    @property
    def vault_dir(self) -> Path:
        return self.home / "vault"

    @property
    def secrets_dir(self) -> Path:
        return self.home / "secrets"

    @property
    def mcp_tokens_dir(self) -> Path:
        return self.home / "mcp-tokens"

    @property
    def pairing_dir(self) -> Path:
        return self.dir_for("pairing")

    @property
    def whatsapp_session_dir(self) -> Path:
        return self.dir_for("whatsapp_session")

    @property
    def matrix_store_dir(self) -> Path:
        return self.dir_for("matrix_store")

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
            return hermes_constants.get_scratch_dir(self.home, prune=True)
        return self.home / "cache" / "scratch"

    def dir_for(self, key: str) -> Path:
        """Resolve a legacy-paired store from :attr:`LEGACY_DIR_PAIRS` via ``get_hermes_dir``."""
        new_subpath, old_name = self.LEGACY_DIR_PAIRS[key]
        return hermes_constants.get_hermes_dir(new_subpath, old_name, home=self.home)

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
        return self.home / hermes_constants.CONNECTOR_DOWNLOADS_SUBDIR

    @property
    def profiles_dir(self) -> Path:
        """Root-shared ``<root>/profiles`` directory (never nested inside a named profile)."""
        return self.root_home / "profiles"

    # ---- Explicit state & initialization -----------------------------------------------------

    def profile_state(self) -> ProfileState:
        """Read-only classification of this home's on-disk lifecycle state (never creates dirs)."""
        if not self.is_named_profile:
            return ProfileState.LIVE if self.home.is_dir() else ProfileState.ABSENT
        deleted = hermes_constants.named_profile_is_deleted(self.home)
        if not self.home.is_dir():
            return ProfileState.RETIRED if deleted else ProfileState.ABSENT
        if not deleted:
            return (
                ProfileState.LIVE
                if hermes_constants.named_profile_has_identity(self.home)
                else ProfileState.SHELL
            )
        if hermes_constants.named_profile_delete_incomplete(self.home):
            return ProfileState.DELETE_INCOMPLETE
        return ProfileState.RETIRED_SHELL

    def initialize(self, ensured: Optional[set[str]] = None) -> None:
        """Explicitly create and secure the directory skeleton for this home.

        Checks named-profile tombstones before memo lookup so a retired profile is never
        silently recreated.
        """
        hermes_constants.assert_named_profile_home_live(self.home)
        key = str(self.home)
        if ensured is not None and key in ensured and self.home.is_dir():
            return
        from hermes_cli.config_home import initialize_home

        initialize_home(
            self.home,
            self.REQUIRED_SUBDIRS,
            ensured if ensured is not None else set(),
            managed_subdirs=self.MANAGED_REQUIRED_SUBDIRS,
        )
