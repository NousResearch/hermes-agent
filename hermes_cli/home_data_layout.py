"""Machine-specific state excluded from portable home transfers."""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from hermes_constants import get_default_hermes_root

# Dependency generations, downloaded tools, and partial transfers belong to this machine.
PM_RUNTIME_ROOT_DIRS = frozenset({"installs", "tools", "cache"})

# Owned by the host, not the agent, and only at the Hermes root: Hermes Cloud's recovery state (which the agent
# may not be able to read) and a volume's lost+found/. Backups and clone-all leave them out; imports skip them.
HOST_MANAGED_ROOT_DIRS = frozenset({"portal-recovery", "lost+found"})

# Frozen copies of provider plugins that Hermes processes import from (``providers.plugin_reload``), as path parts
# relative to the Hermes root: one directory per process, live or left by a crash, rebuilt from ``plugins/``.
PROVIDER_PLUGIN_SNAPSHOT_PARTS = ("runtime", "provider-plugins")


def provider_plugin_snapshot_dir(directory: str, names: Iterable[str], home: Path) -> set[str]:
    """For a copytree ignore walking *home*: the snapshot dir when *directory* is ``<home>/runtime``."""
    parent, leaf = PROVIDER_PLUGIN_SNAPSHOT_PARTS
    if leaf not in names:
        return set()
    try:
        return {leaf} if Path(directory).resolve() == Path(home).resolve() / parent else set()
    except (OSError, ValueError):
        return set()

# Bitwarden / 1Password secret-value caches and the Photon sidecar auth token, as POSIX paths relative to
# a home. They sit at its top, where a sandbox can hide a file by path (a writable folder above a hidden
# file can be renamed). Hermes regenerates them on use, so backups leave them out.
SECRET_CACHE_FILES = ("bws_cache.json", "bws_cache.enc.json", "op_cache.json", "photon-sidecar.json")
# Where earlier releases kept the same files, in folders the agent can write. Hermes deletes a copy
# there unread on first use.
LEGACY_SECRET_CACHE_PATHS = (
    "cache/bws_cache.json", "cache/bws_cache.enc.json", "cache/op_cache.json", "runtime/photon-sidecar.json",
)
# Credential stores for every guard that lists them.
SECRET_CACHE_STORES = (*SECRET_CACHE_FILES, *LEGACY_SECRET_CACHE_PATHS)
# `hermes proxy start`'s caller token and the ``.proxy_token.<random>.tmp`` file it stages beside it
# (hermes_cli.proxy.cli). Valid only for the proxy that wrote it, so a backup neither archives nor restores them.
PROXY_TOKEN_FILE = "proxy_token"
# The home's dotenv files: provider secrets, and the 1Password service-account token that
# load_hermes_dotenv() bootstraps from (it resolves every op:// reference the account can read).
HOME_ENV_FILES = (".env", ".op.env")
# Credential trees under a home, as POSIX paths relative to it. Stores resolved by get_hermes_dir()
# are listed at both the current platforms/... location and the legacy one.
CREDENTIAL_STORE_DIRS = (
    "mcp-tokens", "vault", "pairing", "platforms/pairing",
    "whatsapp/session", "platforms/whatsapp/session", "matrix/store", "platforms/matrix/store",
    "backend_migration",  # a backend migration's backups: the copy of .env, a hand-started backend's environment
)
# Sign-ins, tokens and API keys under a home, as POSIX paths relative to it: a profile export leaves them out and
# sending one away asks first. Add a store here when a writer or loader starts using one.
SIGN_IN_STORES = (
    "auth.json", "auth/google_oauth.json",
    *HOME_ENV_FILES,                # .env + the 1Password service-account token (env_loader)
    "npmrc",                        # npm registry auth (source_build)
    ".anthropic_oauth.json",        # Anthropic OAuth tokens (credential_sources)
    "google_token.json", "google_oauth_pending.json", "google_client_secret.json",
    "google_chat_user_tokens", "google_chat_user_client_secret.json", "google_chat_user_oauth_pending.json",
    "google_chat_user_token.json", "google_chat_user_oauth_pending",  # legacy single-user layouts
    "slack_tokens.json",
    "honcho.json",                  # Honcho apiKey + OAuth grant (oauth.refreshToken)
    "mem0.json",                    # Mem0 api_key (self-hosted server key) next to its settings
    "webhook_subscriptions.json",   # per-route HMAC secrets
    "teams_pipeline_store.json",    # teams-pipeline catalog plugin: Graph subscription client_state (webhook shared secret)
    *CREDENTIAL_STORE_DIRS,         # MCP OAuth tokens, vault, pairing, messaging sessions (both layouts)
    "browser-profile", "browser_auth", "bot-desktop", "webapp",  # browser cookies / logins, Webapp sign-in
    "browser-profiles", "browser_profiles",  # live CDP profiles, Browser Use CLI dir (Cookies, Login Data)
    "feishu_comment_pairing.json",
    *SECRET_CACHE_STORES,           # Bitwarden / 1Password value caches, Photon sidecar token
    "workspace/meetings/node_token.json",  # google-meet catalog plugin: node RPC secret
    "weixin/accounts",              # WeChat bot tokens + per-peer context tokens
    ".copilot_jwt.json",            # exchanged Copilot API token
    "proxy", PROXY_TOKEN_FILE,      # iron-proxy CA key + proxy tokens; `hermes proxy` caller token
    "chrome-debug",                 # /browser connect Chrome profile (cookies, logins)
    "backend_migration.json",       # names backend_migration/'s copies
)
# Home subpaths the agent must not rewrite with generic file tools or destroy from the shell without a
# prompt. Session transcripts (state.db, sessions/) are application-owned state whose rewrite can
# falsify history and break resume/compression; CREDENTIAL_STORE_DIRS (vault/ holds key + ciphertext
# side by side), browser-profile/ (copied cookies / Login Data) and webapp/ (the Webapp's browser
# credential and its grants to native apps) hold credential material. skills/ and memories/ are
# deliberately NOT here: they are user-editable content, and write approval for them (memory/skills
# ``write_approval``) is enforced by the memory/skill subsystem tools, not the generic write path
# (#60440 tracks closing that gap for write_file/patch). Control files (auth.json,
# config.yaml, webhook_subscriptions.json) are deliberately NOT here (#45947): read-denied, but the
# user may ask to edit them.
HERMES_PROTECTED_SUBPATHS = (
    "state.db", "sessions", "browser-profile", "webapp", *CREDENTIAL_STORE_DIRS)
# Hermes' own agent state, which a skill's required_credential_files may never mount into a sandbox:
# skill metadata can be authored inside a remote sandbox and synced back, so honouring it would copy
# history, config and memories out. A ``terminal.credential_files`` entry (operator config) still can.
SKILL_UNMOUNTABLE_SUBPATHS = (
    *HERMES_PROTECTED_SUBPATHS, "config.yaml", "SOUL.md", "memories", "logs", "skills", "cron")

# The WhatsApp bridge log and its rotated generation, as path parts relative to a home: troubleshooting
# output that records chat ids and the Signal library's console lines, never needed for a restore (#149860).
BRIDGE_LOG_PARTS = frozenset(
    (*parent, name) for parent in (("platforms", "whatsapp"), ("whatsapp",)) for name in ("bridge.log", "bridge.log.1"))


def profile_root_entry(parts: tuple[str, ...]) -> str | None:
    """Locate a home-root entry without excluding same-named skill/plugin data."""
    if len(parts) >= 3 and parts[0] == "profiles":
        return parts[2]
    return parts[0] if parts else None


def is_proxy_token_path(parts: tuple[str, ...]) -> bool:
    """True for a home-relative path inside the proxy token or its staging file, at the Hermes root
    or a ``profiles/<name>/`` root; other ``.tmp`` names and same-named entries deeper in a tree are
    not matched. Case-folded like the profile credential paths: on a case-insensitive filesystem
    ``Profiles/work/PROXY_TOKEN`` IS the token."""
    folded = tuple(part.casefold() for part in parts)
    name = folded[2] if len(folded) >= 3 and folded[0] == "profiles" else (folded[0] if folded else "")
    return name == PROXY_TOKEN_FILE or (name.startswith(f".{PROXY_TOKEN_FILE}.") and name.endswith(".tmp"))


def _directory_identity(path: Path) -> tuple[int, int] | None:
    """``(st_dev, st_ino)`` of an existing ``path``, None when it does not exist; other errors propagate."""
    try:
        st = path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return None
    return st.st_dev, st.st_ino


def _home_relative_by_identity(dest: Path, hermes_root: Path) -> tuple[str, ...] | None:
    """Parts of ``dest`` below the Hermes home, found by the directory identity of ``dest``'s existing
    parents. On a case-insensitive POSIX volume ``resolve()`` may keep another spelling of the home,
    which reaches the same directory without being its textual ancestor. ``profiles/<name>`` needs
    no anchor of its own: the walk passes it on the way to the home, and the remainder is case-folded."""
    home = _directory_identity(hermes_root)
    for parent in dest.parents:
        if home is not None and _directory_identity(parent) == home:
            return dest.relative_to(parent).parts
    return None


def is_proxy_token_under(target: Path, hermes_root: Path) -> bool:
    """:func:`is_proxy_token_path` for an absolute destination: True when ``target`` lands on the
    proxy token (or inside it) under ``hermes_root``. Only the parent is resolved, so a link already
    at the token path still counts as the token. Ancestry is textual first, then by directory
    identity; a path outside the Hermes root is never one. Resolution errors propagate."""
    dest = target.parent.resolve() / target.name
    try:
        parts: tuple[str, ...] | None = dest.relative_to(hermes_root.resolve()).parts
    except ValueError:
        parts = _home_relative_by_identity(dest, hermes_root.resolve())
    return parts is not None and is_proxy_token_path(parts)


def external_lands_on_proxy_token(target: Path, hermes_root: Path) -> bool:
    """True when ``target``, the absolute destination of an ``_external/`` backup member, is a proxy
    token under ``hermes_root`` or under the installation root holding it: a profile's import must
    not replace the default profile's or another profile's token either. The one decision the
    import's plan and every full backup's ``_external/`` files use. Resolution errors propagate."""
    return any(is_proxy_token_under(target, root) for root in {hermes_root, get_default_hermes_root(home=hermes_root)})
