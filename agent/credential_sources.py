"""Unified removal contract for every credential source Hermes reads from.

Readers live in ``agent.credential_pool``; what is unified here is **removal**:
``hermes auth remove <provider> <N>`` must make the entry stay gone across
``load_pool()`` calls. Each source registers a ``RemovalStep`` whose
``remove_fn`` cleans the external state the source reads from, and the
dispatcher suppresses ``(provider, source_id)`` in auth.json so the seeding
branch skips the upsert. Adding a source: wire a reader branch in
``_seed_from_*``, gate it behind ``is_source_suppressed``, register a step here.

Also home to the one policy switch over *borrowed* CLI logins (Codex CLI's
``~/.codex/auth.json``, Claude Code's ``~/.claude/.credentials.json``):
``auth.adopt_external_logins`` in config.yaml.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Callable, List, Optional

logger = logging.getLogger(__name__)

EXTERNAL_LOGINS_NOT_ADOPTED_NOTICE = (
    "External CLI logins (Codex CLI, Claude Code) are not adopted: auth.adopt_external_logins is false. "
    "Hermes uses only its own logins; run `hermes auth add <provider>` to add one."
)
_notice_logged = False


def adopt_external_logins_enabled() -> bool:
    """``auth.adopt_external_logins`` (default True).

    Codex and Claude OAuth refresh tokens are single-use and rotate, so once Hermes borrows a CLI's
    token pair the two programs hold one token family and whichever refreshes first logs the other
    out. When the user opts out, Hermes never reads or refreshes those files and says so once per
    process (INFO) the first time it would have."""
    global _notice_logged
    try:
        from hermes_cli.config import load_config_readonly
        auth_cfg = (load_config_readonly() or {}).get("auth")
    except Exception:
        return True
    enabled = not isinstance(auth_cfg, dict) or bool(auth_cfg.get("adopt_external_logins", True))
    if not enabled and not _notice_logged:
        _notice_logged = True
        logger.info(EXTERNAL_LOGINS_NOT_ADOPTED_NOTICE)
    return enabled


def cli_login_served_by(source: str) -> str:
    """Display name of a registered provider that serves the CLI login *source* itself (its profile
    lists it in ``serves_cli_logins``), else "". The built-in provider then leaves that login alone:
    two providers on one refresh grant log each other out, and the user picked the plugin for it.
    Only this home's own plugins count (``provider_source == "user"``): they load per profile with its
    enable/disable list, while a process-wide registration may come from another profile's choice."""
    try:
        from providers import list_providers, provider_source
        for profile in list_providers():
            if (source in (getattr(profile, "serves_cli_logins", None) or ())
                    and provider_source(profile.name) == "user"):
                return profile.display_name or profile.name
    except Exception:
        logger.debug("provider registry unavailable; %s login not claimed", source, exc_info=True)
    return ""


def adopt_claude_code_login_enabled() -> bool:
    """Borrow Claude Code's login for the built-in Anthropic provider: ``auth.adopt_external_logins``
    is on and no provider plugin (e.g. a Claude Code subscription provider) serves that login."""
    return adopt_external_logins_enabled() and not cli_login_served_by("claude_code")


def found_in_environment(name: str) -> bool:
    """Whether the variable *name* only came with the process environment: not from a ``.env`` file Hermes loaded
    (its own, an administrator's, a project's) or a secret manager configured for it."""
    from hermes_cli.config import load_env
    from hermes_cli.env_loader import get_secret_source, in_fallback_dotenv, is_dotenv_publication
    value = os.environ.get(name)
    return (bool(value) and not is_dotenv_publication(name, value) and not in_fallback_dotenv(name, value)
            and not load_env().get(name) and not get_secret_source(name))


def _credential_source(agent, key: str) -> str:
    """The pool-row source of *agent*'s *key* (``env:VAR``, ``claude_code``, ...), "" when unknown."""
    pool, provider = getattr(agent, "_credential_pool", None), getattr(agent, "provider", "")
    row_id = pool.entry_id_for_api_key(key) if pool else None  # the selected row, when two hold the same key
    source = next((e.source for e in (pool.entries() if pool else ()) if e.id == row_id), "")
    # Adoption also writes the login into a ``manual:device_code`` row that held the previous one.
    if provider == "openai-codex" and source in ("", "device_code", "manual:device_code"):
        from hermes_cli.auth import _load_auth_store, _load_provider_state
        state = _load_provider_state(_load_auth_store(), provider) or {}
        adopted = state.get("adopted_from_cli") and (state.get("tokens") or {}).get("access_token") == key
        return "codex_cli" if adopted else source
    if source or provider != "anthropic":
        return source
    # ``--provider anthropic`` before anthropic is configured runs without a row. Read the login (on macOS a
    # Keychain call) only for a token that no variable explains. A variable read without a row (an azure.com
    # endpoint) is not reported: ``hermes auth remove``, which the notice names, does not stop it.
    from agent.anthropic_credentials import _is_oauth_token, read_claude_code_credentials
    names = ("ANTHROPIC_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY")
    if any(os.environ.get(n, "").strip() == key for n in names):
        return ""
    return "claude_code" if _is_oauth_token(key) and (read_claude_code_credentials() or {}).get("accessToken") == key else ""


def found_credential_notice(agent) -> str:
    """The sentence naming the credential *agent* runs on when Hermes found it on this computer (an environment
    variable not set for Hermes, or another CLI's login) and how to stop using it; "" when the user gave it."""
    key, provider = getattr(agent, "api_key", None), getattr(agent, "provider", "") or ""
    if not key or not isinstance(key, str) or key == getattr(agent, "_launch_api_key", None):
        return ""
    source = _credential_source(agent, key)
    off = "`hermes config set auth.adopt_external_logins false`"
    if source == "claude_code":
        what, stop = "your Claude Code login, which it found on this computer", off
    elif source == "codex_cli":  # adoption copied the login into Hermes's own store
        what, stop = "your Codex CLI login, which it found on this computer", f"{off} and `hermes auth logout openai-codex`"
    elif (name := source.removeprefix("env:")) != source and found_in_environment(name):
        what, stop = f"{name} from your environment for {provider}", f"`hermes auth remove {provider} {name}`"
    else:
        return ""
    return f"Hermes is using {what}. To stop, run {stop}, then pick a provider with `hermes model`."


def tell_found_credential(agent, conversation_history) -> None:
    """On the first turn of the home's first chat, show :func:`found_credential_notice` to the person reading it.
    Later chats, messaging chats, one-shot runs, cron and subagents show nothing."""
    from agent.session_source import UI_TRANSPORT_SOURCES, is_attended
    from agent.side_question_lease import is_unattended_turn
    from persistence.conversation.sessions import SessionCountQuery
    # A model or personality picked before the first message leaves a marker in the history.
    talked = any(m.get("display_kind") not in ("model_switch", "personality_switch") for m in conversation_history or ())
    if (talked or getattr(agent, "suppress_status_output", False) or is_unattended_turn(agent)
            or not is_attended(agent) or (persistence := getattr(agent, "persistence", None)) is None):
        return
    try:
        row = persistence.sessions.get(agent.session_id)  # may not be written yet, or hold only this input
        if row and row.message_count > 1 and not conversation_history:
            return
        # Only an answered chat on a surface that shows the notice uses it up: a draft can hold one switch marker.
        # The gateway stores its own chats as ``local``.
        shown_on = (*UI_TRANSPORT_SOURCES, "cli")
        chats = persistence.sessions.count_sessions(SessionCountQuery(
            sources=(*shown_on, "local"), local_created_sources=shown_on, min_message_count=2, include_archived=True))
        own = row and row.message_count > 1 and (row.created_source if row.source == "local" else row.source) in shown_on
        if chats > bool(own):
            return
        if notice := found_credential_notice(agent):
            agent._emit_startup_warning(notice)
    except Exception:  # health: allow BLE001 -- a notice must never fail the turn; logged
        logger.debug("found-credential notice failed", exc_info=True)


def claude_code_row_off(provider: str, entry) -> bool:
    """A pooled anthropic ``claude_code`` row whose login is no longer borrowed. A pool loaded before the
    opt-out (or the serving plugin) keeps the row in memory, so leasing and refreshing ask again."""
    return provider == "anthropic" and getattr(entry, "source", "") == "claude_code" and (
        not adopt_claude_code_login_enabled())


@dataclass
class RemovalResult:
    """Outcome of removing a credential source.

    ``cleaned``: external state actually mutated (printed to the user).
    ``hints``: diagnostics about state left intact or that the user must clean
    up. ``suppress``: call ``suppress_credential_source`` afterwards so
    ``load_pool`` skips the source; only ``manual`` entries legitimately use False.
    """

    cleaned: list[str] = field(default_factory=list)
    hints: list[str] = field(default_factory=list)
    suppress: bool = True


@dataclass
class RemovalStep:
    """How to remove one credential source.

    ``provider`` ``"*"`` matches any provider. ``match_fn`` overrides literal
    ``source_id`` matching (prefix patterns like ``env:*`` / ``config:*``).
    ``remove_fn(provider, removed_entry) -> RemovalResult``.
    """

    provider: str
    source_id: str
    remove_fn: Callable[..., RemovalResult]
    match_fn: Optional[Callable[[str], bool]] = None
    description: str = ""

    def matches(self, provider: str, source: str) -> bool:
        if self.provider != "*" and self.provider != provider:
            return False
        if self.match_fn is not None:
            return self.match_fn(source)
        return source == self.source_id


def find_removal_step(provider: str, source: str) -> Optional[RemovalStep]:
    """The provider profile's own step when it claims *source*, else the first matching registry
    step, or None (``manual``: nothing external to clean)."""
    return _profile_removal_step(provider, source) or next(
        (step for step in _REGISTRY if step.matches(provider, source)), None)


def _profile_removal_step(provider: str, source: str) -> Optional[RemovalStep]:
    """``ProviderProfile.remove_credential_source``: a provider seeding one token under several
    sources suppresses every variant, or the duplicates resurrect the entry."""
    from providers import get_provider_profile
    profile = get_provider_profile(provider)
    claimed = profile.remove_credential_source(source) if profile else None
    if claimed is None:
        return None
    sources, hints = claimed

    def remove_fn(provider: str, removed) -> RemovalResult:
        from hermes_cli.auth import suppress_credential_source
        for variant in sources:
            suppress_credential_source(provider, variant)
        return RemovalResult(hints=list(hints))

    return RemovalStep(provider=provider, source_id=source, remove_fn=remove_fn)


def _remove_env_source(provider: str, removed) -> RemovalResult:
    """env:<VAR> — clear from ~/.hermes/.env; hint when the shell exports it."""
    from hermes_cli.config import get_env_path, remove_env_value

    result = RemovalResult()
    env_var = removed.source[len("env:"):]
    if not env_var:
        return result

    # Detect shell vs .env BEFORE remove_env_value pops os.environ. Read the
    # .env as utf-8-sig like hermes_cli/config.py: a BOM-sensitive read would
    # misreport a Notepad-edited .env var as a shell export.
    env_in_process = bool(os.getenv(env_var))
    env_in_dotenv = False
    try:
        env_path = get_env_path()
        if env_path.exists():
            env_in_dotenv = any(
                line.strip().startswith(f"{env_var}=")
                for line in env_path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
            )
    except OSError:
        pass

    if remove_env_value(env_var):
        result.cleaned.append(f"Cleared {env_var} from .env")

    if env_in_process and not env_in_dotenv:
        result.hints.extend([
            f"Note: {env_var} is still set in your shell environment "
            f"(not in ~/.hermes/.env).",
            "  Unset it there (shell profile, systemd EnvironmentFile, "
            "launchd plist, etc.) or it will keep being visible to Hermes.",
            f"  The pool entry is now suppressed — Hermes will ignore "
            f"{env_var} until you run `hermes auth add {provider}`.",
        ])
    else:
        result.hints.append(
            f"Suppressed env:{env_var} — it will not be re-seeded even "
            f"if the variable is re-exported later."
        )
    return result


def _remove_hermes_pkce(provider: str, removed) -> RemovalResult:
    """~/.hermes/.anthropic_oauth.json is ours — delete it outright."""
    from hermes_constants import get_hermes_home

    result = RemovalResult()
    oauth_file = get_hermes_home() / ".anthropic_oauth.json"
    if oauth_file.exists():
        try:
            oauth_file.unlink()
            result.cleaned.append("Cleared Hermes Anthropic OAuth credentials")
        except OSError as exc:
            result.hints.append(f"Could not delete {oauth_file}: {exc}")
    return result


def _remove_auth_store_oauth(provider: str, removed) -> RemovalResult:
    """Clear auth.json ``providers.<provider>`` (nous, minimax-oauth, xai-oauth, openai-codex).

    Suppression by the dispatcher is still required — otherwise
    ``_seed_from_singletons`` re-seeds from any path that rewrites the block.
    """
    from hermes_cli.auth import _auth_store_lock, _load_auth_store, _save_auth_store

    result = RemovalResult()
    with _auth_store_lock():
        auth_store = _load_auth_store()
        providers_dict = auth_store.get("providers")
        if isinstance(providers_dict, dict) and provider in providers_dict:
            del providers_dict[provider]
            _save_auth_store(auth_store)
            result.cleaned.append(f"Cleared {provider} OAuth tokens from auth store")
    return result


def _remove_xai_oauth_device_code(provider: str, removed) -> RemovalResult:
    result = _remove_auth_store_oauth(provider, removed)
    result.hints.append(
        "Run `hermes model` → xAI Grok OAuth (SuperGrok / Premium+) to re-authenticate if needed."
    )
    return result


def _remove_codex_device_code(provider: str, removed) -> RemovalResult:
    """Codex tokens also live in ~/.codex/auth.json (Codex CLI's file, kept).

    Suppress the canonical ``device_code`` key — not just ``removed.source`` —
    so a ``manual:device_code`` removal still blocks the re-seed path.
    """
    from hermes_cli.auth import suppress_credential_source

    result = _remove_auth_store_oauth(provider, removed)
    suppress_credential_source(provider, "device_code")
    result.hints.extend([
        "Suppressed openai-codex device_code source — it will not be re-seeded.",
        "Note: Codex CLI credentials still live in ~/.codex/auth.json",
        "Run `hermes auth add openai-codex` to re-enable if needed.",
    ])
    return result


def _suppress_only(*hints: str) -> Callable[..., RemovalResult]:
    """remove_fn for sources whose backing file/config belongs to another tool
    (Claude Code, Qwen CLI, config.yaml): never delete it, just suppress and
    explain. ``{source}`` in a hint is the removed entry's source string."""
    def remove_fn(provider: str, removed) -> RemovalResult:
        return RemovalResult(hints=[h.format(source=removed.source) for h in hints])
    return remove_fn


# ORDER MATTERS — ``find_removal_step`` returns the first match (after a provider profile's own
# ``remove_credential_source`` claim, so a profile's ``env:*`` rows skip the generic .env removal).
_REGISTRY: list[RemovalStep] = [
    RemovalStep(
        provider="*", source_id="env:",
        match_fn=lambda src: src.startswith("env:"),
        remove_fn=_remove_env_source,
        description="Any env-seeded credential (XAI_API_KEY, DEEPSEEK_API_KEY, etc.)",
    ),
    RemovalStep(
        provider="anthropic", source_id="claude_code",
        remove_fn=_suppress_only(
            "Suppressed claude_code credential — it will not be re-seeded.",
            "Note: Claude Code credentials still live in ~/.claude/.credentials.json",
            "Run `hermes auth add anthropic` to re-enable if needed.",
        ),
        description="~/.claude/.credentials.json",
    ),
    RemovalStep(
        provider="anthropic", source_id="hermes_pkce",
        remove_fn=_remove_hermes_pkce,
        description="~/.hermes/.anthropic_oauth.json",
    ),
    RemovalStep(
        provider="nous", source_id="device_code",
        remove_fn=_remove_auth_store_oauth,
        description="auth.json providers.nous",
    ),
    RemovalStep(
        provider="openai-codex", source_id="device_code",
        match_fn=lambda src: src == "device_code" or src.endswith(":device_code"),
        remove_fn=_remove_codex_device_code,
        description="auth.json providers.openai-codex + ~/.codex/auth.json",
    ),
    RemovalStep(
        provider="xai-oauth", source_id="device_code",
        remove_fn=_remove_xai_oauth_device_code,
        description="auth.json providers.xai-oauth",
    ),
    RemovalStep(
        provider="qwen-oauth", source_id="qwen-cli",
        remove_fn=_suppress_only(
            "Suppressed qwen-cli credential — it will not be re-seeded.",
            "Note: Qwen CLI credentials still live in ~/.qwen/oauth_creds.json",
            "Run `hermes auth add qwen-oauth` to re-enable if needed.",
        ),
        description="~/.qwen/oauth_creds.json",
    ),
    RemovalStep(
        provider="minimax-oauth", source_id="oauth",
        remove_fn=_remove_auth_store_oauth,
        description="auth.json providers.minimax-oauth",
    ),
    RemovalStep(
        provider="*", source_id="config:",
        match_fn=lambda src: src.startswith("config:") or src == "model_config",
        remove_fn=_suppress_only(
            "Suppressed {source} — it will not be re-seeded.",
            "Note: The underlying value in config.yaml is unchanged.  Edit it "
            "directly if you want to remove the credential from disk.",
        ),
        description="Custom provider config.yaml api_key field",
    ),
]
