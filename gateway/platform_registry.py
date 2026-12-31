"""Platform adapter registry.

Adapters (built-in and plugin) self-register here so the gateway can discover and
instantiate them without hardcoded if/elif chains. Plugins register via
``PluginContext.register_platform()``; ``GatewayRunner._create_adapter()`` consults the
registry first, then the legacy built-in path. Plugin side: ``platform_registry
.register(PlatformEntry(...))``; gateway side: ``create_adapter("irc", platform_config)``.
"""

import asyncio
import contextlib
import contextvars
import logging
import sys
import threading
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional, Sequence

from gateway.platform_adapter import (
    AdapterFactory, ApprovalCard, Attachment, ChatInfo, ClarifyCard, Dispatch, Inbound, Media, Outbound,
    PlatformAdapter, Receipt, ReportFailure,
)
from hermes_constants import hermes_home_key

logger = logging.getLogger(__name__)
# The verdict of an ``ensure_deps`` an async gateway caller already ran in an executor (#125607).
_OFF_LOOP_DEPS_RESULT: contextvars.ContextVar[Optional[bool]] = contextvars.ContextVar(
    "platform_off_loop_deps_result", default=None)

_LoadKey = tuple[Optional[str], str]
_Loader = Callable[[], None]


def _plugin_scope_from_callable(callback: Callable) -> Optional[str]:
    """Infer a plugin profile from code registered outside PluginContext."""
    try:
        from tools.registry import registry as tool_registry
        return tool_registry.plugin_scope_for_callable(callback)
    except (ImportError, AttributeError):
        return None


def _caller_plugin_scope() -> Optional[str]:
    try:
        module_name = sys._getframe(2).f_globals.get("__name__", "") or ""
    except Exception:
        return None
    return _plugin_scope_from_callable(type("_Caller", (), {"__module__": module_name}))


@dataclass
class PlatformEntry:
    """Metadata and factory for a single platform adapter."""

    name: str  # config.yaml identifier (e.g. "irc")
    label: str  # human-readable
    adapter_factory: Callable[[Any], Any]  # PlatformConfig -> adapter (factory allows custom init)
    # PASSIVE dependency probe (deps importable RIGHT NOW); must be side-effect free since it
    # runs from status displays and the config enablement pass, which may never pip-install.
    check_fn: Callable[[], bool]

    # Optional: given a PlatformConfig, is it properly configured?
    # If None, the registry skips config validation and lets the adapter
    # fail at connect() time with a descriptive error.
    validate_config: Optional[Callable[[Any], bool]] = None

    # ACTIVE dependency installer: make the platform's dependencies available,
    # installing them (pm.sync_venv) if needed.  Returns True once deps are
    # importable, False if they could not be installed.  Called by
    # ``create_adapter()`` when ``check_fn`` returns False — i.e. exactly at
    # the moment the gateway is about to bring the platform up and the user
    # has it enabled/configured.  None = no auto-install; a False ``check_fn``
    # is then a hard block (correct for platforms with no optional deps).
    #
    # Why two fields (#79812): when the ACTIVE installer was registered as
    # ``check_fn``, every status display pip-installed SDKs as a side effect
    # (desktop boot-loop at 94%, see gateway/config.py enablement comments);
    # when the PASSIVE probe was registered instead, ``create_adapter()``
    # returned None before ``connect()`` could lazy-install, so the deps
    # never installed at all (Teams deadlock).  Splitting the two roles makes
    # both call sites correct by construction.
    ensure_deps_fn: Optional[Callable[[], bool]] = None
    # Connected/configured for this PlatformConfig (``get_connected_platforms``, setup UI);
    # None falls back to ``validate_config`` or ``check_fn``.
    is_connected: Optional[Callable[[Any], bool]] = None
    required_env: list = field(default_factory=list)  # ``hermes setup`` display
    install_hint: str = ""  # shown when check_fn is False
    # Extras this platform needs installed under its ``PlatformConfig``, when that depends on
    # configuration rather than the fixed extra named after the platform (Matrix: ``[matrix-e2ee]``
    # only with E2EE on). The updater's configured-features pass installs each one not yet
    # available; None falls back to ``[name]`` gated on ``check_fn``.
    extra_names_fn: Optional[Callable[[Any], Sequence[str]]] = None
    setup_fn: Optional[Callable[[], None]] = None  # None = _setup_standard_platform / env display
    source: str = "plugin"  # "builtin" or "plugin"
    plugin_name: str = ""  # owning manifest so ``hermes gateway setup`` can auto-enable it
    allowed_users_env: str = ""  # comma-separated allowed user IDs (_is_user_authorized)
    allow_all_env: str = ""  # truthy "allow everyone" switch
    max_message_length: int = 0  # the adapter's smart-chunking cap; 0 = no limit
    pii_safe: bool = False  # session descriptions redact PII (phone numbers, etc.)
    emoji: str = "🔌"  # CLI/gateway display
    allow_update_command: bool = True  # /update may be issued from this platform
    platform_hint: str = ""  # injected into the system prompt; empty = none
    # ``{tool_name: sentence}`` appended to ``platform_hint`` only when the session's toolset (fixed at
    # prompt build) has that tool, so the hint never recommends a tool cron or the profile disabled.
    platform_hint_tool_notes: dict = field(default_factory=dict)
    # ``() -> Optional[dict]`` of ``extra`` fields to seed when auto-enabled from env; runs in
    # ``_apply_env_overrides`` BEFORE adapter construction so ``gateway status`` sees it.
    env_enablement_fn: Optional[Callable[[], Optional[dict]]] = None
    # YAML->env bridge ``(yaml_cfg, platform_cfg) -> Optional[dict]`` merged into ``extra``; runs
    # after the shared-key loop, before ``_apply_env_overrides``. Build it with
    # ``gateway.platforms._shared.apply_yaml_bridge`` — it writes env only when unset (env > YAML)
    # and never under a multiplexed secondary's scope; a hand-rolled ``os.environ[...] =`` is
    # first-profile-wins. Contract: docs/developer-guide/adding-platform-adapters.md.
    apply_yaml_config_fn: Optional[Callable[[dict, dict], Optional[dict]]] = None
    cron_deliver_env_var: str = ""  # home-channel env var read for cron ``deliver=<name>``
    # ``(target_ref) -> Optional[(chat_id, thread_id)]`` run before channel-directory
    # fallback so plugins can declare native target syntax; None = continue resolution.
    parse_target_ref_fn: Optional[Callable[[str], Optional[tuple[str, Optional[str]]]]] = None
    # Post-resolution validation: True accept, False reject, non-empty str = reject + diagnostic.
    validate_target_ref_fn: Optional[Callable[[str], bool | str]] = None
    # Whole-request delivery ``(args, normalized_chat_id, platform_name, pconfig)``, sync or
    # async; prefer standalone_sender_fn when the standard send contract suffices.
    send_message_handler: Optional[Callable[[dict, str, str, Any], Any]] = None
    # Out-of-process sender for cron without a co-resident gateway:
    # ``async (pconfig, chat_id, message, *, thread_id=None, media_files=None, force_document=False)
    # -> {"success": True, "message_id": ...} | {"error": str}``; ``notify`` only if declared/**kwargs.
    standalone_sender_fn: Optional[Callable[..., Awaitable[dict]]] = None
    # Every inbound event is produced by the service the adapter authenticated to with its own
    # credential (an event bus, not a person), so user allowlists and pairing do not apply. Never
    # set it for a chat platform: any sender would reach the agent. Consumer: Home Assistant.
    trusted_inbound: bool = False
    # Built-in display defaults tier ("high" | "medium" | "low" | "minimal", see
    # gateway/display_config.py) used below the user's display.* overrides; "" = global defaults.
    display_tier: str = ""
    # --- prompt ---
    # Per-key display defaults layered over ``display_tier`` (e.g. Discord ``reasoning_style``);
    # empty = the tier as-is. Same keys as display_config._GLOBAL_DEFAULTS.
    display_overrides: dict = field(default_factory=dict)
    # Env prefixes shared with a non-channel capability (the same plugin's tools): profile clones
    # strip keys under them only when the source profile runs the adapter (profile_channels.py).
    shared_env_prefixes: tuple = ()
    # --- config ---
    # Gateway "sufficiently configured?" verdict from the PlatformConfig ALONE (yaml + env seeding
    # already merged into it), for ``GatewayConfig.get_connected_platforms``. Unlike ``is_connected``
    # it never falls back to the env / ``.env`` (the gateway runs from the merged config, setup UIs
    # read the env), and it owns the ``token``/``api_key`` shortcut so a platform that needs more
    # than a token (e.g. token AND account_id) can refuse it. None = ``token or api_key``, then
    # ``is_connected`` / ``validate_config``.
    config_connected_fn: Optional[Callable[[Any], bool]] = None
    # --- authz ---
    # ``<PLATFORM>_ALLOW_BOTS`` (YAML ``allow_bots`` wins): bot senders it admits ("mentions"/"all")
    # bypass the human allowlist, checked before the no-user-id guard. "" = bots get no bypass.
    allow_bots_env: str = ""
    # (dm_policy_env, group_policy_env) of a platform with its own dm/group policy: when enabled and
    # either resolves "open" without ``allow_all_env`` / GATEWAY_ALLOW_ALL_USERS, startup is refused.
    # A "" member = that policy is YAML-only (QQ Bot). None = no own policy, never checked.
    own_policy_env: Optional[tuple] = None
    # Env var listing group/forum CHAT ids whose traffic is authorized by chat (any sender, user_id
    # optional): Telegram ``TELEGRAM_GROUP_ALLOWED_CHATS``, QQ ``QQ_GROUP_ALLOWED_USERS``. "" = none.
    group_allowed_chats_env: str = ""
    # True: a configured env allowlist turns the unauthorized-DM default from "pair" into "ignore"
    # (the owner restricted access; unknown senders get no pairing code).
    allowlist_suppresses_pairing: bool = False
    # --- send ---
    # send_message native target syntax, see ``gateway.platforms.send_targets``. A hint, not an
    # authority like ``parse_target_ref_fn``: None / NOT_EXPLICIT fall back to core's generic id
    # rules / channel directory, it also re-parses channel-directory hits, and it keeps
    # ``pass_unresolved_references`` lenient.
    target_ref_syntax_fn: Optional[Callable[[str], Any]] = None
    # ``gateway.platforms.send_targets.StandaloneSendPolicy`` or None (generic send routing).
    standalone_send: Optional[Any] = None
    # ``(extra config key, default port)`` for an adapter that binds a host TCP port (WeCom callback):
    # ``gateway.config.platform_binds_port`` (multiplex shared listener, migration blockers) reads it;
    # the dashboard reads the port actually bound from runtime status instead. () = binds no port.
    listen_port: tuple = ()
    # --- dashboard ---
    # Channels-page card metadata (hermes_cli/web_server_messaging.py, Desktop + web dashboard).
    # Every field defaults to "not declared": the card then falls back to ``label`` / ``install_hint``
    # / ``required_env`` + prefix-discovered env vars.
    dashboard_label: str = ""  # card title when it differs from ``label`` (status/CLI keep ``label``)
    dashboard_description: str = ""  # human description; ``install_hint`` is a dependency note
    docs_url: str = ""  # setup guide linked from the card
    dashboard_env_vars: tuple = ()  # card fields shown first, in this order, before discovered vars
    # Credentials the card treats as "configured"; None = ``required_env`` (which also drives
    # ``hermes setup`` and the child-env scrub, so the card may legitimately ask for a different set).
    dashboard_required_env: Optional[tuple] = None
    # ``{ENV_KEY: (accepts(value) -> bool, 400 detail)}``: the dashboard PUT rejects a non-empty value
    # the predicate refuses, catching credentials pasted into the wrong field.
    env_value_rules: dict = field(default_factory=dict)
    # --- env ---
    # True: the automatic-enable probe hands ``is_connected`` the whole saved block plus the env seed (an
    # SDK ``configured``). False: only ``extra``, so a saved token alone never turns the platform on.
    is_connected_reads_config: bool = False
    # Ordered ``step(GatewayConfig) -> None`` env->config bridge run by ``_apply_env_overrides`` for a
    # platform with activation evidence (``gateway.platform_env.EnvCred`` / ``home_step`` /
    # ``reply_mode_step``); () = none. Unlike ``env_enablement_fn`` it runs whether or not deps are
    # importable and may set token / home channel / reply mode or force-disable.
    env_overrides: tuple = ()
    # Env names whose presence drives that enable, cited by the explicit-disable WARNING and used by
    # ``hermes_cli.profile_channels`` as the platform's credential set; () = none declared.
    env_enable_credentials: tuple = ()
    # False: the credential is not a single-owner bot identity (a push relay install key: every
    # profile's adapter delivers with it independently). ``create_adapter`` stamps it on the adapter
    # in the owning profile's scope, so the multiplexer takes no credential claim for it (nothing is
    # parked); the migrate preflight, doctor, gateway status and ``hermes profile list`` read it per
    # profile (``profile_channels.non_exclusive_platforms``). True (default) = one owner.
    credential_exclusive: bool = True

    # --- transport traits core keyed by platform name before the adapter left core ---
    # ``extra -> bool``: the adapter binds a host TCP port for this config (a webhook mode); None = the
    # ``listen_port`` declaration above decides.
    binds_port_fn: Optional[Callable[[dict], bool]] = None
    # Thread replies and interim/status sends anchor on the triggering message id (reply-in-thread APIs).
    thread_reply_anchor: bool = False
    # Native voice bubbles need Ogg/Opus: auto-TTS writes ``.ogg`` and send_voice gets Opus.
    opus_voice: bool = False
    # ``max_message_length`` of ``standalone_sender_fn`` when it differs from the adapter's; 0 = the same.
    standalone_max_message_length: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.adapter_factory, AdapterFactory) and self.adapter_factory.name != self.name:
            raise ValueError("The adapter factory and registered platform must have the same name")


def registered_trait(platform, field_name: str, default: Any = None) -> Any:
    """*field_name* of the loaded entry for *platform* (a ``Platform`` or its value), else *default*.

    For the transport traits (``binds_port_fn``, ``listen_port``, ``thread_reply_anchor``, ``opus_voice``):
    they describe the adapter's implementation, not a profile, so an entry another profile loaded answers
    when the current scope has none (a plugin installed only in a secondary; a turn routed to a profile
    without it). Never imports a deferred adapter: the caller may be on the event loop."""
    name = str(getattr(platform, "value", platform) or "").strip().lower()
    entry = platform_registry.loaded_entry_any_scope(name) if name else None
    return getattr(entry, field_name, default) if entry is not None else default


def core_ships_platform(name: str) -> bool:
    """*name* is a platform core ships an adapter for: a static ``Platform`` member or a bundled
    ``plugins/platforms/`` plugin. A user plugin may replace such an adapter but never mark it
    ``trusted_inbound``: its senders are people, and that flag waives allowlists and pairing."""
    from gateway.config import Platform
    value = str(name or "").strip().lower()
    return value in {Platform[member].value for member in Platform._member_names_} or (
        value in Platform._scan_bundled_plugin_platforms()[0])


class PlatformRegistry:
    """Central registry of platform adapters. Registrations are serialized; concurrent
    lazy lookups share an in-flight event while the loader runs outside the registry lock."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._entries: dict[str, PlatformEntry] = {}  # process-global (e.g. the built-in relay)
        # Plugin adapters are isolated per resolved HERMES_HOME and overlay the
        # process-global entries for lookups in that profile's runtime scope.
        self._scoped_entries: dict[str, dict[str, PlatformEntry]] = {}
        # Deferred loaders: name -> callable importing the owning plugin module (which calls
        # register()); eagerly importing ~20 SDK-heavy adapters added seconds to every
        # `hermes` invocation, so the import happens only when a lookup asks for it.
        self._deferred: dict[str, _Loader] = {}
        self._scoped_deferred: dict[str, dict[str, _Loader]] = {}
        self._inflight: dict[_LoadKey, threading.Event] = {}
        self._inflight_loaders: dict[_LoadKey, _Loader] = {}
        # Thread ids currently waiting in event.wait() for an in-flight load, so the loader can
        # detect when a _discovery_lock holder is awaiting this exact load (holder-first ABBA).
        self._inflight_waiters: dict[_LoadKey, set[int]] = {}
        # Load keys whose loader is running in the current flow; copied into plugin deadline
        # workers, so a nested walk from register() sees its own parent's load as recursive.
        self._loading: contextvars.ContextVar[frozenset[_LoadKey]] = contextvars.ContextVar(
            f"platform_registry_loading_{id(self)}", default=frozenset()
        )
        self._cancelled_inflight: set[_LoadKey] = set()
        # A failed loader is no longer discoverable, but its identity remains
        # until ownership teardown can CAS-restore the displaced predecessor.
        self._consumed_loaders: dict[_LoadKey, _Loader] = {}
        # Loads that ended without registering, kept even when the plugin manager's failure path
        # disposes the registration (which cancels the load, so it is never "consumed"): the config
        # loader must not read that platform's absence as its YAML keys being deleted.
        self._failed_loads: set[_LoadKey] = set()
        # Optional profile-scoped auto-rearm callbacks supplied by PluginManager for deferred
        # platform plugins whose load overran plugins.load_timeout_seconds (#175013).
        self._rearmers: dict[_LoadKey, Callable[[], bool]] = {}
        # Optional predicate for auto-rearmed deferred loaders: when it returns True for the
        # calling thread (e.g. caller already holds _discovery_lock), _resolve leaves the loader
        # pending for an off-lock caller instead of running the retry under the caller's hold.
        self._skip_resolve: dict[_LoadKey, Callable[[], bool]] = {}
        # Manifest-declared env names per deferred platform (``requires_env``), recorded without
        # importing the adapter so ``gateway.platform_activation`` can tell a configured platform
        # from an unconfigured one. A hint only: a stale entry costs one extra import, never a miss.
        self._activation_env: dict[str, frozenset[str]] = {}

    @staticmethod
    def current_scope_key() -> str:
        return hermes_home_key()

    def _scope_maps(
        self, scope: Optional[str], *, create: bool = False
    ) -> tuple[dict[str, PlatformEntry], dict[str, _Loader]]:
        if scope is None:
            return self._entries, self._deferred
        if create:
            return self._scoped_entries.setdefault(scope, {}), self._scoped_deferred.setdefault(scope, {})
        return self._scoped_entries.get(scope, {}), self._scoped_deferred.get(scope, {})

    def _registration_state(
        self, scope: Optional[str], name: str, *, create: bool = False
    ) -> tuple[Optional[PlatformEntry], Optional[_Loader]]:
        """(entry, loader) for *name*; the loader falls back to in-flight, then consumed."""
        entries, deferred = self._scope_maps(scope, create=create)
        entry = entries.get(name)
        loader = deferred.get(name)
        if entry is None and loader is None:
            loader = self._inflight_loaders.get((scope, name)) or self._consumed_loaders.get((scope, name))
        return entry, loader

    def _prune_scope(self, scope: Optional[str]) -> None:
        for maps in (self._scoped_entries, self._scoped_deferred) if scope is not None else ():
            if not maps.get(scope):
                maps.pop(scope, None)

    # -- deferred loading ----------------------------------------------------

    def register_deferred(
        self, name: str, loader: _Loader, *, scope: Optional[str] = None,
        rearm: Optional[Callable[[], bool]] = None,
        skip_resolve: Optional[Callable[[], bool]] = None,
    ) -> None:
        """Register a lazy loader (imports the plugin module, which must call :meth:`register`);
        runs at most once, on first lookup; a concrete registration drops it."""
        with self._lock:
            entries, deferred = self._scope_maps(scope, create=True)
            self._consumed_loaders.pop((scope, name), None)
            self._failed_loads.discard((scope, name))  # a new generation gets its own verdict
            if rearm is not None:
                self._rearmers[(scope, name)] = rearm
            else:
                self._rearmers.pop((scope, name), None)
            if name not in entries:
                deferred[name] = loader
                if skip_resolve is not None:
                    self._skip_resolve[(scope, name)] = skip_resolve
                else:
                    self._skip_resolve.pop((scope, name), None)
            else:
                self._skip_resolve.pop((scope, name), None)

    def note_activation_env(self, name: str, env_names) -> None:
        """Record the env names a deferred platform's manifest declares (see ``_activation_env``)."""
        names = frozenset(str(n).strip() for n in env_names or () if str(n).strip())
        with self._lock:
            self._activation_env[name] = self._activation_env.get(name, frozenset()) | names

    def activation_env(self, name: str) -> frozenset[str]:
        with self._lock:
            return self._activation_env.get(name, frozenset())

    def snapshot_registration(
        self, name: str, *, scope: Optional[str] = None
    ) -> tuple[Optional[PlatformEntry], Optional[_Loader]]:
        """Concrete and deferred state for *name* without resolving it, so the plugin ledger can
        restore a deferred loader displaced by a concrete registration without importing it."""
        with self._lock:
            return self._registration_state(scope, name)

    def restore_registration(
        self, name: str, current: tuple[Optional[PlatformEntry], Optional[_Loader]],
        previous: tuple[Optional[PlatformEntry], Optional[_Loader]], *, scope: Optional[str] = None,
    ) -> bool:
        """Restore a registration if its full state is still *current* (CAS): a later
        registration is never removed, and deferred loaders are part of the state."""
        with self._lock:
            entry, loader = self._registration_state(scope, name, create=True)
            if entry is not current[0] or loader is not current[1]:
                return False
            load_key = (scope, name)
            entries_map, deferred_map = self._scope_maps(scope)
            prev_entry, prev_loader = previous
            if prev_entry is None:
                entries_map.pop(name, None)
            else:
                entries_map[name] = prev_entry
            if prev_loader is None:
                deferred_map.pop(name, None)
            else:
                deferred_map[name] = prev_loader
            self._skip_resolve.pop(load_key, None)
            if load_key in self._inflight:
                self._cancelled_inflight.add(load_key)
            self._consumed_loaders.pop(load_key, None)
            self._prune_scope(scope)
            return True

    def _claim_deferred_loader(
        self, name: str, active_scope: str, checked_skip: Optional[Callable[[], bool]],
    ) -> tuple[Optional[threading.Event], _LoadKey, Optional[_Loader], bool, Optional[Callable[[], bool]]]:
        """Pop a pending deferred loader or find an in-flight event (lock held). If an unchecked
        ``skip_resolve`` guard is attached, return it without popping so the caller evaluates it
        outside ``self._lock``."""
        entries, deferred = self._scope_maps(active_scope)
        scoped_key = (active_scope, name)
        global_key = (None, name)
        event = self._inflight.get(scoped_key)
        load_key: _LoadKey = scoped_key
        loader: Optional[_Loader] = None
        if event is None and name not in entries and self._loading.get():
            from hermes_cli.plugins_loader import in_plugin_load_worker
            if in_plugin_load_worker():
                return None, load_key, None, False, None  # on a deadline worker: never block on a sibling load
        if event is None and name not in entries and name in deferred:
            candidate_skip = self._skip_resolve.get(scoped_key)
            if candidate_skip is not None and candidate_skip is not checked_skip:
                return None, scoped_key, None, False, candidate_skip
            loader = deferred.pop(name, None)
            self._skip_resolve.pop(scoped_key, None)
        if event is None and loader is None and name not in entries:
            load_key = global_key
            event = self._inflight.get(global_key)
            if event is None and name in self._deferred:
                candidate_skip = self._skip_resolve.get(global_key)
                if candidate_skip is not None and candidate_skip is not checked_skip:
                    return None, global_key, None, False, candidate_skip
                loader = self._deferred.pop(name, None)
                self._skip_resolve.pop(global_key, None)
        is_loader = False
        if event is None and loader is not None:
            event = threading.Event()
            self._inflight[load_key] = event
            self._inflight_loaders[load_key] = loader
            is_loader = True
        return event, load_key, loader, is_loader, None

    def _resolve(self, name: str, scope: Optional[str] = None) -> None:
        """Run the deferred loader for *name* if one is pending."""
        active_scope = scope or self.current_scope_key()
        checked_skip: Optional[Callable[[], bool]] = None
        while True:
            with self._lock:
                event, load_key, loader, is_loader, skip_fn = self._claim_deferred_loader(
                    name, active_scope, checked_skip,
                )
                if skip_fn is None:
                    if event is None:
                        return
                    if not is_loader and load_key in self._loading.get():
                        logger.warning("Deferred platform '%s' recursively requested while loading", name)
                        return
                    break
            checked_skip = skip_fn
            try:
                if skip_fn():
                    return
            except Exception:  # health: allow BLE001 -- guard predicate must not break platform lookup
                logger.debug("Deferred platform skip_resolve raised", exc_info=True)
        if not is_loader:
            waiter_id = threading.get_ident()
            with self._lock:
                self._inflight_waiters.setdefault(load_key, set()).add(waiter_id)
            try:
                event.wait()
            finally:
                with self._lock:
                    waiters = self._inflight_waiters.get(load_key)
                    if waiters is not None:
                        waiters.discard(waiter_id)
                        if not waiters:
                            self._inflight_waiters.pop(load_key, None)
            # Teardown may have restored an older deferred generation while cancelling the one
            # we waited for; resolve that predecessor instead of a one-shot false negative.
            self._resolve(name, active_scope)
            return
        assert loader is not None
        token = self._loading.set(self._loading.get() | {load_key})
        try:
            loader()
        except Exception as e:
            logger.warning("Deferred load of platform '%s' failed: %s", name, e, exc_info=True)
        finally:
            self._loading.reset(token)
            with self._lock:
                was_cancelled = load_key in self._cancelled_inflight
                entries, deferred = self._scope_maps(load_key[0])
                if name not in entries and name not in deferred:
                    self._failed_loads.add(load_key)
                if not was_cancelled and loader is not None and name not in entries and name not in deferred:
                    self._consumed_loaders[load_key] = loader
                self._inflight.pop(load_key, None)
                self._inflight_loaders.pop(load_key, None)
                self._cancelled_inflight.discard(load_key)
                event.set()
        if was_cancelled:
            self._resolve(name, active_scope)

    def is_deferred_load_cancelled(self, name: str, *, scope: Optional[str] = None) -> bool:
        """Whether ownership teardown cancelled an in-flight loader."""
        with self._lock:
            return (scope, name) in self._cancelled_inflight

    def is_inflight_waiter(self, name: str, thread_id: int, *, scope: Optional[str] = None) -> bool:
        """Whether *thread_id* is blocked waiting on an in-flight deferred load for *name*."""
        with self._lock:
            return thread_id in self._inflight_waiters.get((scope, name), ())

    def _pending_names(self, active_scope: str) -> list[str]:
        """Deferred (or in-flight) names for *active_scope*, scoped first, without loading them."""
        with self._lock:
            _entries, scoped_deferred = self._scope_maps(active_scope)
            scoped_names = set(scoped_deferred)
            global_names = set(self._deferred)
            for inflight_scope, name in self._inflight:
                if inflight_scope == active_scope:
                    scoped_names.add(name)
                elif inflight_scope is None:
                    global_names.add(name)
        return [*sorted(scoped_names), *sorted(global_names - scoped_names)]

    @staticmethod
    def _can_auto_rearm() -> bool:
        """False on a plugin deadline worker or a running asyncio event loop."""
        from hermes_cli.plugins_loader import in_plugin_load_worker
        if in_plugin_load_worker():
            # Never re-arm from inside a plugin load deadline worker: its parent thread may hold
            # _discovery_lock while joining this worker.
            return False
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return True
        # Never auto-rearm on a running asyncio event loop (gateway hot-path get() and
        # _start_primary_platform_watch -> plugin_entries() must not block the loop for a full
        # load deadline); off-loop callers (WebUI worker threads, CLI, gateway executors) recover.
        return False

    def _rearmable_failed_names(
        self, active_scope: str, *, wanted: Optional[Callable[[str], bool]] = None,
    ) -> list[str]:
        """Failed platform names in *active_scope* (scoped first, then global) with a rearmer."""
        with self._lock:
            scoped_entries, _scoped_deferred = self._scope_maps(active_scope)
            scoped_names: set[str] = set()
            global_names: set[str] = set()
            for key in self._failed_loads:
                owner, name = key
                if owner not in (active_scope, None) or key not in self._rearmers:
                    continue
                if wanted is not None and not wanted(name):
                    continue
                if name in scoped_entries or name in self._entries or key in self._inflight:
                    continue
                owner_entries, owner_deferred = self._scope_maps(owner)
                if name in owner_entries or name in owner_deferred:
                    continue
                (scoped_names if owner == active_scope else global_names).add(name)
        return [*sorted(scoped_names), *sorted(global_names - scoped_names)]

    def _rearm_failed(
        self, active_scope: str, *, names: Optional[set[str]] = None,
        wanted: Optional[Callable[[str], bool]] = None,
    ) -> bool:
        """Ask registered re-armers to restore timed-out deferred platforms for *active_scope*
        outside ``self._lock`` so lock ordering (discovery -> coordinator -> registry -> leaf) never inverts."""
        if not self._can_auto_rearm():
            return False
        with self._lock:
            scoped_entries, _scoped_deferred = self._scope_maps(active_scope)
            candidates: list[Callable[[], bool]] = []
            for key in tuple(self._failed_loads):
                owner, name = key
                if owner not in (active_scope, None):
                    continue
                if names is not None and name not in names:
                    continue
                if wanted is not None and not wanted(name):
                    continue
                if name in scoped_entries or name in self._entries or key in self._inflight:
                    continue
                owner_entries, owner_deferred = self._scope_maps(owner)
                if name in owner_entries or name in owner_deferred:
                    continue
                rearm = self._rearmers.get(key)
                if rearm is not None:
                    candidates.append(rearm)
        rearmed = False
        for rearm in candidates:
            try:
                if rearm():
                    rearmed = True
            except Exception:  # health: allow BLE001 -- rearmer failure must not break platform lookups
                logger.debug("Deferred platform auto-rearm raised", exc_info=True)
        return rearmed

    def _resolve_all(self, wanted: Optional[Callable[[str], bool]] = None) -> None:
        """Run every pending deferred loader, or only those *wanted* accepts (``all_entries`` /
        ``plugin_entries`` / ``configured_entries``; CLI chat never iterates the full set)."""
        active_scope = self.current_scope_key()
        # Load already-pending deferred platforms outside the registry lock; each name has an
        # in-flight event so concurrent readers wait for the same materialization.
        for name in self._pending_names(active_scope):
            if wanted is None or wanted(name):
                self._resolve(name, active_scope)
        # Re-arm and resolve timed-out platforms one at a time so an earlier slow retry never
        # leaves later retries sitting in _deferred while a _discovery_lock holder calls get().
        if not self._can_auto_rearm():
            return
        for name in self._rearmable_failed_names(active_scope, wanted=wanted):
            if self._rearm_failed(active_scope, names={name}):
                self._resolve(name, active_scope)

    def pending_names(self) -> list[str]:
        """Names registered as deferred loaders that have not been imported yet (current scope)."""
        return self._pending_names(self.current_scope_key())

    def configured_entries(self, wanted: Callable[[str], bool]) -> list[PlatformEntry]:
        """Loaded entries, after materializing only the deferred platforms *wanted* accepts.

        The gateway's config/env passes need each platform's hooks only for platforms the profile
        actually configures; importing every bundled adapter (~20 SDKs) just to read metadata cost
        every cold start ~0.5 s. *wanted* is :func:`gateway.platform_activation.has_activation_evidence`
        (or a test stub); entries that are already loaded are always returned."""
        return self.configured_load(wanted)[0]

    def configured_load(self, wanted: Callable[[str], bool]) -> tuple[list[PlatformEntry], bool]:
        """``configured_entries`` plus whether a *wanted* platform failed to load (now or on an earlier
        pass: a failed lazy loader stays consumed). The caller decides what that absence means; to the
        YAML loader it is not evidence that the platform's settings were deleted."""
        self._resolve_all(wanted)
        with self._lock:
            scope = self.current_scope_key()
            scoped_entries, scoped_deferred = self._scope_maps(scope)
            entries = list({**self._entries, **scoped_entries}.values())
            unresolved = {name for (owner, name) in self._consumed_loaders if owner in (None, scope)}
            unresolved.update(name for (owner, name) in self._failed_loads if owner in (None, scope))
            unresolved.update(scoped_deferred)
            unresolved.update(self._deferred)
            unresolved.difference_update(entry.name for entry in entries)
        return entries, any(wanted(name) for name in unresolved)

    def loaded_entry_any_scope(self, name: str) -> Optional[PlatformEntry]:
        """The materialized entry for *name*: the current scope's, else the process-wide one, else the
        first other profile scope that loaded it. Never imports a deferred adapter."""
        with self._lock:
            scoped = self._scoped_entries.get(self.current_scope_key(), {})
            found = scoped.get(name) or self._entries.get(name)
            return found or next((entries[name] for entries in self._scoped_entries.values() if name in entries), None)

    def loaded_entries(self) -> list[PlatformEntry]:
        """Entries already materialized (never imports a deferred adapter)."""
        with self._lock:
            return list({**self._entries, **self._scoped_entries.get(self.current_scope_key(), {})}.values())

    def register(self, entry: PlatformEntry, *, scope: Optional[str] = None) -> None:
        """Register a platform adapter entry (last writer wins on name clash)."""
        with self._lock:
            if scope is None and entry.source == "plugin":
                scope = (
                    _caller_plugin_scope()
                    or _plugin_scope_from_callable(entry.adapter_factory)
                    or _plugin_scope_from_callable(entry.check_fn)
                )
            # A concrete registration supersedes any pending deferred loader.
            entries, deferred = self._scope_maps(scope, create=True)
            self._consumed_loaders.pop((scope, entry.name), None)
            self._failed_loads.discard((scope, entry.name))
            self._rearmers.pop((scope, entry.name), None)
            self._skip_resolve.pop((scope, entry.name), None)
            deferred.pop(entry.name, None)
            prev = entries.get(entry.name)
            if prev is not None:
                logger.info("Platform '%s' re-registered (was %s, now %s)", entry.name, prev.source, entry.source)
            entries[entry.name] = entry
            logger.debug("Registered platform adapter: %s (%s)", entry.name, entry.source)

    def forget_failed_loads(self, scope: Optional[str], *, names: Optional[set[str]] = None) -> None:
        """Drop *scope*'s failed-load and rearmer records (all of them, or only *names* on targeted
        unload): a force reload or targeted unload re-decides which of that profile's plugins exist,
        and one disabled or removed since its import failed must stop holding back YAML cleanup or
        retaining a rearmer closure. Other profiles' records stay: their plugins were not reloaded."""
        with self._lock:
            if names is None:
                self._failed_loads = {key for key in self._failed_loads if key[0] != scope}
                self._rearmers = {key: fn for key, fn in self._rearmers.items() if key[0] != scope}
            else:
                self._failed_loads = {
                    key for key in self._failed_loads if not (key[0] == scope and key[1] in names)
                }
                self._rearmers = {
                    key: fn for key, fn in self._rearmers.items()
                    if not (key[0] == scope and key[1] in names)
                }

    def unregister(self, name: str, *, scope: Optional[str] = None) -> bool:
        """Remove a platform entry. Returns True if it existed."""
        with self._lock:
            inferred_scope = scope if scope is not None else _caller_plugin_scope()
            active_scope = inferred_scope or self.current_scope_key()
            entries, deferred = self._scope_maps(active_scope)
            if inferred_scope is not None or name in entries or name in deferred:
                deferred.pop(name, None)
                self._rearmers.pop((active_scope, name), None)
                self._skip_resolve.pop((active_scope, name), None)
                removed = entries.pop(name, None) is not None
                self._prune_scope(active_scope)
                return removed
            self._deferred.pop(name, None)
            self._rearmers.pop((None, name), None)
            self._skip_resolve.pop((None, name), None)
            return self._entries.pop(name, None) is not None

    def _load_pending(self, scope: str, name: str) -> bool:
        """True when a lookup of *name* must run/await a deferred loader (lock held)."""
        _entries, deferred = self._scope_maps(scope)
        return (
            name in deferred or (name not in self._entries and name in self._deferred)
            or (scope, name) in self._inflight or (None, name) in self._inflight
        )

    def get(self, name: str) -> Optional[PlatformEntry]:
        """Look up a platform entry by name."""
        scope = self.current_scope_key()
        with self._lock:
            entries, _deferred = self._scope_maps(scope)
            needs_resolve = name not in entries and self._load_pending(scope, name)
            needs_rearm = (
                not needs_resolve and name not in entries and name not in self._entries
                and ((scope, name) in self._failed_loads or (None, name) in self._failed_loads)
            )
        if needs_rearm:
            self._rearm_failed(scope, names={name})
            with self._lock:
                entries, _deferred = self._scope_maps(scope)
                needs_resolve = name not in entries and self._load_pending(scope, name)
        if needs_resolve:
            self._resolve(name, scope)
        with self._lock:
            entries, _deferred = self._scope_maps(scope)
            return entries.get(name) or self._entries.get(name)

    def all_entries(self) -> list[PlatformEntry]:
        """Return all registered platform entries."""
        self._resolve_all()
        with self._lock:
            return list({**self._entries, **self._scoped_entries.get(self.current_scope_key(), {})}.values())

    def plugin_entries(self) -> list[PlatformEntry]:
        """Return only plugin-registered platform entries."""
        return [e for e in self.all_entries() if e.source == "plugin"]

    def registered_names(self) -> set[str]:
        """Concrete and deferred names (current profile scope AND process-global, like
        ``is_registered``) without loading adapters."""
        with self._lock:
            entries, deferred = self._scope_maps(self.current_scope_key())
            return entries.keys() | deferred.keys() | self._entries.keys() | self._deferred.keys()

    def required_env_names(self) -> set[str]:
        """``required_env`` of every loaded entry (current profile scope AND process-global) without
        loading deferred adapters; the child-env scrub reads this on every spawn."""
        with self._lock:
            entries, _deferred = self._scope_maps(self.current_scope_key())
            return {n for e in (*self._entries.values(), *entries.values())
                    for n in e.required_env if isinstance(n, str)}

    def is_registered(self, name: str) -> bool:
        # A deferred (not-yet-imported) platform still counts as registered so cheap membership
        # checks (toolset resolution, webhook deliver-target checks) never trigger a heavy import.
        with self._lock:
            scope = self.current_scope_key()
            entries, _deferred = self._scope_maps(scope)
            return name in entries or name in self._entries or self._load_pending(scope, name)

    @staticmethod
    @contextlib.contextmanager
    def deps_resolved_off_loop(deps_ok: Optional[bool]):
        """Scope in which ``create_adapter`` reuses *deps_ok* from an ``ensure_deps`` the caller already
        ran in an executor, so neither the probe nor a failed install re-runs on the event loop."""
        token = _OFF_LOOP_DEPS_RESULT.set(deps_ok)
        try:
            yield
        finally:
            _OFF_LOOP_DEPS_RESULT.reset(token)

    @staticmethod
    def _deps_present(entry: PlatformEntry) -> bool:
        """The passive probe: ``check_fn``, retried once after adopting dependencies published since boot."""
        def _probe() -> bool:
            try:
                return bool(entry.check_fn())
            except Exception as e:  # health: allow BLE001 -- plugin code; a raising probe reads as deps missing
                logger.warning("Platform '%s' check_fn raised: %s", entry.label, e)
                return False
        if _probe():
            return True
        from hermes_cli.plugins_loader import adopt_published_dependencies
        # The plugin's dependencies were published after this process booted (a gateway-start or mid-run
        # install): its adapter can be built now, without a restart.
        return bool(adopt_published_dependencies()) and _probe()

    def needs_install(self, name: str) -> bool:
        """Blocking. Whether building *name*'s adapter would first run its dependency installer: the
        passive probe fails and the entry has one. Never installs."""
        entry = self.get(name)
        return entry is not None and entry.ensure_deps_fn is not None and not self._deps_present(entry)

    def ensure_deps(self, name: str) -> Optional[bool]:
        """Passive probe, then the ACTIVE installer when deps are missing; None when *name* has no
        entry. Blocking (``ensure_deps_fn`` may run a pm install for minutes): the gateway calls it
        through an executor before ``create_adapter`` so the install never stalls its event loop."""
        entry = self.get(name)
        if entry is None:
            return None
        resolved = _OFF_LOOP_DEPS_RESULT.get()
        if resolved is not None:
            return resolved
        deps_ok = self._deps_present(entry)
        if not deps_ok and entry.ensure_deps_fn is not None:
            # The ONE place the active installer runs: the platform is enabled+configured
            # and about to connect, so an install is what the user wants.
            logger.info("Platform '%s' dependencies missing — attempting install...", entry.label)
            try:
                deps_ok = bool(entry.ensure_deps_fn())
            except Exception as e:  # health: allow BLE001 -- plugin installer; a failed install reads as deps missing
                logger.warning("Platform '%s' dependency install raised: %s", entry.label, e)
                deps_ok = False
        if not deps_ok:
            hint = f" ({entry.install_hint})" if entry.install_hint else ""
            logger.warning("Platform '%s' requirements not met%s", entry.label, hint)
        return deps_ok

    def create_adapter(self, name: str, config: Any) -> Optional[Any]:
        """Create an adapter instance for *name*; None when no entry exists, deps are missing
        and cannot be installed, ``validate_config`` fails, or the factory raises."""
        entry = self.get(name)
        if entry is None or not self.ensure_deps(name):
            return None
        if entry.validate_config is not None:
            try:
                if not entry.validate_config(config):
                    logger.warning("Platform '%s' config validation failed", entry.label)
                    return None
            except Exception as e:
                logger.warning("Platform '%s' config validation error: %s", entry.label, e)
                return None
        try:
            adapter = entry.adapter_factory(config)
        except Exception as e:
            logger.error("Failed to create adapter for platform '%s': %s", entry.label, e, exc_info=True)
            return None
        if adapter is not None and not entry.credential_exclusive:
            adapter.credential_exclusive = False  # read by GatewayRunner._adapter_credential_claim
        return adapter


# Module-level singleton
platform_registry = PlatformRegistry()
