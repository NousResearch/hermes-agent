"""The ``register_<category>_provider`` table behind :class:`hermes_cli.plugins.PluginContext`.

Every ``register_<category>_provider`` shares one body (:meth:`PluginContext._register_scoped_provider`):
type-check, register in the scope-keyed process-global registry, lease the slot so unload restores
the displaced entry. Each row backs one explicit ``PluginContext`` method of the same name, decorated
with :func:`scoped_provider_registrar` (which gives it the row's docstring) and calling
:func:`register_scoped_provider`. Rows: (method, kind,
registry module, base-class module:attr, label, docstring, options). ``normalize``: ``strip``
(default), ``lower`` (strip+lowercase) or ``None`` (raw name). ``admit``: ``module:function`` taking
the plugin's manifest and returning why it may not register this kind ("" = it may), judged under the
manager's home before the registry is touched. ``identity``: a registry function judging the provider's
name without running its code, before the shared body reads ``provider.name`` (``ValueError`` = refused,
logged with ``reject_message``). Object-taking rows also need a
``plugin_isolation.HOST_OBJECT_BASES`` entry so the provider works under ``plugins.isolation: host``.
"""

from __future__ import annotations

import importlib
import logging
from typing import Any, Callable, Optional

from hermes_cli.plugins_loader import _plugin_home_scope, _serialized_replacement

logger = logging.getLogger(__name__)

_SCOPED_PROVIDER_REGISTRARS: tuple[tuple[str, str, str, str, str, str, dict[str, Any]], ...] = (
    ("register_skill_catalog", "skill_catalog", "hermes_cli.skill_catalog.registry",
     "hermes_cli.skill_catalog:SkillCatalogProvider", "skill catalog",
     "Experimental: register a consent-gated skill catalog with provider-owned effects. "
     "Profile-scoped, removed on unload, supported in host isolation.",
     {"normalize": None, "reject_message": "Plugin '%s' skill catalog rejected: %s",
      "admit": "hermes_cli.skill_catalog.registry:admission_error",
      "descriptor_key": "registration_key", "context_register": "register_catalog"}),
    ("register_login_backend", "login_backend", "agent.vault_backend_registry",
     "agent.vault_backends.base:LoginBackend", "login backend",
     "Register a trusted in-process browser-vault LoginBackend; explicit vault.<name>.enabled "
     "is required. Registration is profile-scoped and removed on plugin unload. "
     "Backend instances must read active-profile configuration lazily. Accepted only from bundled "
     "plugins and catalog installs at tier verified or official.",
     {"normalize": None, "reject_message": "Plugin '%s' login backend rejected: %s",
      "admit": "hermes_cli.plugins_cmd_catalog:login_backend_provenance_error", "identity": "static_name"}),
    ("register_browser_page_backend", "browser_page_backend", "agent.browser_page_registry",
     "agent.browser_page_backend:BrowserPageBackend", "browser page backend",
     "Register an :class:`agent.browser_page_backend.BrowserPageBackend` so ``browser_vault`` inspects and "
     "fills the pages of a browser with no CDP endpoint (Camofox). Profile-scoped, removed on plugin "
     "unload; accepted only from bundled plugins and catalog installs at tier verified or official.",
     {"reject_message": "Plugin '%s' browser page backend rejected: %s",
      "admit": "hermes_cli.plugins_cmd_catalog:browser_page_backend_provenance_error"}),
    ("register_image_gen_provider", "image_gen_provider", "agent.image_gen_registry",
     "agent.image_gen_provider:ImageGenProvider", "image_gen provider",
     "Register an :class:`agent.image_gen_provider.ImageGenProvider`; "
     "``provider.name`` is matched by ``image_gen.provider``.", {"article": "an"}),
    ("register_video_gen_provider", "video_gen_provider", "agent.video_gen_registry",
     "agent.video_gen_provider:VideoGenProvider", "video_gen provider",
     "Register an :class:`agent.video_gen_provider.VideoGenProvider`; "
     "``provider.name`` is matched by ``video_gen.provider``.", {}),
    ("register_web_search_provider", "web_search_provider", "agent.web_search_registry",
     "agent.web_search_provider:WebSearchProvider", "web provider",
     "Register an :class:`agent.web_search_provider.WebSearchProvider`; "
     "``provider.name`` is matched by ``web.search_backend`` / ``web.extract_backend`` / ``web.backend``.",
     {}),
    ("register_browser_provider", "browser_provider", "agent.browser_registry",
     "agent.browser_provider:BrowserProvider", "browser provider",
     "Register an :class:`agent.browser_provider.BrowserProvider`; "
     "``provider.name`` is matched by ``browser.cloud_provider`` (consulted by "
     "``browser.session_cloud.get_cloud_provider``).", {}),
    ("register_terminal_environment_provider", "terminal_environment_provider",
     "agent.terminal_env_registry", "agent.terminal_env_provider:TerminalEnvironmentProvider",
     "terminal environment provider",
     "Register a :class:`agent.terminal_env_provider.TerminalEnvironmentProvider`; ``provider.name`` "
     "is matched by ``terminal.backend`` when no built-in backend has that name. Built-in names (local, "
     "docker, modal, daytona, vercel_sandbox, ssh) are rejected — plugins never shadow "
     "in-tree backends.",
     {"normalize": "lower", "reject_message": "Plugin '%s' terminal environment provider rejected: %s"}),
    ("register_secret_source", "secret_source", "agent.secret_sources.registry",
     "agent.secret_sources.base:SecretSource", "secret source",
     "Register a :class:`agent.secret_sources.base.SecretSource`, run by ``load_hermes_dotenv()`` "
     "(after ``~/.hermes/.env``, before credentials are read) when ``secrets.<name>`` is enabled. The "
     "orchestrator owns ordering/precedence/provenance; the source only fetches. Since dotenv usually "
     "loads before discovery, the manager re-pulls enabled plugin sources afterwards.",
     {"normalize": None, "register": "register_source", "param": "source"}),
    ("register_tts_provider", "tts_provider", "agent.tts_registry",
     "agent.tts_provider:TTSProvider", "TTS provider",
     "Register an :class:`agent.tts_provider.TTSProvider`; ``provider.name`` is matched by "
     "``tts.provider`` unless it is a built-in name (rejected with a warning) or a "
     "``tts.providers.<name>: type: command`` entry shares it (command-providers win).",
     {"normalize": "lower"}),
    ("register_transcription_provider", "transcription_provider", "agent.transcription_registry",
     "agent.transcription_provider:TranscriptionProvider", "transcription provider",
     "Register an :class:`agent.transcription_provider.TranscriptionProvider`; ``provider.name`` is "
     "matched by ``stt.provider`` unless it is a built-in name (rejected) or a ``stt.providers.<name>: "
     "type: command`` entry shares it (command-providers win).", {"normalize": "lower"}),
    ("register_delegation_provider", "delegation_provider", "agent.delegation_registry",
     "agent.delegation_provider:DelegationProvider", "delegation provider",
     "Register an :class:`agent.delegation_provider.DelegationProvider`; ``provider.name`` is matched by "
     "``delegation.backend``. It decides each ``delegate_task`` task's route (model/provider or a Hermes "
     "profile) and may add per-task schema parameters; core keeps the subagent lifecycle.",
     {"normalize": "lower"}),
    ("register_screen_provider", "screen_provider", "bots.desktop.screen_registry",
     "bots.desktop.screen_provider:BotScreenProvider", "screen provider",
     "Register a :class:`bots.desktop.screen_provider.BotScreenProvider` that serves a profile's Bot Screen "
     "(the Screen pane, ``/api/display/ws``, Take Over / Hand Back) from wherever the plugin runs instead of "
     "core's Linux desktop. ``provider.serves(profile_key)`` is asked per call and per profile; a profile it "
     "does not claim keeps core behaviour. Core keeps the Host/Origin policy, the single-use display ticket "
     "and the control lease, and puts frames through its lease-gated bridge, so the provider never sees an "
     "unauthenticated viewer and inherits Take Over / Hand Back.",
     {"reject_message": "Plugin '%s' screen provider rejected: %s"}),
)

_NAME_NORMALIZERS: dict[Optional[str], Optional[Callable[[str], str]]] = {
    "strip": lambda n: n.strip(), "lower": lambda n: n.strip().lower(), None: None,
}


def _resolve(ref: str) -> Any:
    module, attr = ref.split(":")
    return getattr(importlib.import_module(module), attr)


_ROWS_BY_METHOD = {row[0]: row for row in _SCOPED_PROVIDER_REGISTRARS}


def _register_with_row(ctx, provider, kind, registry_mod, base_ref, label, options, normalize_fn):
    """The body every ``register_<category>_provider`` runs for its row (admit, identity, shared body)."""
    register_name = options.get("register")
    admit, identity = options.get("admit"), options.get("identity")
    if admit:
        with _plugin_home_scope(ctx._manager.owner_home):
            refusal = _resolve(admit)(ctx.manifest)
        if refusal:
            logger.warning(options["reject_message"], ctx.manifest.name, refusal)
            return None
    registry = importlib.import_module(registry_mod)
    if identity:
        try:
            getattr(registry, identity)(provider)
        except ValueError as exc:
            logger.warning(options["reject_message"], ctx.manifest.name, exc)
            return None
    key_override = None
    if options.get("descriptor_key"):
        try:
            key_override = getattr(registry, options["descriptor_key"])(ctx, provider)
        except ValueError as exc:
            logger.warning(options["reject_message"], ctx.manifest.name, exc)
            return None
    if options.get("context_register"):
        register_name = options["context_register"]
        register = lambda obj, **kw: getattr(registry, register_name)(ctx, obj, **kw)
    else:
        register = getattr(registry, register_name) if register_name else None
    handle = ctx._register_scoped_provider(
        provider, kind=kind, base_class=_resolve(base_ref),
        registry=registry, label=label, article=options.get("article", "a"), normalize=normalize_fn,
        register=register, key_override=key_override,
        reject_message=options.get("reject_message"),
    )
    if handle is not None and key_override is not None:
        handle.publish = lambda: registry.publish(key_override, scope=ctx._manager.scope_key)
        ctx._staged.append(handle)
    return handle


def has_scoped_provider(family: str, name: str, scope: str) -> bool:
    """Use the registrar's registry and exact profile slot, without returning the provider."""
    row = _ROWS_BY_METHOD.get(f"register_{family}_provider")
    if row is None:
        raise ValueError(f"Unknown scoped provider family: {family}")
    registry = importlib.import_module(row[2])
    return registry.snapshot_registration(name, scope=scope) is not None


def register_scoped_provider(ctx, method_name: str, provider: Any):
    """Run ``ctx.<method_name>(provider)`` from its ``_SCOPED_PROVIDER_REGISTRARS`` row."""
    _name, kind, registry_mod, base_ref, label, _doc, options = _ROWS_BY_METHOD[method_name]
    normalize_fn = _NAME_NORMALIZERS[options.get("normalize", "strip")]
    return _register_with_row(ctx, provider, kind, registry_mod, base_ref, label, options, normalize_fn)


def scoped_provider_registrar(method):
    """Decorate the explicit ``PluginContext.<row method>``: the row's docstring + one replacement transaction."""
    method.__doc__ = _ROWS_BY_METHOD[method.__name__][5]
    return _serialized_replacement(method)


def make_scoped_provider_registrar(method_name, kind, registry_mod, base_ref, label, doc, options):
    """Build one ``register_<category>_provider`` method from a ``_SCOPED_PROVIDER_REGISTRARS`` row.

    ``PluginContext`` now spells its registrars out; this stays importable (and from
    ``hermes_cli.plugins``) for callers that build one from a row, as on main.
    """
    normalize_fn = _NAME_NORMALIZERS[options.get("normalize", "strip")]

    def register(self, provider):
        return _register_with_row(self, provider, kind, registry_mod, base_ref, label, options, normalize_fn)

    def register_source(self, source):  # secret sources: ``source``
        return register(self, source)

    method = register_source if options.get("param") == "source" else register
    method.__name__, method.__qualname__, method.__doc__ = method_name, f"PluginContext.{method_name}", doc
    return _serialized_replacement(method)
