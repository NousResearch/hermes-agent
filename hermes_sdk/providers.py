"""Standalone provider contracts. Discovery, configuration and activation belong to the host.

Only the six SDK-owned ABCs support ``Plugin.provider`` and ``bind_*``.
The structural protocols in ``PROVIDER_ROLES`` are transitional inspection
views, not registration contracts. Concrete host adapters for context engines,
secret sources, web search, image and video generation are planned separately.
Until then, use the existing host ABCs and loaders for these roles.

Text-to-Speech Provider ABC.

Providers register via ``PluginContext.register_tts_provider()`` and service
``text_to_speech`` only when ``tts.provider`` names neither a built-in
(``BUILTIN_TTS_PROVIDERS`` in :mod:`tools.tts_tool`; the registry rejects
colliding names) nor a ``tts.providers.<name>: type: command`` entry (config is
more local than a plugin install, so it wins). :meth:`TTSProvider.synthesize`
should raise on failure — the dispatcher builds the ``{success: False}`` envelope.

Transcription Provider ABC — pluggable speech-to-text backends.

Providers register via :meth:`PluginContext.register_transcription_provider`; the one named
by ``stt.provider`` services :func:`speech.transcription.transcriber.transcribe_audio` **when that
name is not a built-in** (built-ins always win; ``HERMES_LOCAL_STT_COMMAND`` stays on the
built-in ``local_command`` path). :meth:`TranscriptionProvider.transcribe` envelope:
``success`` bool, ``transcript`` str (empty on failure), ``provider`` str, ``error`` str
(only when success=False).

Browser Provider ABC: pluggable cloud browser backends (Browserbase, Browser Use, Firecrawl, …).

Providers register via :meth:`PluginContext.register_browser_provider`; the active one (selected by
``browser.cloud_provider``) supplies the CDP browser ``browser_exec`` drives in cloud mode. They live in
``<repo>/plugins/browser/<name>/`` (built-in) or ``~/.hermes/plugins/browser/<name>/`` (user).

Session metadata contract (legacy ``CloudBrowserProvider`` shape; ``browser.session`` caches it
as-is). ``bb_session_id`` is a legacy key name kept verbatim — it holds the provider's session ID
regardless of provider::

    {
        "session_name": str,        # unique session label (logs only)
        "bb_session_id": str,       # provider session ID (for close/cleanup)
        "cdp_url": str,             # CDP websocket URL
        "expires_at": str,          # optional provider-authoritative ISO timestamp
        "features": dict,           # feature flags that were enabled
        "external_call_id": str,    # optional, managed-gateway billing key
    }

Delegation Provider ABC.

A delegation provider decides HOW one ``delegate_task`` task becomes a child run: which model,
provider, endpoint and reasoning effort the child uses, or which Hermes profile it runs as. It may
also add per-task parameters to the ``delegate_task`` schema (an enum of profile names, of titled
model options, ...). Providers register via :meth:`PluginContext.register_delegation_provider`;
``delegation.backend`` in config.yaml selects the active one (unset = ``default``, today's
behaviour, provided by the bundled ``plugins/delegation/default`` plugin). Core keeps the whole lifecycle (spawn, isolation, roles, depth, concurrency,
background units, stop fan-out, results, ``output_schema``, progress); a provider only answers
"which route does this task take".

Everything crossing this interface is plain JSON data (no live agent objects), so a provider runs
unchanged in-process and under ``plugins.isolation: host``.

Route vocabulary (:meth:`DelegationProvider.route_task` returns a dict with any of):

* ``model``, ``provider``, ``base_url``, ``api_key``, ``api_mode``, ``request_overrides``,
  ``reasoning_effort``, ``fallback_providers`` - shaped exactly like the ``delegation`` config
  section and resolved by the same credential resolver ``delegation.*`` uses (empty route = the
  child inherits the parent's route, like an empty ``delegation`` section). An unknown
  ``reasoning_effort`` refuses the task.
* ``service_tier`` - ``normal``, ``fast`` or ``ultrafast``, checked like ``/fast`` against the
  resolved route (and, for ultrafast, the Codex account); a tier the route does not offer refuses
  the task, and the tier is re-applied after the child is built.
* ``profile`` - the name of a Hermes profile. Core runs the child as that profile: its config,
  primary model and credentials, skills, ``SOUL.md`` and terminal policy, bound through the same
  scope helpers a multiplexed gateway uses for a routed turn. A profile route ignores the other
  route keys; the profile's own config decides them.
* ``label`` - short text shown with the child's progress and result (e.g. the option title).

A backend's own settings live under ``delegation.backends.<backend name>`` (:meth:`DelegationProvider.settings`),
never beside the core ``delegation`` keys.

Terminal Environment Provider ABC.

Pluggable-backend interface for terminal execution environments (cloud sandboxes, remote
runners). Providers register via :meth:`PluginContext.register_terminal_environment_provider`;
:func:`terminal_backends.backends._create_environment` consults the registry for any ``TERMINAL_ENV``
/ ``terminal.backend`` value that is not a built-in (built-ins stay in ``terminal_backends/``;
third-party sandbox vendors do NOT have to live in core). :meth:`create_environment` returns
any ``BaseEnvironment`` duck type (``execute()``, ``cleanup()`` …); the factory stamps
``_hermes_backend_name`` on the result so file-path resolution can identify plugin backends.

Abstract base class for pluggable memory providers.

Plugins ship in ``plugins/memory/<name>/``, activated via ``memory.provider`` (ONE external
provider at a time). Lifecycle, driven by MemoryManager: initialize -> system_prompt_block /
prefetch / sync_turn per turn -> tool dispatch -> shutdown, plus optional ``on_*`` hooks.
"""

from __future__ import annotations

import abc
import contextvars
import logging
import re
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Optional, Protocol, TypeVar, runtime_checkable

from ._spi_base import CatalogProviderBase, ProviderBase

__all__ = [
    "CORE_MEMORY_PROVIDER_SENTINELS",
    "DEFAULT_OUTPUT_FORMAT",
    "INDICATOR_GLYPH",
    "PRE_COMPRESS_CHECKPOINT_API_VERSION",
    "PROVIDER_ROLES",
    "RESERVED_TASK_PARAMETERS",
    "ROUTE_KEYS",
    "TRIVIAL_PROMPT_RE",
    "VALID_OUTPUT_FORMATS",
    "BrowserProvider",
    "CatalogProviderBase",
    "ComputerUseProviderProtocol",
    "ContextEngineProtocol",
    "CronSchedulerProtocol",
    "DelegationProvider",
    "DelegationRouteError",
    "ImageGenProviderProtocol",
    "MemoryProvider",
    "ModelProviderProfileProtocol",
    "ProviderBase",
    "RecallStatus",
    "SecretSourceProtocol",
    "TTSProvider",
    "TerminalEnvironmentProvider",
    "TranscriptionProvider",
    "TranscriptionStreamSession",
    "VideoGenProviderProtocol",
    "WebSearchProviderProtocol",
    "bind_browser",
    "bind_delegation",
    "bind_memory",
    "bind_terminal_env",
    "bind_transcription",
    "bind_tts",
    "ctx_bound",
    "is_core_memory_provider",
    "is_trivial_prompt",
    "resolve_output_format",
    "resolve_type",
    "spawn_context_thread",
    "type_id",
]

logger = logging.getLogger(__name__)


DEFAULT_OUTPUT_FORMAT = "mp3"
VALID_OUTPUT_FORMATS = frozenset({"mp3", "wav", "ogg", "opus", "flac"})


class TTSProvider(CatalogProviderBase):
    """Abstract base class for a text-to-speech backend.

    Subclasses must implement :attr:`name` (rejected at registration if it
    collides with a built-in TTS provider name) and :meth:`synthesize`.

    Opting into the streaming voice path (CLI/TUI speaker, desktop speak-stream,
    gateway streaming audio): set :attr:`streams_pcm` and :attr:`stream_sample_rate`
    and make ``stream(text, format="pcm", ...)`` yield raw int16 little-endian mono
    PCM at that rate. Both are read (with :meth:`is_available`) each time a reply
    resolves its streamer, so they may be properties reflecting live state; a
    missing rate falls back to per-sentence :meth:`synthesize`. Unlike
    :meth:`synthesize`, ``stream()`` may run concurrently for consecutive
    sentences of one reply (the speaker prefetches up to 3), so it must be
    thread-safe.

    ``is_available()`` answers both the picker's readiness (``hermes tools``, the desktop Voice
    settings) and the dispatcher's gate, each inside the target profile's secret scope. Read
    credentials with :func:`agent.secret_scope.get_secret`, never ``os.environ``: one process serves
    several profiles and ``os.environ`` holds the launch profile's values.
    """

    streams_pcm: bool = False
    stream_sample_rate: Optional[int] = None

    def list_voices(self) -> list[dict[str, Any]]:
        """Voice catalog entries: ``{"id"}`` required; ``display`` / ``language``
        / ``gender`` / ``preview_url`` optional. Default: empty."""
        return []

    def default_voice(self) -> Optional[str]:
        """Id of the first voice entry, or None if not applicable."""
        voices = self.list_voices()
        return voices[0].get("id") if voices else None

    @abc.abstractmethod
    def synthesize(
        self, text: str, output_path: str, *, voice: Optional[str]=None, model: Optional[str]=None,
        speed: Optional[float]=None, format: str=DEFAULT_OUTPUT_FORMAT, ** extra: Any,
    ) -> str:
        """Synthesize ``text`` into ``output_path`` and return the written path.

        ``text`` is already truncated to the provider's max length and the
        parent directory exists. ``voice`` / ``model`` fall back to
        :meth:`default_voice` / :meth:`default_model` when None; ``speed`` is a
        rate multiplier providers may ignore. If ``format`` is unsupported, pick
        the closest equivalent and make ``output_path`` carry the right
        extension. Unknown ``extra`` keys must be ignored. Raise on failure.
        """

    def stream(
        self, text: str, *, voice: Optional[str] = None, model: Optional[str] = None,
        format: str = "opus", **extra: Any,
    ) -> Iterator[bytes]:
        """Stream synthesized audio bytes (optional).

        Default raises :class:`NotImplementedError`; the dispatcher then falls
        back to :meth:`synthesize` + read-whole-file. ``format`` defaults to
        ``opus`` because the primary streaming consumer is voice-bubble
        delivery (Telegram et al.), which requires Opus.
        """
        raise NotImplementedError(
            f"TTS provider {self.name!r} does not implement streaming "
            "synthesis. Use synthesize() instead, or implement stream() "
            "if your backend supports it."
        )

    def warm(self) -> None:
        """Speech output was just turned on; pre-load so the first reply is hot.
        Called from the TTS lease path when this is the configured provider.
        Best-effort; default no-op."""

    def release(self) -> None:
        """Last speech-output lease released; free resident resources (counterpart
        of :meth:`warm`). Best-effort; default no-op."""

    @property
    def voice_compatible(self) -> bool:
        """Whether output suits voice-bubble delivery (mirrors
        ``tts.providers.<name>.voice_compatible``): True → the gateway converts
        to Opus via ffmpeg if needed; False → regular audio attachment. Default
        False (opt in).

        See #17843.
        """
        return False


def resolve_output_format(value: Optional[str]) -> str:
    """Clamp an output_format to :data:`VALID_OUTPUT_FORMATS`; invalid values
    coerce to :data:`DEFAULT_OUTPUT_FORMAT` so the tool surface forgives agent
    mistakes instead of rejecting them."""
    v = value.strip().lower() if isinstance(value, str) else None
    return v if v in VALID_OUTPUT_FORMATS else DEFAULT_OUTPUT_FORMAT


class TranscriptionProvider(CatalogProviderBase):
    """Abstract base class for a speech-to-text backend.

    Subclasses must implement :attr:`name` (rejected at registration if it
    collides with a built-in STT name) and :meth:`transcribe`.

    ``is_available()`` answers both the picker's readiness (``hermes tools``, the desktop Voice
    settings) and the dispatcher's gate, each inside the target profile's secret scope. Read
    credentials with :func:`agent.secret_scope.get_secret`, never ``os.environ``: one process serves
    several profiles and ``os.environ`` holds the launch profile's values.
    """

    @abc.abstractmethod
    def transcribe(
        self, file_path: str, *, model: Optional[str] = None, language: Optional[str] = None, **extra: Any,
    ) -> dict[str, Any]:
        """Transcribe ``file_path`` (existence + size already validated) into the module envelope.

        Must NOT raise — convert exceptions to the error envelope. ``model`` None →
        :meth:`default_model`; ``language`` is an optional BCP-47 hint; ``extra`` may carry
        ``prompt`` (from ``stt.prompt`` or a ``pre_transcription`` hook) as a vocabulary hint;
        unknown keys must be ignored.
        """

    @property
    def streaming_capable(self) -> bool:
        """True when :meth:`open_stream_session` can transcribe live 16 kHz mono s16le PCM
        (``stt.streaming``). Default False: only the file-based :meth:`transcribe` is used."""
        return False

    def open_stream_session(
        self, *, language: Optional[str] = None, prompt: Optional[str] = None,
    ) -> TranscriptionStreamSession:
        """A single-use live session for one utterance (streaming-capable providers only)."""
        raise NotImplementedError(f"{self.name} does not support live streaming transcription")


class TranscriptionStreamSession(abc.ABC):
    """Live audio -> transcript for one utterance. ``push_audio`` receives 16 kHz mono s16le PCM in
    any chunk size from one feeder thread; ``finalize`` flushes and returns the standard envelope
    (``success``/``transcript``/``provider``/``error``) and must not raise."""

    @abc.abstractmethod
    def push_audio(self, chunk: bytes) -> None:
        """Feed one chunk of 16 kHz mono s16le PCM."""

    @abc.abstractmethod
    def finalize(self) -> dict[str, Any]:
        """End the session and return the transcription envelope (blocks until final)."""

    def partial_transcript(self) -> str:
        """Latest non-final text, polled for live captions. Default: none."""
        return ""


class BrowserProvider(ProviderBase):
    """Abstract base class for a cloud browser backend.

    Subclasses implement :attr:`name` (the ``browser.cloud_provider`` value), :meth:`is_available`, and
    the lifecycle trio :meth:`create_session` / :meth:`close_session` / :meth:`emergency_cleanup`.
    ``get_setup_schema`` may add ``"post_setup"`` naming a ``hermes tools`` install hook.
    """

    @abc.abstractmethod
    def is_available(self) -> bool:
        """True when this provider can service calls. Cheap check only (env var, token readable, dep
        importable) — must NOT make network calls; runs at tool-registration time and on every
        ``hermes tools`` paint."""

    @abc.abstractmethod
    def create_session(self, task_id: str) -> dict[str, object]:
        """Create a cloud browser session and return the metadata dict from the module docstring.
        May raise ``ValueError`` (missing credentials) or ``RuntimeError`` (network / API failure);
        the dispatcher surfaces these to the user."""

    @abc.abstractmethod
    def close_session(self, session_id: str) -> bool:
        """Release a cloud session by provider session ID. Returns True on success, False on failure;
        should not raise (log and return False so the dispatcher's cleanup loop keeps moving)."""

    @abc.abstractmethod
    def emergency_cleanup(self, session_id: str) -> None:
        """Best-effort teardown from atexit / signal handlers. Must tolerate missing credentials and
        network errors; must not raise."""


#: Per-task property names core owns. A provider-declared parameter with one of these names is
#: refused at schema-build time: plugins add parameters, they never redefine core ones, and the
#: raw route fields (``provider``/``model``/``base_url``/``api_key``) never become model-facing.
RESERVED_TASK_PARAMETERS = frozenset({
    "goal", "context", "index", "output_schema", "images", "group", "role", "toolsets",
    "acp_command", "acp_args", "provider", "model", "base_url", "api_key", "api_mode",
})

#: Keys a route may carry; anything else in a provider's answer is ignored.
ROUTE_KEYS = frozenset({
    "model", "provider", "base_url", "api_key", "api_mode", "request_overrides",
    "reasoning_effort", "service_tier", "fallback_providers", "profile", "label",
})


class DelegationRouteError(ValueError):
    """Raised by :meth:`DelegationProvider.route_task` to refuse a task; the message becomes the
    ``delegate_task`` tool error the model reads, so phrase it as an instruction."""


class DelegationProvider(ProviderBase):
    """Abstract base class for a pluggable delegation strategy.

    :attr:`name` is the ``delegation.backend`` value. Every method receives ``config``, the
    ``delegation`` section of the active profile's config.yaml (read-only): ``dict(config)`` is the
    default route, and :meth:`settings` is this backend's own block, ``delegation.backends.<name>``.
    """

    def settings(self, config: Mapping[str, Any]) -> Mapping[str, Any]:
        """This backend's settings: ``delegation.backends.<name>`` (empty when unset or not a mapping)."""
        backends = config.get("backends") if isinstance(config, Mapping) else None
        own = backends.get(self.name) if isinstance(backends, Mapping) else None
        return own if isinstance(own, Mapping) else {}

    @property
    def summary(self) -> str:
        """One user-facing line for backend pickers (``/delegation``); never shown to the model."""
        return ""

    @property
    def route_keys(self) -> tuple[str, ...]:
        """Keys of this backend's own route entries, beyond core's route fields, that settings editors may write and
        must keep (e.g. a per-route ``daybreak`` opt-in). Editors offer a control only when its key is listed here,
        so an older plugin never gets a setting it would ignore. The backend validates their values itself."""
        return ()

    def is_available(self) -> bool:
        """Whether this provider can run here. MUST NOT make network calls. False fails delegation closed: a
        ``delegate_task`` call under this backend is a tool error naming it, never a run on another route."""
        return True

    def task_parameters(self, config: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        """Extra per-task JSON-schema properties, ``{name: schema}``, merged into
        ``delegate_task``'s ``tasks.items.properties``.

        Called when the tool definitions are built for a session, never mid-conversation, and the
        result must be deterministic for a given ``config`` (same input, same bytes): the schema
        is part of the cached prompt prefix. Names in :data:`RESERVED_TASK_PARAMETERS` are
        refused. An ``enum`` here is enforced by core before :meth:`route_task` runs, and a task
        carrying a parameter this method did not declare is refused before it reaches you.
        """
        return {}

    def description(self, config: Mapping[str, Any]) -> str:
        """Optional guidance appended to the ``delegate_task`` description (same caching rule
        as :meth:`task_parameters`)."""
        return ""

    @abc.abstractmethod
    def route_task(self, task: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
        """Return the route for one task (vocabulary in the module docstring).

        ``task`` carries ``goal``, ``context``, ``index`` and the values the model supplied for
        this provider's :meth:`task_parameters` (absent when omitted). Raise
        :class:`DelegationRouteError` to refuse the task.
        """


class TerminalEnvironmentProvider(ProviderBase):
    """Abstract base class for a pluggable terminal execution backend.

    :attr:`name` is the ``terminal.backend`` / ``TERMINAL_ENV`` value (``[a-z0-9_]``); the
    registry rejects built-in backend names.

    Classification contract — each core policy decision that was historically a frozenset of
    built-in names is a declarative attribute so a new backend cannot silently miss one:

    * ``is_remote`` — commands run off-host: suppresses host OS/home/cwd hints in the system
      prompt, the host Python probe, and remote-aware skill env handling.
    * ``is_container`` — own filesystem rooted away from the host: container resource config
      passed through, host-looking cwds sanitized, file tools use container path resolution.
    * ``skip_container_guards`` — sandbox disposable enough to skip dangerous-command approval
      prompts. Defaults to ``is_container``; backends that can mount host paths override to False.
    * ``cache_path_base`` — where auto-synced ``~/.hermes/cache`` files land inside the backend
      (``"~/.hermes"``, ``"/root/.hermes"``), or ``None`` when host paths remain correct.
    * ``strip_env_keys`` — vendor credential env vars, stripped from every subprocess the agent
      spawns so a model-authored command can never read them.
    * ``session_isolated_when_nonpersistent`` — non-persistent mode gives each session its own
      sandbox identity; opt in when a shared name would let two ephemeral runs destroy each other.
    * ``default_cwd`` — where commands start when ``terminal.cwd`` is unset or unusable there: an
      absolute in-sandbox path, or ``"~"`` for each sandbox's own home. With ``"~"``,
      ``create_environment`` receives ``cwd="~"`` (never expanded on the host) and the environment sets
      ``self.cwd`` to the absolute home it resolved; commands may also arrive with ``cwd="~"``.
      ``None`` keeps the generic ``/root``.
    * ``supports_streams`` — environments implement ``exec_prefix(*, user=None, interactive=True)``:
      a local argv that runs its remainder (``bash -c <script>``, passed through as separate words)
      inside the sandbox with stdin/stdout open, or ``None`` when it cannot right now. Bot Desktop,
      ``computer_use`` and the browser then follow the terminal into this backend, as they do for
      docker/ssh, instead of refusing.

    * ``serves_hosted_scopes`` — the backend runs a hosted tenant's agent: every tool of a hosted scope
      (terminal, code execution, background processes, file tools) runs in its environment, and a
      hosted scope refuses any backend without it (built-ins included). See below.

    ``default_cwd`` home resolution and ``exec_prefix`` need the environment object itself, so they
    work for in-process plugins only; under ``plugins.isolation: host`` the environment reaches Hermes
    as an opaque placeholder and Bot Desktop placement refuses a ``supports_streams`` backend.

    **Hosted scopes** (``terminal_backends/hosted_scope.py``). With a hosted
    :class:`hermes_scope.Scope` bound, the sandbox is the agent's: its identity is
    ``SandboxIdentity(scope.tenant, scope.agent)`` and nothing else, so one agent has one sandbox
    whatever task or session a tool call carries. :meth:`create_environment` then also receives
    ``scope=`` (the bound scope) and ``sandbox=`` (the identity), and ``task_id`` is the identity's
    key. The environment it returns is wrapped by core in ``ScopedEnvironment``, which refuses any call
    made under another agent's scope (or under none) before it reaches the backend, and passes the
    bound scope as ``scope=`` to every operation. The environment must implement the hosted operation
    interface (``sandbox_scope.require_hosted_interface``: ``execute``, ``cleanup``, ``stop_idle`` (suspend:
    the workspace is kept and resumes on the next call; an idle hosted sandbox is never destroyed instead)
    and the long-lived process methods, plus ``fetch_file``/``fetch_realpath``/``get_temp_dir`` when
    present, each accepting ``scope=``) or it is refused at creation. The streams core hands back are proxies
    that refuse every pipe and ``poll`` operation under another agent's scope. The long-lived process
    methods are:

    * ``start_process(name, argv, *, child_env=None, scope)`` → ``ProcessStream`` with stdin and stdout
      open as byte pipes; ``attach_process(name, *, scope)`` → the running process's stream, or
      ``None``; ``stop_process(name, *, scope)`` → whether one was stopped. ``name`` is unique per
      sandbox. Suspending the sandbox once such a process is idle-stopped, and network isolation
      between sandboxes, are the backend's.

    Credentials never reach a hosted sandbox as values from the secret store; no credential broker
    exists yet, so core passes none.
    """

    is_remote: bool = True
    is_container: bool = True
    session_isolated_when_nonpersistent: bool = False
    supports_streams: bool = False
    serves_hosted_scopes: bool = False

    @property
    def description(self) -> str:
        """One-line description shown in backend pickers."""
        return f"Run commands in a {self.display_name} environment."

    @property
    def skip_container_guards(self) -> bool:
        return self.is_container

    @property
    def cache_path_base(self) -> Optional[str]:
        return None

    @property
    def default_cwd(self) -> Optional[str]:
        return None

    @property
    def strip_env_keys(self) -> frozenset:
        return frozenset()

    @property
    def env_description(self) -> str:
        """Prompt-builder fallback for where commands run when the live probe fails (e.g. ``"a Daytona workspace (Linux)"``)."""
        return f"a {self.display_name} environment (likely Linux)"

    @abc.abstractmethod
    def is_available(self) -> bool:
        """True when this backend can service commands. Cheap, NO network calls: runs during UI paints."""

    def check_requirements(self, config: dict[str, Any]) -> bool:
        """Full requirements check with the merged terminal env config; log actionable errors before returning False."""
        return self.is_available()

    def probe(self) -> tuple[str, str]:
        """Dashboard picker health ``(status, detail)``; status ``ready``/``needs_setup``/``unavailable``. Never raise; <~2s."""
        return ("ready", "") if self.is_available() else ("needs_setup", f"{self.display_name} is not configured.")

    def setup_instructions(self) -> list[str]:
        """Lines printed by ``hermes setup`` after selection (the wizard persists ``terminal.backend`` itself)."""
        return []

    def post_setup(self) -> None:
        """Optional interactive hook run by ``hermes setup`` after selection (prompt for tokens, install SDKs)."""

    def doctor_checks(self) -> list[tuple[bool, str, str]]:
        """``hermes doctor`` rows ``(ok, label, detail)``; default reflects :meth:`is_available`."""
        try:
            ok = bool(self.is_available())
        except Exception:  # health: allow BLE001 -- doctor reports unavailable on any plugin probe error
            ok = False
        return [(ok, f"{self.display_name} backend", "(configured)" if ok else "(not configured — see setup instructions)")]

    @abc.abstractmethod
    def create_environment(
        self, *, cwd: str, timeout: int, task_id: str = "default", image: Optional[str] = None,
        container_config: Optional[dict[str, Any]] = None, **kwargs: Any,
    ):
        """Create an execution environment (``BaseEnvironment`` duck type). MUST accept ``**kwargs`` and ignore
        unknown keys so the factory can evolve without breaking older plugins. ``task_id`` keys reuse/persistence;
        ``container_config`` carries ``container_cpu/memory/disk/persistent`` when :attr:`is_container`.
        Inside a hosted scope (only for :attr:`serves_hosted_scopes`) it also receives ``scope`` and
        ``sandbox``; the sandbox to create or resume is ``sandbox`` alone."""


def ctx_bound(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Bind ``fn`` to the CALLER's contextvars for another thread/executor. Profile isolation
    is a ContextVar-scoped HERMES_HOME override plus the per-turn secret scope; a worker started
    with an empty context silently lands on the default profile (or fails closed on secrets)."""
    ctx = contextvars.copy_context()
    return lambda *args, **kwargs: ctx.run(fn, *args, **kwargs)


def spawn_context_thread(target: Callable[..., Any], *, name: str, daemon: bool = True,
                         args: tuple = (), kwargs: Optional[dict[str, Any]] = None) -> threading.Thread:
    """Unstarted thread running *target* under the spawner's contextvars (see :func:`ctx_bound`).
    Every memory-provider background job (prefetch, sync, writer loops) must go through this."""
    return threading.Thread(  # health: allow HX012 -- ctx_bound runs the target in the copied context
        target=ctx_bound(target), args=args, kwargs=kwargs, name=name, daemon=daemon,
    )

# v1 = best-effort on_pre_compress() with the raw message list; v2 = opt-in fail-closed
# checkpoint (normalized evidence handoff + strict-mode failure propagation).
PRE_COMPRESS_CHECKPOINT_API_VERSION = 2

# Default glyph for recall indicators; providers may use their own brand mark.
INDICATOR_GLYPH = "🧠"

# ``memory.provider`` values that mean "the built-in store, no external plugin". The built-in
# store is core: doctor, migration and dependency refresh must never look these up as plugins.
CORE_MEMORY_PROVIDER_SENTINELS = frozenset({"", "default", "builtin", "built-in", "none"})


def is_core_memory_provider(name: Optional[str]) -> bool:
    """True when ``memory.provider`` selects the built-in store rather than an external plugin."""
    return str(name or "").strip().lower() in CORE_MEMORY_PROVIDER_SENTINELS


@dataclass(frozen=True)
class RecallStatus:
    """What the last prefetch injected, for the deterministic recall indicator
    (``MemoryManager.describe_recall``). ``count == 0`` means content without a
    discrete count (e.g. a synthesized reflect answer) and renders generically."""

    provider_label: str
    count: int
    glyph: str = INDICATOR_GLYPH


# Prompts with no semantic signal; single source of truth for the core prefetch gate and
# provider-side classifiers. Anchored and followed only by whitespace/punctuation, so
# "k8s"/"yolo"/"note" do NOT match while "hi!"/"thanks :)"/"done???" do.
TRIVIAL_PROMPT_RE = re.compile(
    r'^(yes|no|ok|okay|sure|thanks|thank you|y|n|yep|nope|yeah|nah|'
    r'hi|hey|hello|yo|sup|'
    r'continue|go ahead|do it|proceed|got it|cool|nice|great|done|next|lgtm|k)'
    r'[\s!?.:;,"' + "'" + r'~\u2018\u2019\u201c\u201d\u2014\u2013\u2026()\[\]{}<>*&^%$#@!+=`\u00a0]*$',
    re.IGNORECASE,
)


def is_trivial_prompt(text: Optional[str]) -> bool:
    """True for empty input, slash commands and bare greetings/acknowledgements (skipping
    recall saves a round-trip and keeps stale context from derailing one-word replies)."""
    stripped = (text or "").strip()
    if not stripped or stripped.startswith("/"):
        return True
    return bool(TRIVIAL_PROMPT_RE.match(stripped))


class MemoryProvider(ABC):
    """Abstract base class for memory providers.

    Multiplexing contract (#140058). One gateway process can serve several profiles, and each agent's
    ``MemoryManager`` owns its own provider instance, initialized for one profile. A provider must:

    - hand every load a NEW instance (``register(ctx)`` / the loader constructs one per agent). The
      manager refuses an instance another profile's manager already bound, rather than rebinding it;
    - bind every store, path, client, bank or tenant from ``initialize()``'s ``hermes_home`` (and
      scoped secrets read during ``initialize``) and keep that binding on the instance;
    - keep no profile-specific mutable state at module or class level, and never "rebind" a shared
      binding per call: two profiles' calls interleave on different threads.

    The manager runs tool calls and lifecycle hooks only from the profile the instance was initialized
    for (refusing callers that name another profile, or none on a multiplexed process), runs its
    background hooks under that profile's ``HERMES_HOME``, and passes ``hermes_home`` /
    ``agent_identity`` / ``caller_gsk`` to ``handle_tool_call`` when it accepts ``**kwargs``. Those
    keywords name the same profile the instance is bound to; they are not a reason to rebind. Core
    cannot see inside a provider: one that keeps a process-wide binding still breaks this contract.
    """

    # Providers that durably checkpoint every successful on_pre_compress() set this to
    # PRE_COMPRESS_CHECKPOINT_API_VERSION; 1 = best-effort legacy.
    pre_compress_checkpoint_api_version = 1

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier for this provider (e.g. 'builtin', 'honcho', 'hindsight')."""

    # -- Core lifecycle (implement these) ------------------------------------

    @abstractmethod
    def is_available(self) -> bool:
        """Configured, credentialed and ready? Gates activation; check config/deps only, no network."""

    @abstractmethod
    def initialize(self, session_id: str, **kwargs) -> None:
        """Initialize once at agent startup (connections, resources, threads).

        kwargs always include ``hermes_home`` (profile-scoped storage; never hardcode
        ``~/.hermes``) and ``platform``; may include ``agent_context`` ("primary" |
        "subagent" | "cron" | "flush" — skip writes for non-primary contexts),
        ``agent_identity``, ``agent_workspace``, ``parent_session_id``, ``user_id``, ``user_id_alt``.
        Agent builds also pass ``resumed`` (bool: an earlier turn of this session id ran) and
        ``message_count`` (int: messages already stored for it, which on TUI/Desktop can include the
        prompt being submitted). A new session id (subagent, cron run, fresh chat) or no session
        store gives ``False`` and a count of 0 or 1; a ``/branch`` child seeded with copied history
        reports the copy. Read both with ``kwargs.get``: older Hermes omits them. A mid-process
        ``/resume`` rebinds through :meth:`on_session_switch` instead. kwargs may also include
        ``notice_callback`` — call it once with an ``AgentNotice`` (``agent.credits_tracker.AgentNotice``)
        when the provider pauses or degrades for the session (out of credits, rejected credential).
        Every ``AIAgent`` build passes it (a direct ``MemoryManager.initialize_all()`` call may not —
        read with ``kwargs.get`` and guard for ``None``); it resolves against the active driver's notice
        sink per call. Emissions are not buffered: a notice fired while no sink is attached is dropped,
        so on gateway surfaces (the sink is wired per turn, after the build) an emit during
        ``initialize()`` itself does not reach the user — mid-session degradations after the wiring do.
        """

    def unavailable_reason(self) -> str:
        """User-facing hint for the "provider unavailable" warning (``initialize()`` never runs then)."""
        return ""

    def system_prompt_block(self) -> str:
        """STATIC system-prompt text; "" to skip. Recalled context goes through prefetch(), not here."""
        return ""

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        """Formatted recall context for the upcoming turn ("" if none). Must be fast — recall
        in the background and return cached results; ``session_id`` scopes concurrent sessions."""
        return ""

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        """Queue a background recall after each turn; prefetch() consumes it next turn."""

    def recall_status(self) -> Optional[RecallStatus]:
        """What the most recent :meth:`prefetch` injected (``None`` = no indicator). Must reflect
        only the LAST prefetch, never a stale prior count."""
        return None

    def sync_turn(
        self, user_content: str, assistant_content: str, *,
        session_id: str = "", messages: Optional[list[dict[str, Any]]] = None,
        turn_author: Optional[dict[str, Any]] = None,
    ) -> None:
        """Persist a completed turn (non-blocking). ``messages`` is the OpenAI-style list so far.
        ``turn_author`` (``{"id", "name", "is_bot"}``) is who wrote the user side; the manager sends it only to signatures that accept it."""

    @abstractmethod
    def get_tool_schemas(self) -> list[dict[str, Any]]:
        """OpenAI function-calling schemas ({"name", "description", "parameters"}); [] if none."""

    def handle_tool_call(self, tool_name: str, args: dict[str, Any], **kwargs) -> str:
        """Handle one of this provider's tools; must return a JSON string."""
        raise NotImplementedError(f"Provider {self.name} does not handle tool {tool_name}")

    def shutdown(self) -> None:
        """Clean shutdown — flush queues, close connections."""

    # -- Optional hooks (override to opt in) ---------------------------------

    def on_turn_start(self, turn_number: int, message: str, **kwargs) -> None:
        """Per-turn tick. kwargs may include remaining_tokens, model, platform, tool_count, author_id, author_name,
        author_is_bot, previous_message. ``model`` is the turn's primary model id at turn start ("" when unset; a
        preset name under mixture-of-agents). The author trio names who wrote THIS turn (None, None, False without
        one): a shared session carries several participants, so a provider keying durable state on identity must read
        it per turn. ``previous_message`` is the secret-scrubbed text of the person's last message before this turn
        ("" on a first turn or an image-only one), from the transcript Hermes holds, so a resumed process can redo
        what a live one queued at the end of that turn. Context Hermes appended to an image turn (recalled memory,
        plugin and gateway notes) is not part of it. Best-effort: known runtime user-role rows and /steer messages
        are skipped, but a notice a gateway replays after a restart (cron delivery, process heartbeat, watch-disabled
        notice) can come through, and so can the notes on an image turn an older Hermes stored or that repair or
        compaction later merged with another turn."""

    def identity_signature(self) -> dict[str, Any]:
        """Identity-mapping values that must bust a cached gateway agent when they change (writer identity, alias
        tables, session-name prefixing). Provider-namespaced keys, JSON-serializable values. The gateway calls this
        on an uninitialized instance on every inbound message, so keep it cheap and read-only."""
        return {}

    def on_session_end(self, messages: list[dict[str, Any]]) -> None:
        """End-of-session extraction; fires only at real session boundaries, never per-turn."""

    def on_session_switch(
        self, new_session_id: str, *, parent_session_id: str = "", reset: bool = False, rewound: bool = False, **kwargs,
    ) -> None:
        """session_id reassigned mid-process (/resume, /branch, /reset, /new, compression)
        without teardown: rebind per-session state so later writes land in the right record.
        ``reset`` is True only for a genuinely new conversation (flush buffers); ``rewound``:
        same id but the transcript was truncated."""

    def on_pre_compress(self, messages: list[dict[str, Any]]) -> str:
        """Extract insights from ``messages`` about to be compressed, fed into the summary prompt."""
        return ""

    def on_delegation(self, task: str, result: str, *, child_session_id: str = "", **kwargs) -> None:
        """PARENT-side observation of a completed delegation (the subagent has no provider session)."""

    def get_config_schema(self) -> list[dict[str, Any]]:
        """Setup fields for ``hermes memory setup`` ([] if none): ``key``, ``description``,
        optional ``secret`` (goes to .env), ``required``, ``default``, ``choices``, ``type``
        (text | integer | number | boolean), ``minimum``/``maximum``/``step``, ``url``,
        ``env_var`` (explicit secret env var; default auto-generated)."""
        return []

    def save_config(self, values: dict[str, Any], hermes_home: str) -> None:
        """Write non-secret setup ``values`` to the provider's native config. Plugins MUST either
        override this or use only env vars (every schema field carrying ``env_var``)."""

    def on_memory_write(self, action: str, target: str, content: str, metadata: Optional[dict[str, Any]] = None) -> None:
        """Mirror a built-in memory-tool write (``action``: add | replace | remove; ``target``:
        memory | user; ``metadata``: provenance such as write_origin, session_id, tool_name).
        For replace/remove, ``metadata["previous_content"]`` is the full entry selected
        under the native-store lock. A memory-tool patch arrives as a replace whose
        ``content`` is the whole entry after the edit. Notifications follow a successful complete write
        or batch; each batch operation sees the preceding operation's result. Older
        callers may omit this field: ``old_text`` alone is not authoritative identity.
        """

    def backup_paths(self) -> list[str]:
        """Absolute paths of provider state OUTSIDE HERMES_HOME for ``hermes backup``/``import``
        (paths outside the home dir are skipped). MUST work without ``initialize()`` or network."""
        return []

    # -- Profile lifecycle (uninitialized instance; that profile's home and secrets bound; errors are
    # logged). Keep them fast: the dashboard and Desktop run them inside the create/rename request,
    # so put network work (creating a remote peer) on a background thread. --

    def on_profile_created(self, profile_name: str, hermes_home: str) -> None:
        """A profile whose config selects this provider was just created by ``create_profile`` (CLI,
        dashboard, Desktop/TUI; a clone carries ``memory.provider``). Not called for profile import.
        Set up per-profile provider state here (a peer, a host entry)."""

    def on_profile_renamed(self, old_name: str, new_name: str, hermes_home: str) -> None:
        """A profile whose config selects this provider was renamed; ``hermes_home`` is its new
        directory. Re-key anything the provider stores under the old profile name."""

    # -- Dashboard config panel for a ``config_schema.py`` declaring ``storage=STORAGE_PROVIDER`` --

    def read_config_fields(self, hermes_home: str) -> dict[str, Any]:
        """``{"values": {field key: stored native value}, "placeholders": {field key: text}}``. A key
        absent from ``values`` reads as unset; a placeholder shows what a blank field resolves to.
        A stored secret may be included: it only marks the field as set and is never sent out."""
        return {"values": {}, "placeholders": {}}

    def write_config_fields(self, values: dict[str, Any], hermes_home: str) -> None:
        """Persist the submitted fields (only those present): natives already coerced, ``None`` clears a
        key, non-blank secrets included (core saves each to ``.env`` under its ``env_key`` once this
        returns). Raise ``ValueError`` (a subclass such as ``json.JSONDecodeError`` counts, also under
        ``plugins.isolation: host``) to refuse the save (the dashboard shows it as a 400)."""
        raise NotImplementedError(f"memory provider {self.name} declares storage=provider but cannot write it")


# Structural views for roles whose implementations still depend on host types.
# These describe the provider-facing surface, not replacements for host ABCs.
class _Named(Protocol):
    @property
    def name(self) -> str: ...


class _Catalog(_Named, Protocol):
    def is_available(self) -> bool: ...
    def list_models(self) -> list[dict[str, Any]]: ...
    def default_model(self) -> str | None: ...
    def capabilities(self) -> dict[str, Any]: ...


@runtime_checkable
class ContextEngineProtocol(_Named, Protocol):
    """Compression decisions and message rewriting for a single agent."""

    def update_from_response(self, usage: dict[str, Any]) -> None: ...
    def should_compress(self, prompt_tokens: int | None = None) -> bool: ...
    def compress(
        self, messages: list[dict[str, Any]], current_tokens: int | None = None,
        focus_topic: str | None = None, force: bool = False, memory_context: str = "",
    ) -> list[dict[str, Any]]: ...


@runtime_checkable
class ImageGenProviderProtocol(_Catalog, Protocol):
    """Text-to-image and image editing provider."""

    def generate(
        self, prompt: str, aspect_ratio: str = "landscape", *, image_url: str | None = None,
        reference_image_urls: list[str] | None = None, **kwargs: Any,
    ) -> dict[str, Any]: ...


@runtime_checkable
class VideoGenProviderProtocol(_Catalog, Protocol):
    """Text-to-video and image-to-video provider."""

    def generate(
        self, prompt: str, *, model: str | None = None, image_url: str | None = None,
        reference_image_urls: list[str] | None = None, duration: int | None = None,
        aspect_ratio: str = "16:9", resolution: str = "720p", negative_prompt: str | None = None,
        audio: bool | None = None, seed: int | None = None, **kwargs: Any,
    ) -> dict[str, Any]: ...


@runtime_checkable
class WebSearchProviderProtocol(_Named, Protocol):
    """Search and extraction capabilities are independently selectable."""

    def is_available(self) -> bool: ...
    def supports_search(self) -> bool: ...
    def supports_extract(self) -> bool: ...
    def search(self, query: str, limit: int = 5) -> dict[str, Any]: ...
    def extract(self, urls: list[str], **kwargs: Any) -> Any: ...


class _FetchResult(Protocol):
    secrets: dict[str, str]
    error: str | None

    @property
    def ok(self) -> bool: ...


@runtime_checkable
class SecretSourceProtocol(_Named, Protocol):
    """Synchronous, profile-scoped secret source. The host applies the result."""

    api_version: int
    def fetch(self, cfg: dict, home_path: Path) -> _FetchResult: ...


@runtime_checkable
class CronSchedulerProtocol(_Named, Protocol):
    """Trigger jobs; the host owns execution and delivery."""

    def is_available(self) -> bool: ...
    def start(
        self, stop_event: threading.Event, *, adapters: Any = None, loop: Any = None,
        interval: int = 60,
    ) -> None: ...
    def stop(self) -> None: ...
    def on_jobs_changed(self) -> None: ...


class _ComputerUseBackend(Protocol):
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def is_available(self) -> bool: ...


@runtime_checkable
class ComputerUseProviderProtocol(_Named, Protocol):
    """Factory for the selected computer-use backend."""

    def create_backend(self, *, permission_mode: str) -> _ComputerUseBackend: ...
    def is_available(self) -> bool: ...
    def doctor(self) -> int | None: ...


@runtime_checkable
class ModelProviderProfileProtocol(_Named, Protocol):
    """Model routing metadata and client construction, independent of the vendor SDK."""

    api_mode: str
    base_url: str
    aliases: tuple[str, ...]
    def create_client(self, **client_kwargs: Any) -> Any | None: ...
    def build_extra_body(self, *, session_id: str | None = None, **context: Any) -> dict[str, Any]: ...


# Keys are declarative sdk_provider_role names, not import paths.
PROVIDER_ROLES: dict[str, type] = {
    "tts": TTSProvider,
    "transcription": TranscriptionProvider,
    "browser": BrowserProvider,
    "delegation": DelegationProvider,
    "terminal_env": TerminalEnvironmentProvider,
    "memory": MemoryProvider,
    "context_engine": ContextEngineProtocol,
    "image_gen": ImageGenProviderProtocol,
    "video_gen": VideoGenProviderProtocol,
    "web_search": WebSearchProviderProtocol,
    "secret_source": SecretSourceProtocol,
    "cron_providers": CronSchedulerProtocol,
    "computer_use": ComputerUseProviderProtocol,
    "model_provider": ModelProviderProfileProtocol,
}

# Persist logical IDs. Read historical references only by exact lookup; never
# import or instantiate a class named by an input string.
_TYPES: dict[str, type] = {
    "plugins.providers.base": ProviderBase,
    "plugins.providers.catalog": CatalogProviderBase,
    "plugins.providers.transcription_stream_session": TranscriptionStreamSession,
    "plugins.providers.delegation_route_error": DelegationRouteError,
    "plugins.providers.recall_status": RecallStatus,
    **{f"plugins.providers.{role}": contract for role, contract in PROVIDER_ROLES.items()},
}
_LEGACY: dict[str, type] = {
    "providers.base.v1": ProviderBase,
    "providers.catalog.v1": CatalogProviderBase,
    "providers.tts.v1": TTSProvider,
    "agent.provider_base:ProviderBase": ProviderBase,
    "agent.provider_base:CatalogProviderBase": CatalogProviderBase,
    "agent.tts_provider:TTSProvider": TTSProvider,
    "agent.transcription_provider:TranscriptionProvider": TranscriptionProvider,
    "agent.transcription_provider:TranscriptionStreamSession": TranscriptionStreamSession,
    "agent.browser_provider:BrowserProvider": BrowserProvider,
    "agent.delegation_provider:DelegationProvider": DelegationProvider,
    "agent.delegation_provider:DelegationRouteError": DelegationRouteError,
    "agent.terminal_env_provider:TerminalEnvironmentProvider": TerminalEnvironmentProvider,
    "agent.memory_provider:MemoryProvider": MemoryProvider,
    "agent.memory_provider:RecallStatus": RecallStatus,
    "agent.context_engine:ContextEngine": ContextEngineProtocol,
    "agent.image_gen_provider:ImageGenProvider": ImageGenProviderProtocol,
    "agent.video_gen_provider:VideoGenProvider": VideoGenProviderProtocol,
    "agent.web_search_provider:WebSearchProvider": WebSearchProviderProtocol,
    "agent.secret_sources.base:SecretSource": SecretSourceProtocol,
    "cron.scheduler_provider:CronScheduler": CronSchedulerProtocol,
    "tools.computer_use.backend:ComputerUseProvider": ComputerUseProviderProtocol,
    "providers.base:ProviderProfile": ModelProviderProfileProtocol,
}


def type_id(cls: type) -> str:
    """Encode an exact contract type, not an arbitrary provider implementation."""
    for key, contract in _TYPES.items():
        if cls is contract:
            return key
    raise ValueError("unknown provider contract")


def resolve_type(key: str) -> type:
    """Resolve a logical ID or a known legacy module:class reference."""
    contract = _TYPES.get(key) or _LEGACY.get(key)
    if contract is None:
        raise ValueError("unknown provider reference")
    return contract


# A plugin only needs the registrar for its own role. Keep the host protocols
# narrow so dedicated loaders (notably the memory collector) also conform.
class _TTSHost(Protocol):
    def register_tts_provider(self, provider: TTSProvider) -> object: ...


class _TranscriptionHost(Protocol):
    def register_transcription_provider(self, provider: TranscriptionProvider) -> object: ...


class _BrowserHost(Protocol):
    def register_browser_provider(self, provider: BrowserProvider) -> object: ...


class _DelegationHost(Protocol):
    def register_delegation_provider(self, provider: DelegationProvider) -> object: ...


class _TerminalHost(Protocol):
    def register_terminal_environment_provider(self, provider: TerminalEnvironmentProvider) -> object: ...


class _MemoryHost(Protocol):
    def register_memory_provider(self, provider: MemoryProvider) -> None: ...


_Host = TypeVar("_Host")
_Provider = TypeVar("_Provider")


def _bind(
    factory: Callable[[], _Provider], contract: type[_Provider],
    submit: Callable[[_Host, _Provider], object],
) -> Callable[[_Host], None]:
    """Validate class factories now, and every produced instance before registration."""
    if not callable(factory) or (isinstance(factory, type) and not issubclass(factory, contract)):
        raise TypeError(f"expected a factory for {contract.__name__}")

    def register(ctx: _Host) -> None:
        provider = factory()
        if not isinstance(provider, contract):
            raise TypeError(f"factory must return a {contract.__name__} instance")
        handle = submit(ctx, provider)
        # Memory collectors store the instance and return None even on success.
        if handle is None and contract is not MemoryProvider:
            label = contract.__name__.removesuffix("Provider")
            raise RuntimeError(f"host refused {label} registration")

    return register


def bind_tts(factory: Callable[[], TTSProvider]) -> Callable[[_TTSHost], None]:
    """Return a native register function that creates a TTS provider per load."""
    return _bind(factory, TTSProvider, lambda ctx, p: ctx.register_tts_provider(p))


def bind_transcription(factory: Callable[[], TranscriptionProvider]) -> Callable[[_TranscriptionHost], None]:
    """Return a native register function that creates a transcription provider per load."""
    return _bind(factory, TranscriptionProvider, lambda ctx, p: ctx.register_transcription_provider(p))


def bind_browser(factory: Callable[[], BrowserProvider]) -> Callable[[_BrowserHost], None]:
    """Return a native register function that creates a browser provider per load."""
    return _bind(factory, BrowserProvider, lambda ctx, p: ctx.register_browser_provider(p))


def bind_delegation(factory: Callable[[], DelegationProvider]) -> Callable[[_DelegationHost], None]:
    """Return a native register function that creates a delegation provider per load."""
    return _bind(factory, DelegationProvider, lambda ctx, p: ctx.register_delegation_provider(p))


def bind_terminal_env(factory: Callable[[], TerminalEnvironmentProvider]) -> Callable[[_TerminalHost], None]:
    """Return a native register function that creates a terminal environment provider per load."""
    return _bind(factory, TerminalEnvironmentProvider, lambda ctx, p: ctx.register_terminal_environment_provider(p))


def bind_memory(factory: Callable[[], MemoryProvider]) -> Callable[[_MemoryHost], None]:
    """Return a native register function that creates an independent memory provider per load."""
    return _bind(factory, MemoryProvider, lambda ctx, p: ctx.register_memory_provider(p))
