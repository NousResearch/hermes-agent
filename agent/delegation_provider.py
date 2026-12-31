"""Delegation Provider ABC.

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
* ``model_alias`` - the name of a ``model_aliases`` entry in config.yaml. Core reads the entry when the child is
  spawned and fills in its model, provider, endpoint and key, so the route follows later edits and the
  provider never handles the key. An unknown name refuses the task, and so does ``model``, ``provider``,
  ``base_url`` or ``api_key`` beside it. A plain ``model`` is never read as an alias.
* ``service_tier`` - ``normal``, ``fast`` or ``ultrafast``, checked like ``/fast`` against the
  resolved route (and, for ultrafast, the Codex account); a tier the route does not offer refuses
  the task, and the tier is re-applied after the child is built.
* ``daybreak`` - ``True`` runs the child with OpenAI Daybreak, whatever ``agent.daybreak`` says. Accepted from
  bundled backends and catalog installs at tier verified or official. Core refuses the task unless the
  delegating chat is the owner's own (never cron), the route resolves to ``openai-codex`` and the account's
  Codex catalog lists Daybreak for the model. Refused beside ``profile``.
* ``profile`` - the name of a Hermes profile. Core runs the child as that profile: its config,
  primary model and credentials, skills, ``SOUL.md`` and terminal policy, bound through the same
  scope helpers a multiplexed gateway uses for a routed turn. A profile route ignores the other
  route keys; the profile's own config decides them.
* ``label`` - short text shown with the child's progress and result (e.g. the option title).
* ``instructions`` - the route's standing instructions (a string), added to the child's system
  prompt for every task on the route: what to focus on, what to produce, how to report back. The
  task's own goal and context still arrive as its first user turn.
* ``toolsets`` - a list of toolset names that NARROWS the child's tools: core intersects it with
  the parent's toolsets, so a route can take tools away but never add one. A route whose list
  leaves the child no tool (the parent lacks or disables them) refuses that task alone. Parent MCP toolsets follow
  ``delegation.inherit_mcp_toolsets`` like any narrowed child.

A profile route ignores ``instructions`` and ``toolsets`` too: the profile's ``SOUL.md`` and
toolset config decide them. Its child gets only the tools both the parent and that profile have.

A backend's own settings live under ``delegation.backends.<backend name>`` (:meth:`DelegationProvider.settings`),
never beside the core ``delegation`` keys.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Any, Mapping, Optional

from agent.provider_base import ProviderBase

#: Per-task property names core owns. A provider-declared parameter with one of these names is
#: refused at schema-build time: plugins add parameters, they never redefine core ones, and the
#: raw route fields (``provider``/``model``/``base_url``/``api_key``) never become model-facing.
RESERVED_TASK_PARAMETERS = frozenset({
    "goal", "context", "index", "output_schema", "images", "group", "role", "toolsets",
    "acp_command", "acp_args", "provider", "model", "base_url", "api_key", "api_mode",
})

#: Keys a route may carry; anything else in a provider's answer is ignored.
ROUTE_KEYS = frozenset({
    "model", "model_alias", "provider", "base_url", "api_key", "api_mode", "request_overrides",
    "reasoning_effort", "service_tier", "daybreak", "fallback_providers", "profile", "label", "instructions",
    "toolsets",
})


class DelegationRouteError(ValueError):
    """Raised by :meth:`DelegationProvider.route_task` to refuse a task; the message becomes the
    ``delegate_task`` tool error the model reads, so phrase it as an instruction."""


@dataclass(frozen=True, slots=True)
class RouteContext:
    """The delegating turn as Hermes sees it where the turn runs, also for a provider in the plugin host.

    ``source`` is the session source (``cli``, ``tui``, ``desktop``, ``telegram``, ``cron``, ...).
    ``owner_chat`` is the gateway's verdict that the turn serves the owner's own chat: ``None`` when
    nothing judged it (classic CLI, the TUI backend, cron). ``cron`` is True for a scheduled run.
    """

    source: str
    owner_chat: Optional[bool] = None
    cron: bool = False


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
        """Keys of this backend's own route entries, beyond the route fields every editor shows, that settings
        editors may write and must keep (e.g. the per-route ``daybreak`` opt-in). Editors offer a control only when
        its key is listed here, so an older plugin never gets a setting it would ignore. The backend validates
        their values itself."""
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
        :class:`DelegationRouteError` to refuse the task. An override that adds a
        ``context: RouteContext | None = None`` parameter receives the delegating turn's
        :class:`RouteContext` there.
        """
