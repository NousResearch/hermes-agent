"""What an approval card says about the boundary a command runs inside.

``runs_on`` names the backend; that alone cannot tell the person whether the command acts on the
agent's tool host or on their own computer, whether that backend is reachable, what it can see on
disk, or whether it has network. :func:`boundary_facts` answers those from what Hermes actually
knows, and labels each fact by how it knows it:

* ``verified``: checked live for this call (the Desktop device route is connected; the local
  backend is this very process). Only availability is ever checked live.
* ``configured``: read from the terminal configuration or implied by the backend, not probed (a
  Docker volume list, the credential/skills/cache dirs the backend mounts read-only on its own, and
  the ``-v`` / ``--mount`` binds in ``docker_extra_args``,
  ``docker_network`` / a ``--network`` there, a local or device command having no sandbox limit, a
  remote sandbox that has not been contacted yet).
* ``unknown``: Hermes has no fact to show (a plugin backend's mounts or network policy, an
  unreadable terminal configuration, a ``--privileged`` or other ``docker_extra_args`` flag whose
  reach the card cannot list).

``unavailable`` is reserved for a backend the call asked for that is not reachable right now (the
user's computer is not connected). The card then says so; nothing falls back to another backend.
"""
from __future__ import annotations

import contextvars
import logging
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable

logger = logging.getLogger(__name__)

_REMOTE_SANDBOX = frozenset({"modal", "managed_modal", "daytona", "vercel_sandbox"})

_availability_override: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "approval_boundary_availability", default=None)


@contextmanager
def availability(state: str | None):
    """Pin the availability a caller checked before the guard runs (the terminal batch checks the
    device route itself, since it prepares consent before ``device_dispatch`` would)."""
    token = _availability_override.set(state)
    try:
        yield
    finally:
        _availability_override.reset(token)


_UNPINNED: Any = object()
_host_cwd_override: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "approval_boundary_host_cwd", default=_UNPINNED)
_live_plan_override: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "approval_boundary_live_mount_plan", default=None)


@contextmanager
def host_cwd(path: str | None, *, live: Any = None):
    """Pin the host dir this call's container binds (``tools.terminal_tool._resolve_task_host_cwd``,
    None for none), so the card lists the cwd bind where the backend will put it.

    *live* is the sandbox already serving the call, if any. Its captured plan (``mount_plan``, set
    by ``DockerEnvironment._mount_args``) is what that container binds, so the card lists it instead
    of re-planning *path*: a folder renamed mid-turn resolves to None while the live container still
    binds it writable (at ``/host-cwd`` when a volume owns ``/workspace``). An attached container
    whose inspected binds do not match its plan (``UNVERIFIED_MOUNTS``) lists its mounts as unknown.
    *path* is the cold plan."""
    tokens = _host_cwd_override.set(path), _live_plan_override.set(getattr(live, "mount_plan", None))
    try:
        yield
    finally:
        _live_plan_override.reset(tokens[1])
        _host_cwd_override.reset(tokens[0])


@dataclass(frozen=True)
class _ExtraArgs:
    """What ``docker_extra_args`` adds to the card: container-side mount targets, the requested
    network policy, and whether either fact is complete (a flag the card cannot read makes it not)."""
    mounts: tuple[tuple[str, bool], ...] = ()  # (container target, read-only)
    mounts_known: bool = True
    network: str | None = None  # a card policy, or None when no network flag was given
    network_known: bool = True


# Flags that hand the container host files or devices no bind lists (or a bind the card cannot read).
_UNLISTED_ACCESS_FLAGS = frozenset({"--privileged", "--volumes-from", "--device", "--pid"})
_MOUNT_FLAGS = frozenset({"-v", "--volume", "--mount"})
_NETWORK_POLICY = {"none": "off", "host": "unrestricted", "bridge": "on", "default": "on"}


def _flag_values(args: list) -> list[tuple[str, str | None]]:
    """``(flag, value)`` for every ``--flag value`` / ``--flag=value`` among *args* that the card reads."""
    args = [a for a in args if isinstance(a, str)]  # the backend drops non-string entries too
    pairs: list[tuple[str, str | None]] = []
    for i, arg in enumerate(args):
        flag, eq, value = arg.partition("=")
        if arg.startswith("-v") and not arg.startswith("-v=") and len(arg) > 2:  # -v/src:/dst
            flag, eq, value = "-v", "=", arg[2:]
        if flag in _UNLISTED_ACCESS_FLAGS:
            pairs.append((flag, value if eq else None))
        elif flag in _MOUNT_FLAGS:
            pairs.append((flag, value if eq else (args[i + 1] if i + 1 < len(args) else None)))
    return pairs


def _mount_target(flag: str, value: str | None) -> tuple[str, bool] | None:
    """``(container-side target, read-only)`` of one ``-v`` / ``--volume`` / ``--mount``, ``("", False)``
    for a tmpfs (no host files), or None when the card cannot read it."""
    # health: allow PLC0415 -- terminal_backends.docker costs ~0.7 s to import; read only for a docker card
    from terminal_backends.docker import _volume_spec_parts
    if not value:
        return None
    if flag != "--mount":
        parts = _volume_spec_parts(value)
        return (parts[1], "ro" in parts[2].split(",")) if parts else None
    fields = dict(f.partition("=")[::2] for f in value.split(","))
    if fields.get("type") == "tmpfs":
        return "", False
    target = fields.get("target") or fields.get("dst") or fields.get("destination")
    if not target or not target.startswith("/"):
        return None
    return target, any(fields.get(key, "false") in ("", "1", "true") for key in ("readonly", "ro"))


def _extra_args(config: dict) -> _ExtraArgs:
    # health: allow PLC0415 -- terminal_backends.docker costs ~0.7 s to import; read only for a docker card
    from terminal_backends.docker import _extra_args_network_mode
    extra = config.get("docker_extra_args") or []
    mounts: list[tuple[str, bool]] = []
    mounts_known = True
    for flag, value in _flag_values(extra):
        if flag in _MOUNT_FLAGS and (target := _mount_target(flag, value)) is not None:
            mounts += [target] if target[0] else []
        else:  # an unreadable bind, or access no bind lists (--privileged, --device, ...)
            mounts_known = False
    # The mode the backend itself reconciles with docker_network (docker refuses a repeated --network).
    mode = _extra_args_network_mode(extra)
    network = None if mode is None else _NETWORK_POLICY.get(mode, "on" if mode and ":" not in mode else None)
    return _ExtraArgs(tuple(mounts), mounts_known, network, mode is None or network is not None)


def _docker_mounts(config: dict, extra: _ExtraArgs) -> tuple[tuple[tuple[str, bool], ...], int] | None:
    """``(container target, read-only)`` per mount, host paths left out (they are the user's; the card
    needs the scope), and how many of them are the automatic read-only ones at the end; None when the
    card cannot list them (a ``docker_extra_args`` flag it cannot read, or an attached container whose
    inspected binds do not match its plan). Explicit and writable mounts lead:
    the host cwd bind, ``docker_volumes``, the ``docker_extra_args`` binds and the persistent
    sandbox's ``/root`` and ``/workspace`` (``container_persistent``, on by default); then the
    credential/skills mounts (plus the cache dirs when persistent) the backend adds on its own. Where
    the cwd bind goes is the backend's own plan (:func:`terminal_backends.docker.plan_docker_mounts`),
    for the host dir the call pinned (:func:`host_cwd`). Without a pin the card cannot know that dir
    (it is the session's), so it lists the bind the flag would make rather than none."""
    if not extra.mounts_known:
        return None
    # health: allow PLC0415 -- credential_files pulls in hermes_cli.config and agent; read only for a docker card
    from terminal_backends.credential_files import readonly_mount_targets
    # health: allow PLC0415 -- terminal_backends.docker costs ~0.7 s to import; read only for a docker card
    from terminal_backends.docker import UNVERIFIED_MOUNTS, DockerMountPlan, _volume_spec_parts, plan_docker_mounts
    persistent = config.get("container_persistent", True)
    pinned, plan = _host_cwd_override.get(), _live_plan_override.get()
    if plan == UNVERIFIED_MOUNTS:
        return None
    if not isinstance(plan, DockerMountPlan):  # cold: the plan a new container gets for the pinned dir
        plan = plan_docker_mounts(config.get("docker_volumes"), None if pinned is _UNPINNED else pinned,
                                  bool(config.get("docker_mount_cwd_to_workspace")), assume_cwd_bind=pinned is _UNPINNED)
    listed = [(plan.bind_target, False)] if plan.bind_target else []
    listed += [(container, "ro" in mode.split(","))
               for _, container, mode in filter(None, map(_volume_spec_parts, plan.volume_args[1::2]))]
    listed += extra.mounts
    automatic = [(t, True) for t in readonly_mount_targets(include_caches=persistent)]
    if persistent:
        taken = {t.rstrip("/") for t, _ in listed + automatic}
        own = ["/root"] + (["/workspace"] if plan.mount_workspace else [])
        listed += [(d, False) for d in own if d not in taken]
    return tuple(listed + automatic), len(automatic)


def _docker_network(config: dict, extra: _ExtraArgs) -> dict:
    """``off`` under ``docker_network: false`` (the backend refuses any other mode with it), else what a
    ``--network`` in ``docker_extra_args`` asks for (``none`` off, ``host`` no sandbox limit, a
    ``container:`` mode unknown), else ``on``."""
    if not config.get("docker_network", True):
        return {"policy": "off", "source": "configured"}
    if not extra.network_known:
        return {"policy": "unknown", "source": "unknown"}
    return {"policy": extra.network or "on", "source": "configured"}


_UNKNOWN_MOUNTS: dict[str, Any] = {"scope": "unknown", "source": "unknown"}
_UNKNOWN_NETWORK: dict[str, Any] = {"policy": "unknown", "source": "unknown"}
# Consent identity of mounts the card cannot list (raw facts otherwise: see :func:`mounts_key`).
_UNLISTED: Any = "unknown"
_consented: contextvars.ContextVar[list | None] = contextvars.ContextVar("approval_boundary_consented", default=None)


@contextmanager
def consented_mounts():
    """Collect the mount identity (:func:`mounts_key`) of every docker card computed inside, and of
    prepared consent the batch reused: what the person consented to. Empty when no card listed
    mounts (a policy approval), so a caller checks the acquired sandbox only after a consent."""
    shown: list = []
    token = _consented.set(shown)
    try:
        yield shown
    finally:
        _consented.reset(token)


def _identity(listed: tuple | None) -> Any:
    """Raw ``(target, read-only)`` facts, never the rendered strings: a writable target literally
    ending in " (read-only)" must not read as another, read-only one. Recorded for :func:`consented_mounts`."""
    key = _UNLISTED if listed is None else listed[0]
    if (shown := _consented.get()) is not None:
        shown.append(key)
    return key


def _docker_facts(config: dict | None, has_host_access: bool) -> dict:
    """Mounts and network from the docker_* keys; both unknown when the configuration could not be read."""
    mounts: dict[str, Any]
    network: dict[str, Any]
    listed = None
    if config is None:
        mounts, network = dict(_UNKNOWN_MOUNTS), dict(_UNKNOWN_NETWORK)
    else:
        extra = _extra_args(config)
        if (listed := _docker_mounts(config, extra)) is not None:
            # automatic_count: the trailing read-only entries the backend adds itself, the only ones
            # a card may fold behind a count; every entry before them is shown.
            mounts = {"scope": "listed", "source": "configured",
                      "paths": [t + (" (read-only)" if ro else "") for t, ro in listed[0]], "automatic_count": listed[1]}
        else:
            mounts = dict(_UNKNOWN_MOUNTS)
        network = _docker_network(config, extra)
    _identity(listed)
    if has_host_access:
        mounts["host_access"] = True
    return {"mounts": mounts, "network": network}


def card_config(env_type: str) -> dict | None:
    """The terminal configuration a card for *env_type* reads its facts from: only a container's
    (docker) holds them; None otherwise, or when it is unreadable (the listed facts are then
    unknown, which never blocks the card)."""
    if env_type != "docker":
        return None
    # health: allow PLC0415 -- tools.terminal_tool imports approval.gate (and this module) at module scope
    from tools.terminal_tool import _get_env_config
    try:
        return _get_env_config()
    except (ValueError, OSError):
        logger.debug("approval: terminal config unreadable for boundary facts", exc_info=True)
        return None


def mounts_key(env_type: str, config: dict | None) -> Any:
    """The mounts a card for *env_type* lists under the current pin (:func:`host_cwd`), as raw
    facts: consent given for one list is not reused for a call that runs against another."""
    if env_type != "docker":
        return None
    return _identity(None if config is None else _docker_mounts(config, _extra_args(config)))


def acquired_differs(consented: list, path: str | None, live: Any, env_type: str) -> bool:
    """True when the person consented to mounts (*consented*, from :func:`consented_mounts`) other
    than those of *live*, the sandbox acquired after consent (another caller may have started it,
    or a shared container been attached, while the card was open). Reads the configuration as the
    card does (:func:`card_config`); nothing is computed when no consent listed mounts."""
    if not consented:
        return False
    with host_cwd(path, live=live):
        return mounts_key(env_type, card_config(env_type)) != consented[-1]


_fresh_consent: contextvars.ContextVar[bool] = contextvars.ContextVar("approval_boundary_fresh_consent", default=False)
# What the terminal batch answers for prepared consent given for other mounts than the run's: ask again,
# as under :func:`fresh_consent_required`.
FRESH_CONSENT: Any = object()


def fresh_consent_required() -> bool:
    """True while the guards run again for a boundary other than the one a person just consented to
    (:meth:`PinnedGuards.recheck`): a session or Always grant that consent wrote covers the boundary
    it was given for, so the gate asks again instead of reading saved grants (``approval.gate``)."""
    return _fresh_consent.get()


class PinnedGuards:
    """One call's command guards (*guard*), run under its boundary pin (:func:`host_cwd`; *live* is
    the sandbox serving the call, None while cold), with their verdict and the mounts any consent in
    it was for (:func:`consented_mounts`)."""

    def __init__(self, path: str | None, env_type: str, live: Any, guard: Callable[[], Any]):
        self.path, self.env_type, self._guard = path, env_type, guard
        self.consented: list = []
        self.verdict = self._run(live)

    def _run(self, live: Any) -> Any:
        with host_cwd(self.path, live=live), consented_mounts() as self.consented:
            return self._guard()

    def recheck(self, live: Any) -> None:
        """Run the guards again for *live*, the sandbox acquired after a cold consent, when that
        consent was for other mounts (:func:`acquired_differs`): the card then lists the sandbox the
        command will run in, a grant written for the first card does not answer it, and a refusal
        there stops it."""
        if acquired_differs(self.consented, self.path, live, self.env_type):
            token = _fresh_consent.set(True)
            try:
                self.verdict = self._run(live)
            finally:
                _fresh_consent.reset(token)


def boundary_facts(env_type: str, config: dict | None = None, *, has_host_access: bool = False,
                   live: str | None = None) -> dict:
    """The facts an approval card shows about where *env_type* runs (see the module docstring).
    *config* None means the terminal configuration could not be read (a container's files and
    network are then unknown); *live* is the availability the caller just checked."""
    pinned = _availability_override.get() or live
    if env_type == "device":
        # The caller checks the route live (gate._boundary_for, the terminal batch); without a
        # check this is only reached through tools.user_device.dispatch, which refused otherwise.
        # Its files and network are what having no sandbox implies, not something checked.
        return {"host": "device", "availability": pinned or "verified",
                "mounts": {"scope": "device", "source": "configured"},
                "network": {"policy": "unrestricted", "source": "configured"}}
    facts: dict = {"host": "tool_host"}
    if env_type in ("", "local"):
        facts.update(availability=pinned or "verified",
                     mounts={"scope": "host", "source": "configured"},
                     network={"policy": "unrestricted", "source": "configured"})
    elif env_type == "docker":
        # The docker_* keys describe this backend only; podman/singularity plugins fall to unknown.
        facts.update(availability=pinned or "configured", **_docker_facts(config, has_host_access))
    elif env_type == "ssh":
        facts.update(availability=pinned or "configured",
                     mounts={"scope": "host", "source": "configured"},
                     network={"policy": "unknown", "source": "unknown"})
    else:
        # Remote sandboxes and plugin backends: Hermes does not read their mounts or egress rules.
        facts.update(availability=pinned or ("configured" if env_type in _REMOTE_SANDBOX else "unknown"),
                     mounts=dict(_UNKNOWN_MOUNTS), network=dict(_UNKNOWN_NETWORK))
    return facts