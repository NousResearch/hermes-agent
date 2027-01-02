"""Transport liveness + build capability probes (``methods_voice.py`` hosts them)."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field

from .base import Params, Result
from .common import CanonicalClientIdentity, EmptyResult
from .registry import method


class PingParams(Params):
    pass


class PingResult(Result):
    pong: bool


method("ping", params=PingParams, result=PingResult,
       doc="Cheapest liveness probe; answered on the WS reader thread even while every agent is mid-turn.")


class GatewayCapabilitiesResult(Result):
    per_session_exclusive_submit: bool
    #: THIS CONNECTION serves ``client.hello`` (``gateway/session_hello.py`` — the fold of capabilities
    #: + every session's replay + ``open_requests`` into one round trip). The same flag rides the ready
    #: a client has already read by the time it could ask; sourced from the connection's own
    #: transport, never from a build-level constant, so a socket without a session authority says
    #: False rather than advertising a fold that would answer -32601.
    resumed_handshake: bool = False


method("gateway.capabilities", params=PingParams, result=GatewayCapabilitiesResult,
       doc="What THIS build enforces (a client withholds a feature unless advertised).")


_DeviceText = Annotated[str, Field(max_length=512)]


class UserDeviceHardware(Params):
    """What the user's computer can take on, so the agent can pick a machine for a job. A value the app
    could not read is left out."""

    cpu: _DeviceText = ""
    #: Logical cores.
    cores: Annotated[int, Field(ge=0, le=65536)] = 0
    memory_gb: Annotated[int, Field(ge=0, le=1048576)] = 0
    #: Each GPU with its memory: "NVIDIA GeForce RTX 4090 (24 GB)", "Apple M4 GPU (shared memory)".
    gpus: Annotated[list[_DeviceText], Field(max_length=16)] = []


class UserDeviceDescriptor(Params):
    """The user's own computer, declared by the Hermes Desktop app (Electron only, never the Webapp) when
    its "Execution on this computer" setting is on and the connection reaches a backend on ANOTHER
    machine. The backend offers ``device="user"`` on its device-capable tools and describes this computer
    in the system prompt; every action then crosses the ``device.*`` server requests to this connection
    only. Electron is the authority: it refuses ``device.exec`` without a grant it minted itself."""

    #: Stable per-install id the app generated (``device.*`` requests carry it back; a window of
    #: another install declines them).
    device_id: Annotated[str, Field(min_length=8, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")]
    #: ``ask``: every device action waits for the user's Allow on a consent card; ``always``: granted
    #: without a card (the backend's own command approvals still apply). Off is ``UserDeviceOff``.
    mode: Literal["ask", "always"]
    os: Literal["windows", "macos", "linux"]
    #: Human-readable OS name and version ("Windows 11 Pro 23H2 (10.0.22631)", "macOS 15.2").
    os_version: _DeviceText
    arch: Annotated[str, Field(max_length=32)]
    hostname: _DeviceText
    username: _DeviceText
    #: Native home directory (``C:\\Users\\tek``, ``/Users/tek``).
    home: _DeviceText
    #: The shell ``device.exec`` runs commands with ("Git Bash 2.47.1", "bash 5.2 (/bin/bash)").
    shell: _DeviceText
    #: False when no POSIX shell was found (Windows without Git for Windows): ``device.exec`` then
    #: refuses, and the prompt tells the model why.
    shell_available: bool
    #: Default working directory for device commands, in the form that shell understands
    #: (``/c/Users/tek`` under Git Bash).
    cwd: _DeviceText
    #: Temp directory in the shell's form (where the backend's shell snapshot files go).
    temp_dir: _DeviceText
    #: cua-driver is installed on this computer, so ``computer_use`` can drive its apps.
    computer_use: bool = False
    app_version: Annotated[str, Field(max_length=64)] = ""
    #: Sent only to a backend whose answer said ``device_bridge_hardware``: an older one refuses the key.
    hardware: UserDeviceHardware | None = None
    #: The agents (profile names) on this backend whose setting the user turned Off in their agent
    #: settings: their sessions take this declaration as Off (never offered the device, withdrawn if they
    #: had it). Sent only to a backend whose answer said ``device_bridge_profiles``.
    off_profiles: Annotated[list[Annotated[str, Field(max_length=128)]], Field(max_length=512)] = []
    #: When present, only these profiles may use the device, including on a multiplexed socket.
    on_profiles: Annotated[list[Annotated[str, Field(max_length=128)]], Field(max_length=512)] | None = None
    #: The app's saved connection this declaration came over (its registry id, ``local`` for none). Two
    #: saved connections to one backend share ``device_id`` but each keeps its own per-agent settings, so a
    #: per-agent Off or On reaches only the sessions that connection serves, on whichever of its sockets.
    #: Sent only to a backend whose answer said ``device_bridge_connections``.
    connection_id: Annotated[str, Field(max_length=128)] = ""


class UserDeviceOff(Params):
    """The Desktop's "Execution on this computer" setting is Off: only the install and optional connection
    ids, never the machine's facts (hostname, user, home, OS). It
    withdraws the device from a session that already had it (its calls get the turned-off error, its tools
    and prompt stay) and never gives it to one that did not. ``device: null`` still means Off for a
    connection that declared before."""

    device_id: Annotated[str, Field(min_length=8, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")]
    mode: Literal["off"]
    #: A scoped withdrawal must not turn off the same device's other saved connections.
    connection_id: Annotated[str, Field(max_length=128)] = ""


class ClientCapabilitiesParams(Params):
    #: The client answers server→client requests (clarify, approval, sudo, …) — with a result or a -32601
    #: error for methods it has no handler for. A WebSocket client that never says so is treated as a
    #: build older than server→client requests and every such request fails fast for it.
    server_requests: bool = False
    #: The client is the Desktop app connected to a backend on its own machine (its connection mode is
    #: local). Counted only on a connection that redeemed a native ticket minted over this machine's
    #: private control socket; it is what makes the welcome trial and first-run onboarding available
    #: in a gateway that also serves the CLI, the TUI and bots.
    desktop_local: bool = False
    #: Which client this connection is (``{name, version?, kind?}``), kept for the connection's life. A
    #: self-declared label for attribution only: it grants nothing. Sent as its own call, so a backend
    #: older than the field refuses only that call. A malformed one keeps the identity the connection
    #: already had: an unknown key in it answers ``4000`` (the generic unknown-key check), any other
    #: problem ``4001``.
    client: CanonicalClientIdentity | None = None
    #: The user's own computer this connection can act on (``UserDeviceDescriptor``); ``null`` withdraws
    #: it (the setting went Off). Sent as its own call, and only to a backend whose answer said
    #: ``device_bridge``: an older one refuses the unknown key.
    device: UserDeviceDescriptor | UserDeviceOff | None = None
    #: This client does not adopt the ``execution_generation`` a refused turn control names. A Desktop
    #: built before its ``session.mutate``-only adoption (``canonical-protocol.failure``) adopted it
    #: from ANY refusal, moving the cache ahead of the turn's own ``message.start``; an unpatched build
    #: never declares this, so it is refused without the generation. Declared only to an owner whose
    #: answer said ``control_refusal_generation``.
    control_refusal_generation: bool = False


class ClientCapabilitiesResult(Result):
    #: Server→client request methods this backend may send.
    server_requests: list[str]
    #: This backend counts a ``4404`` "no window here shows this session" error from a window-owned
    #: bridge (preview/terminal/window read, preview act, tour) as that client declining, not as the
    #: answer: the request settles only once every attached client declined (server_requests.py).
    #: An older backend settles on the first error, so a client sends the decline only when this is true.
    declines_not_shown: bool = False
    #: A canonical owner on this backend admits ``clarify_batch`` on ``prompt.submit``: the turn's
    #: multi-question clarify arrives as ONE ``clarify`` request answered with ``clarify.lock``, not
    #: one card per question. An older owner refuses the unknown key, so a client declares it only when
    #: this is true. (The legacy sidecar always asks the batch at once and is never sent the key.)
    canonical_clarify_batch: bool = False
    #: This connection keeps ``client.activity`` reports (false on one that keeps no presence, such as
    #: stdio). An older backend refuses the method, so a client reports only on a connection whose
    #: answer said this is true.
    client_activity: bool = False
    #: This connection also keeps a connection-level presence record: ``client.activity`` with
    #: ``sessions: []`` and ``can_alert: true`` claims the user is at this computer instead of
    #: withdrawing. An older backend that keeps only per-session reports reads that frame as a
    #: withdrawal that also erases recent input it saw, so a client sends it only when this is true.
    client_activity_connection: bool = False
    #: This backend supports opt-in cursor-paged ``projects.tree`` (``per_project_limit``,
    #: ``pinned_ids``) and ``projects.project_sessions`` (``limit``, ``cursor``, ``pinned_ids``).
    #: Older backends refuse unknown param keys with ``4000``, so clients opt in only when true.
    project_sessions_paging: bool = False
    #: This backend accepts ``device`` (the user's computer) and sends the ``device.*`` requests.
    device_bridge: bool = False
    #: This backend reads a device declaration's ``off_profiles``: the setting is per agent. An older one
    #: refuses the unknown key, so a client sends it only when this is true.
    device_bridge_profiles: bool = False
    #: This backend reads a device declaration's ``connection_id`` (per-agent settings are per saved
    #: connection). One that only says ``device_bridge_profiles`` refuses the key, so it is sent only on this.
    device_bridge_connections: bool = False
    #: Accepts ``on_profiles`` and connection-scoped Off. Clients must never downgrade an allowlist.
    device_bridge_allowlist: bool = False
    #: This backend reads a device declaration's ``hardware``.
    device_bridge_hardware: bool = False
    #: This backend withholds the ``execution_generation`` of a refused turn control from a
    #: Desktop/Webapp peer that has not declared ``control_refusal_generation`` (older builds adopt it
    #: from any refusal). Clients that never adopt it (CLI, TUI, API, mobile) keep receiving it.
    control_refusal_generation: bool = False


method("client.capabilities", params=ClientCapabilitiesParams, result=ClientCapabilitiesResult,
       doc="What the calling client handles, sent once per connection (after gateway.ready); returns the "
           "server→client request methods this backend may send.")


class ClientActivityParams(Params):
    #: Every session this client has in view right now: replaces this connection's previously
    #: reported sessions without erasing owner-seen input. An empty list updates connection-level
    #: presence when ``can_alert`` is a boolean or withdraws it when ``can_alert`` is omitted/null.
    #: At most 16 ids, each at most 256 characters.
    sessions: list[Annotated[str, Field(min_length=1, max_length=256)]] = Field(max_length=16)
    #: How long ago the user's last input was, by the client's clock source.
    idle_seconds: float = Field(ge=0)
    #: ``system``: the OS idle clock (input in any app counts). ``page``: input inside the Hermes window only.
    basis: Literal["system", "page"]
    #: This client can get the user's attention for these sessions itself (on screen in a focused
    #: window, or its own turn-done notification is on). Omitting it (``None``) matches legacy
    #: withdrawal when ``sessions`` is empty and defaults to ``True`` when ``sessions`` is non-empty.
    can_alert: bool | None = None
    #: The user is gone now (screen locked, machine suspending): clears this connection's records
    #: up to this report's receipt time.
    away: bool = False


method("client.activity", params=ClientActivityParams, result=EmptyResult,
       doc="Whether the user is at this client, sent only when ``client.capabilities`` answered "
           "``client_activity: true``; each report replaces the connection's last one, is kept in memory "
           "per connection and session, and grants nothing.")
