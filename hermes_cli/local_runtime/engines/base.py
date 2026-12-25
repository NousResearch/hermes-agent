"""The engine-strategy contract: how to swap the local inference engine Hermes manages.

Hermes manages one local inference server for the life of a session. Until now that server was
always llama.cpp's ``llama-server``, with its binary resolution (``binaries.py``) and its launch
argv (``supervisor.py``) written inline. This module is the seam that makes the engine a strategy:
an ``EngineStrategy`` says which binary to run and how to build its launch command, and the
supervisor drives whichever strategy is selected without knowing it is llama.cpp.

The design is deliberately narrow. The supervisor's HTTP surface (``/health``, ``/models``,
``/slots``, ``/metrics``, ``/v1/chat/completions``) is the llama.cpp router's OpenAI-compatible
API, and every downstream reader (provider resolution, context probes, capability lookups) already
speaks it. So a new engine fits by EITHER serving that same HTTP surface — the common case for
llama.cpp-compatible servers and for OpenAI-compatible engines like mirai/uzu — OR, when it cannot,
by overriding the few telemetry hooks here. Anything an engine does NOT override falls back to the
llama.cpp-router behavior, so a server that speaks the compatible API needs only ``binary_name``,
``backend_packages``, and ``build_launch_plan``.

Adding an engine never edits this file, ``registry.py``, ``binaries.py``, or ``supervisor.py``:
write a strategy, call ``register_engine`` for it. Open for extension, closed for modification.
See ``README.md`` in this package for the full contract and a worked mirai/uzu example.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class LaunchContext:
    """Everything the supervisor knows at spawn time, handed to an engine so it can build argv.

    A strategy reads from this instead of reaching into the supervisor, so the supervisor stays
    the single owner of port/key/model-dir policy and a strategy stays a pure argv builder that is
    trivial to unit-test.
    """

    binary: Path
    """The resolved engine executable (from PM's store, backend-selected)."""
    models_dir: Path
    """Directory of staged model files the engine should serve from."""
    host: str
    """Loopback host the server must bind (always 127.0.0.1 — never resolve localhost)."""
    port: int
    """The chosen port (stable default, or ephemeral when it was busy)."""
    api_key: str
    """The endpoint key clients present as a Bearer token."""
    api_key_file: Path | None
    """A file whose bytes ARE the key, when the key was persisted intact; else None. An engine
    that supports reading the key from a file should prefer it so the key never reaches argv."""
    models_max: int
    """How many models may be resident at once (router capacity)."""
    preset_path: Path | None
    """A per-model launch-policy file, when one was generated for this engine; else None."""
    extra_args: tuple[str, ...] = ()
    """Operator-supplied passthrough flags, appended verbatim after the engine's own argv."""


@dataclass(frozen=True)
class LaunchPlan:
    """The result of ``build_launch_plan``: the command to spawn and how to read its key."""

    argv: list[str]
    """Full command line, the binary first. Spawned as a list (never a shell), so spaced paths
    survive. The supervisor masks any ``--api-key`` value before logging this."""
    reads_key_from_file: bool = False
    """True when ``argv`` points the engine at ``LaunchContext.api_key_file`` instead of carrying
    the key inline — recorded so the supervisor's log/ps masking matches reality."""


@dataclass(frozen=True)
class EngineSpec:
    """Static identity of an engine: its aliases, state-file tag, and health route.

    ``binary_name`` and ``backend_packages`` let ``binaries.py`` resolve the executable without a
    hardcoded llama.cpp table. The rest is identity other layers key off.
    """

    name: str
    """Canonical engine id, e.g. ``"llamacpp"`` or ``"uzu"``. Lowercase, no spaces."""
    aliases: frozenset[str]
    """Every provider string that means "this engine's managed server" (case-insensitive).
    ``provider: llamacpp`` with no base_url resolves to the managed server through these."""
    binary_name: str
    """The executable file name inside an installed engine package, e.g. ``"llama-server"``."""
    backend_packages: dict[str, str] = field(default_factory=dict)
    """Hardware backend -> PM package name, e.g. ``{"cuda": "llamacpp-cuda", "cpu": ...}``. The
    keys are the backends ``select_backend`` may choose; an engine with a single universal build
    may use ``{"cpu": "<package>"}`` and ignore hardware selection."""
    health_route: str = "/health"
    """HTTP route that returns 200 when the server process is up (not necessarily model-ready)."""


@runtime_checkable
class EngineStrategy(Protocol):
    """How Hermes resolves and launches one local inference engine.

    Only ``spec`` and ``build_launch_plan`` are required. The optional hooks below have
    llama.cpp-router defaults supplied by ``DefaultRouterStrategy``; an engine that serves the
    same HTTP API inherits them by subclassing it, and overrides a hook only where its server
    genuinely differs.
    """

    @property
    def spec(self) -> EngineSpec:
        """This engine's static identity."""
        ...

    def build_launch_plan(self, ctx: LaunchContext) -> LaunchPlan:
        """Build the spawn command for ``ctx``. Pure: no I/O beyond probing the binary's own
        ``--help`` to pick a supported flag, and no process side effects."""
        ...
