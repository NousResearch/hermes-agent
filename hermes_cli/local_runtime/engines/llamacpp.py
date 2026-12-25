"""The built-in llama.cpp engine strategy.

Everything engine-specific about running ``llama-server`` in router mode lives here: the backend ->
PM-package table and the launch argv that ``supervisor.py`` used to build inline. Extracting it
behind ``EngineStrategy`` is what lets a different engine (mirai/uzu, or any OpenAI-compatible
server) take llama.cpp's place without the supervisor changing.

``DefaultRouterStrategy`` holds the parts a llama.cpp-router-compatible engine can reuse unchanged;
``LlamaCppStrategy`` is the concrete llama.cpp build on top of it. A new compatible engine can
subclass ``DefaultRouterStrategy`` and override only ``build_launch_plan``.
"""

from __future__ import annotations

import subprocess
from functools import lru_cache
from pathlib import Path

from hermes_cli.local_runtime.engines.base import (
    EngineSpec,
    LaunchContext,
    LaunchPlan,
)
from hermes_cli.local_runtime.engines.registry import register_engine

# Backend -> PM package. This is the table ``binaries.py`` used to own as ``BACKEND_PACKAGES``;
# it now lives with the engine that defines the packages, so a different engine ships its own.
LLAMACPP_BACKEND_PACKAGES = {
    "cuda": "llamacpp-cuda",
    "vulkan": "llamacpp-vulkan",
    "metal": "llamacpp-metal",
    "hip": "llamacpp-hip",
    "cpu": "llamacpp-cpu",
}

# The provider strings that mean "the local llama.cpp server Hermes manages". Kept identical to the
# historical ``endpoint.LLAMACPP_ALIASES`` so existing configs and sessions resolve unchanged.
LLAMACPP_ALIASES = frozenset({"llamacpp", "llama.cpp", "llama-cpp"})


@lru_cache(maxsize=16)
def _engine_help(executable: Path) -> str:
    """``--help`` text of an engine binary, cached per path (only a successful probe is cached)."""
    result = subprocess.run([str(executable), "--help"], capture_output=True,
                            text=True, encoding="utf-8", errors="replace", check=True,
                            timeout=15, cwd=str(executable.parent))
    return result.stdout + result.stderr


@lru_cache(maxsize=16)
def _direct_io_args(executable: Path) -> tuple[str, ...]:
    """Pick the direct-I/O loading flag this build supports, including older pinned builds."""
    help_text = _engine_help(executable)
    if "--load-mode" in help_text:
        return ("--load-mode", "dio")
    return ("-dio",) if "--direct-io" in help_text else ()


def _api_key_file_supported(executable: Path) -> bool:
    """Whether this build understands ``--api-key-file``. Deliberately uncached so a transient
    ``--help`` failure is retried on the next spawn instead of pinning the key into argv."""
    try:
        return "--api-key-file" in _engine_help(executable)
    except (OSError, subprocess.SubprocessError):
        return False


class DefaultRouterStrategy:
    """Shared base for engines that speak the llama.cpp router's OpenAI-compatible HTTP API.

    Subclasses supply ``spec`` and ``build_launch_plan``; the HTTP surface the supervisor drives
    (``/health``, ``/models``, ``/slots``, ``/metrics``, ``/v1/chat/completions``) is assumed and
    needs no code here. ``clear_help_cache`` exists so tests can reset the ``--help`` memoisation.
    """

    _spec: EngineSpec

    @property
    def spec(self) -> EngineSpec:
        return self._spec

    def build_launch_plan(self, ctx: LaunchContext) -> LaunchPlan:  # pragma: no cover - abstract
        raise NotImplementedError

    @staticmethod
    def clear_help_cache() -> None:
        _engine_help.cache_clear()
        _direct_io_args.cache_clear()


class LlamaCppStrategy(DefaultRouterStrategy):
    """llama.cpp's ``llama-server`` run in router mode."""

    _spec = EngineSpec(
        name="llamacpp",
        aliases=LLAMACPP_ALIASES,
        binary_name="llama-server",
        backend_packages=LLAMACPP_BACKEND_PACKAGES,
        health_route="/health",
    )

    def build_launch_plan(self, ctx: LaunchContext) -> LaunchPlan:
        """The exact argv ``supervisor._spawn`` used to assemble inline, now owned by the engine.

        The key goes in via ``--api-key-file`` when the file's bytes are intact and the build
        supports it (keeps the key out of ``ps`` and the spawn log); otherwise via ``--api-key``.
        """
        exe = ctx.binary
        reads_key_from_file = bool(ctx.api_key_file) and _api_key_file_supported(exe)
        if reads_key_from_file:
            key_args: tuple[str, ...] = ("--api-key-file", str(ctx.api_key_file))
        else:
            key_args = ("--api-key", ctx.api_key)
        argv = [
            str(exe),
            "--host", ctx.host,
            "--port", str(ctx.port),
            *key_args,
            "--models-max", str(ctx.models_max),
            # Residency contract: a chat request to a staged-but-unloaded model loads it (slow
            # first token) instead of a bare 400/404 after an eject.
            "--models-autoload",
            "--metrics",          # opt-in flag; supervisor telemetry needs it
            "--slots",            # /slots endpoint is also opt-in; is_idle reads it
            "--no-ui",
            "--jinja",
            # Direct I/O on model load bypasses the page cache so a multi-GB load doesn't evict
            # half the OS cache — measured faster on NVMe, and our router bounces reload often.
            *_direct_io_args(exe),
        ]
        if ctx.preset_path and ctx.preset_path.exists():
            argv += ["--models-preset", str(ctx.preset_path)]
        else:
            argv += ["--models-dir", str(ctx.models_dir)]
        argv += list(ctx.extra_args)
        return LaunchPlan(argv=argv, reads_key_from_file=reads_key_from_file)


# Registered on import. The default engine: config that names none, or "auto", resolves here —
# preserving the historical behavior where the managed server was always llama.cpp.
register_engine(LlamaCppStrategy(), default=True)
