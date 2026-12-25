"""The pluggable-engine seam: the registry routes by name/alias, the llama.cpp strategy builds the
historical argv, and a second engine can take llama.cpp's place without the supervisor changing.
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli.local_runtime import supervisor
from hermes_cli.local_runtime.engines import llamacpp
from hermes_cli.local_runtime.engines.base import (
    EngineSpec,
    EngineStrategy,
    LaunchContext,
    LaunchPlan,
)
from hermes_cli.local_runtime.engines.registry import (
    EngineConflictError,
    all_engine_aliases,
    get_engine_strategy,
    register_engine,
    resolve_engine_name,
)


@pytest.fixture(autouse=True)
def _clear_help_cache():
    llamacpp.DefaultRouterStrategy.clear_help_cache()
    yield
    llamacpp.DefaultRouterStrategy.clear_help_cache()


def _ctx(tmp_path: Path, **overrides) -> LaunchContext:
    base = dict(
        binary=tmp_path / "engine" / "llama-server",
        models_dir=tmp_path / "models",
        host="127.0.0.1",
        port=19001,
        api_key="secret-key",
        api_key_file=None,
        models_max=4,
        preset_path=None,
        extra_args=(),
    )
    base.update(overrides)
    return LaunchContext(**base)


# ── registry ────────────────────────────────────────────────


def test_llamacpp_is_the_default_engine():
    assert get_engine_strategy().spec.name == "llamacpp"
    assert get_engine_strategy("auto").spec.name == "llamacpp"
    assert get_engine_strategy("").spec.name == "llamacpp"


@pytest.mark.parametrize("alias", ["llamacpp", "llama.cpp", "llama-cpp", "LLAMA.CPP", "  LlamaCpp  "])
def test_aliases_resolve_case_insensitively(alias):
    assert get_engine_strategy(alias).spec.name == "llamacpp"
    assert resolve_engine_name(alias) == "llamacpp"


def test_unknown_engine_fails_loudly():
    with pytest.raises(KeyError):
        get_engine_strategy("does-not-exist")
    assert resolve_engine_name("does-not-exist") is None


def test_registering_a_conflicting_alias_is_rejected():
    class Clash:
        spec = EngineSpec(name="clash", aliases=frozenset({"llama.cpp"}), binary_name="x")

        def build_launch_plan(self, ctx):  # pragma: no cover - never reached
            return LaunchPlan(argv=[])

    with pytest.raises(EngineConflictError):
        register_engine(Clash())


def test_builtin_aliases_are_discoverable():
    assert {"llamacpp", "llama.cpp", "llama-cpp"} <= set(all_engine_aliases())


# ── llama.cpp argv parity ───────────────────────────────────


def _help(text):
    def run(argv, **kwargs):
        return subprocess.CompletedProcess(argv, 0, text, "")
    return run


def test_llamacpp_launch_plan_matches_the_historical_argv(tmp_path, monkeypatch):
    monkeypatch.setattr(llamacpp.subprocess, "run", _help("--load-mode MODE\n--api-key-file FILE"))
    ctx = _ctx(tmp_path)
    plan = get_engine_strategy("llamacpp").build_launch_plan(ctx)
    assert plan.argv == [
        str(ctx.binary),
        "--host", "127.0.0.1",
        "--port", "19001",
        "--api-key", "secret-key",
        "--models-max", "4",
        "--models-autoload",
        "--metrics",
        "--slots",
        "--no-ui",
        "--jinja",
        "--load-mode", "dio",
        "--models-dir", str(ctx.models_dir),
    ]
    assert plan.reads_key_from_file is False


def test_llamacpp_prefers_api_key_file_when_supported(tmp_path, monkeypatch):
    key_file = tmp_path / ".api_key"
    key_file.write_text("secret-key", encoding="utf-8")
    monkeypatch.setattr(llamacpp.subprocess, "run", _help("--api-key-file FILE\n--direct-io"))
    plan = get_engine_strategy("llamacpp").build_launch_plan(_ctx(tmp_path, api_key_file=key_file))
    assert "--api-key-file" in plan.argv
    assert str(key_file) in plan.argv
    assert "--api-key" not in plan.argv
    assert "secret-key" not in plan.argv  # the key never reaches argv
    assert plan.reads_key_from_file is True


def test_llamacpp_falls_back_to_argv_key_when_file_flag_unsupported(tmp_path, monkeypatch):
    key_file = tmp_path / ".api_key"
    key_file.write_text("secret-key", encoding="utf-8")
    monkeypatch.setattr(llamacpp.subprocess, "run", _help("--model FILE"))  # old build
    plan = get_engine_strategy("llamacpp").build_launch_plan(_ctx(tmp_path, api_key_file=key_file))
    assert plan.argv[plan.argv.index("--api-key") + 1] == "secret-key"
    assert "--api-key-file" not in plan.argv
    assert plan.reads_key_from_file is False


def test_llamacpp_uses_preset_file_over_models_dir(tmp_path, monkeypatch):
    preset = tmp_path / "presets.ini"
    preset.write_text("[x]\n", encoding="utf-8")
    monkeypatch.setattr(llamacpp.subprocess, "run", _help("--load-mode MODE"))
    plan = get_engine_strategy("llamacpp").build_launch_plan(_ctx(tmp_path, preset_path=preset))
    assert plan.argv[-2:] == ["--models-preset", str(preset)]
    assert "--models-dir" not in plan.argv


def test_llamacpp_appends_extra_args_last(tmp_path, monkeypatch):
    monkeypatch.setattr(llamacpp.subprocess, "run", _help("--load-mode MODE"))
    plan = get_engine_strategy("llamacpp").build_launch_plan(_ctx(tmp_path, extra_args=("--flash-attn", "on")))
    assert plan.argv[-2:] == ["--flash-attn", "on"]


# ── swapping the engine without touching the supervisor ─────


class FakeEngine:
    """An engine that serves the same HTTP API but launches a different binary with its own flags."""

    spec = EngineSpec(
        name="fake-uzu",
        aliases=frozenset({"uzu", "fake-uzu"}),
        binary_name="uzu-server",
        backend_packages={"metal": "uzu-metal", "cpu": "uzu-cpu"},
        health_route="/healthz",
    )

    def build_launch_plan(self, ctx: LaunchContext) -> LaunchPlan:
        return LaunchPlan(argv=[str(ctx.binary), "--serve", "--port", str(ctx.port),
                                "--token", ctx.api_key, "--model-dir", str(ctx.models_dir)])


def test_fake_engine_satisfies_the_protocol():
    assert isinstance(FakeEngine(), EngineStrategy)


def test_supervisor_launches_whichever_engine_it_is_given(tmp_path, monkeypatch):
    monkeypatch.setattr(supervisor, "runtimes_root", lambda: tmp_path / "runtime")
    commands = []
    monkeypatch.setattr(supervisor, "spawn_server", lambda argv, **kwargs: (
        commands.append(argv) or SimpleNamespace(pid=321, poll=lambda: 0), None,
    ))
    sup = supervisor.LlamaServerSupervisor(tmp_path / "bin" / "uzu-server", tmp_path / "models",
                                           port=20002, engine=FakeEngine())
    monkeypatch.setattr(sup, "_write_state", lambda: None)
    try:
        sup._spawn()
    finally:
        sup.stop()
    assert commands[0][0].endswith("uzu-server")
    assert "--serve" in commands[0]
    assert "--models-autoload" not in commands[0]  # llama.cpp-only flag must not leak in
    assert sup.engine.spec.health_route == "/healthz"


def test_supervisor_defaults_to_llamacpp_when_no_engine_is_given(tmp_path, monkeypatch):
    sup = supervisor.LlamaServerSupervisor(tmp_path / "llama-server", tmp_path / "models", port=20003)
    assert sup.engine.spec.name == "llamacpp"
