"""Compatibility between standalone provider contracts and the native plugin surface."""

from __future__ import annotations

import contextvars
import inspect
import subprocess
import sys
from dataclasses import FrozenInstanceError, asdict
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Protocol

import pytest

from agent import (
    browser_provider,
    delegation_provider,
    memory_provider,
    provider_base,
    terminal_env_provider,
    transcription_provider,
    tts_provider,
)


def test_standalone_import():
    # No site packages, pre-imported test modules or editable installs. Refuse
    # even attempted optional imports, not just those that stay in sys.modules.
    probe = """
import sys
class OnlySDKAndStdlib:
    def find_spec(self, fullname, path, target=None):
        root = fullname.partition('.')[0]
        if root != 'hermes_sdk' and root not in sys.stdlib_module_names:
            raise AssertionError(fullname)
sys.meta_path.insert(0, OnlySDKAndStdlib())
sys.path.append(sys.argv[1])
from hermes_sdk import _spi_base, providers
assert providers.ProviderBase is _spi_base.ProviderBase
assert providers.CatalogProviderBase is _spi_base.CatalogProviderBase
assert providers.resolve_type('agent.tts_provider:TTSProvider') is providers.TTSProvider
"""
    subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c", probe, str(Path(__file__).resolve().parents[2])],
        check=True, timeout=30,
    )


@pytest.fixture(scope="module")
def sdk():
    return import_module("hermes_sdk.providers")


# (legacy module, contract, stable ID suffix). Special cases are not registrable roles.
CONTRACTS = [
    (provider_base, "ProviderBase", "base"),
    (provider_base, "CatalogProviderBase", "catalog"),
    (tts_provider, "TTSProvider", "tts"),
    (transcription_provider, "TranscriptionProvider", "transcription"),
    (transcription_provider, "TranscriptionStreamSession", "transcription_stream_session"),
    (browser_provider, "BrowserProvider", "browser"),
    (delegation_provider, "DelegationProvider", "delegation"),
    (delegation_provider, "DelegationRouteError", "delegation_route_error"),
    (terminal_env_provider, "TerminalEnvironmentProvider", "terminal_env"),
    (memory_provider, "MemoryProvider", "memory"),
    (memory_provider, "RecallStatus", "recall_status"),
]


def _surface(cls):
    result = {}
    for name, member in vars(cls).items():
        if name.startswith("_"):
            continue
        if isinstance(member, property):
            result[name] = (property, inspect.signature(member.fget), member.__doc__)
        elif inspect.isfunction(member):
            result[name] = (inspect.signature(member), member.__doc__)
        else:
            result[name] = member
    return result


@pytest.mark.parametrize("module,name,suffix", CONTRACTS)
def test_contract_parity_and_references(sdk, module, name, suffix, monkeypatch):
    old, new = getattr(module, name), getattr(sdk, name)
    assert new.__doc__ == old.__doc__
    assert new.__annotations__ == old.__annotations__
    assert new.__bases__ == tuple(getattr(sdk, b.__name__, b) for b in old.__bases__)
    assert getattr(new, "__abstractmethods__", None) == getattr(old, "__abstractmethods__", None)
    assert _surface(new) == _surface(old)
    assert name in sdk.__all__
    if not issubclass(new, BaseException):
        assert inspect.signature(new) == inspect.signature(old)
    key = f"plugins.providers.{suffix}"
    monkeypatch.setattr(new, "__module__", "elsewhere")
    assert sdk.type_id(new) == key
    assert sdk.resolve_type(key) is new
    assert sdk.resolve_type(f"{module.__name__}:{name}") is new


def _concrete(cls):
    def stub(self, *args, **kwargs):
        return True

    attrs: dict[str, object] = {k: stub for k in cls.__abstractmethods__}
    if "name" in attrs:
        attrs["name"] = "test-provider"
    return type("Example", (cls,), attrs)


def _defaults(cls):
    # Exercise every inherited and local concrete method with its optional
    # arguments omitted. Required inputs here are inert: no host or network.
    instance = _concrete(cls)()
    results = {}
    for name, member in inspect.getmembers(cls):
        if name.startswith("_") or name in cls.__abstractmethods__:
            continue
        if not inspect.isfunction(member):
            results[name] = getattr(instance, name)
            continue
        method = getattr(instance, name)
        args = [p.name for p in inspect.signature(method).parameters.values()
                if p.default is p.empty and p.kind == p.POSITIONAL_OR_KEYWORD]
        try:
            results[name] = method(*args)
        except NotImplementedError as exc:
            results[name] = (type(exc), str(exc))
    return results


@pytest.mark.parametrize("module,name", [(m, n) for m, n, _ in CONTRACTS if inspect.isabstract(getattr(m, n))])
def test_default_behavior(sdk, module, name):
    assert _defaults(getattr(sdk, name)) == _defaults(getattr(module, name))


@pytest.mark.parametrize("module", [tts_provider, delegation_provider, memory_provider])
def test_constants_and_helpers(sdk, module):
    for name, value in vars(module).items():
        if name.isupper() and not inspect.isclass(value):
            assert getattr(sdk, name) == value
            assert type(getattr(sdk, name)) is type(value)
        elif inspect.isfunction(value) and not name.startswith("_") and value.__module__ == module.__name__:
            assert inspect.signature(getattr(sdk, name)) == inspect.signature(value)
            assert getattr(sdk, name).__doc__ == value.__doc__


def test_catalog_and_formats(sdk):
    for module in (tts_provider, sdk):
        provider = _concrete(module.TTSProvider)()
        provider.list_models = lambda: [{"id": "first"}, {"id": "other"}]
        provider.list_voices = lambda: [{"id": "voice"}]
        assert provider.default_model() == "first"
        assert provider.default_voice() == "voice"
        assert provider.get_setup_schema() == {"name": "Test-Provider", "badge": "", "tag": "", "env_vars": []}
        assert [module.resolve_output_format(v) for v in (None, " JPG ", " OPUS ")] == ["mp3", "mp3", "opus"]


def test_delegation_settings_and_error(sdk):
    for module in (delegation_provider, sdk):
        provider = _concrete(module.DelegationProvider)()
        own = {"enabled": False}
        assert provider.settings({"backends": {provider.name: own}}) is own
        for bad in (None, {"backends": 42}, {"backends": {provider.name: []}}):
            assert provider.settings(bad) == {}
        with pytest.raises(ValueError, match="refused"):
            raise module.DelegationRouteError("refused")


def test_terminal_unavailable_and_failed_probe(sdk):
    def unavailable():
        raise RuntimeError("offline")

    for module in (terminal_env_provider, sdk):
        provider = _concrete(module.TerminalEnvironmentProvider)()
        provider.is_container = False
        assert provider.skip_container_guards is False
        provider.is_available = lambda: False
        assert provider.probe() == ("needs_setup", "test-provider is not configured.")
        assert not provider.check_requirements({})
        provider.is_available = unavailable
        assert provider.doctor_checks() == [(False, "test-provider backend", "(not configured — see setup instructions)")]


def test_memory_helpers(sdk):
    assert asdict(sdk.RecallStatus("store", 2)) == asdict(memory_provider.RecallStatus("store", 2))
    with pytest.raises(FrozenInstanceError):
        sdk.RecallStatus("store", 2).count = 0
    for text in (None, "", " Built-In ", "none", "Hi!", "thanks :)", "/help", "note", "k8s"):
        assert sdk.is_core_memory_provider(text) == memory_provider.is_core_memory_provider(text)
        assert sdk.is_trivial_prompt(text) == memory_provider.is_trivial_prompt(text)
    for module in (memory_provider, sdk):
        scope = contextvars.ContextVar("scope", default="empty")
        token = scope.set("original")
        seen = []
        bound = module.ctx_bound(scope.get)
        thread = module.spawn_context_thread(
            lambda a, *, b: seen.append((a, b, scope.get())), name="recall", args=(1,), kwargs={"b": 2},
        )
        scope.reset(token)
        assert bound() == "original"
        assert thread.daemon and thread.name == "recall" and thread.ident is None
        thread.start()
        thread.join(timeout=5)
        assert seen == [(1, 2, "original")]


@pytest.mark.parametrize("role,name,legacy", [
    ("context_engine", "ContextEngineProtocol", "agent.context_engine:ContextEngine"),
    ("image_gen", "ImageGenProviderProtocol", "agent.image_gen_provider:ImageGenProvider"),
    ("video_gen", "VideoGenProviderProtocol", "agent.video_gen_provider:VideoGenProvider"),
    ("web_search", "WebSearchProviderProtocol", "agent.web_search_provider:WebSearchProvider"),
    ("secret_source", "SecretSourceProtocol", "agent.secret_sources.base:SecretSource"),
    ("cron_providers", "CronSchedulerProtocol", "cron.scheduler_provider:CronScheduler"),
    ("computer_use", "ComputerUseProviderProtocol", "tools.computer_use.backend:ComputerUseProvider"),
    ("model_provider", "ModelProviderProfileProtocol", "providers.base:ProviderProfile"),
])
def test_specialized_contracts(sdk, role, name, legacy):
    contract = getattr(sdk, name)
    assert name in sdk.__all__
    assert Protocol in contract.__mro__
    assert sdk.PROVIDER_ROLES[role] is contract
    assert sdk.resolve_type(legacy) is sdk.resolve_type(sdk.type_id(contract)) is contract
    module, _, cls = legacy.partition(":")
    native = getattr(import_module(module), cls)
    for method, fn in inspect.getmembers(contract, inspect.isfunction):
        if not method.startswith("_"):
            assert _call_shape(fn) == _call_shape(getattr(native, method))


def _call_shape(fn):
    return [(p.name, p.kind, p.default) for p in inspect.signature(fn).parameters.values()]


def test_early_versioned_ids_remain_readable(sdk):
    assert sdk.resolve_type("providers.base.v1") is sdk.ProviderBase
    assert sdk.resolve_type("providers.catalog.v1") is sdk.CatalogProviderBase
    assert sdk.resolve_type("providers.tts.v1") is sdk.TTSProvider


def test_unknown_references_do_not_import(sdk):
    with pytest.raises(ValueError, match="unknown provider contract"):
        sdk.type_id(_concrete(sdk.TTSProvider))
    for unknown in ("plugins.providers.unknown", "builtins:str", "agent.tts_provider:Other"):
        with pytest.raises(ValueError, match="unknown provider reference"):
            sdk.resolve_type(unknown)


@pytest.mark.parametrize("role,registrar", [
    ("tts", "register_tts_provider"),
    ("transcription", "register_transcription_provider"),
    ("browser", "register_browser_provider"),
    ("delegation", "register_delegation_provider"),
    ("terminal_env", "register_terminal_environment_provider"),
    ("memory", "register_memory_provider"),
])
def test_native_binders(sdk, role, registrar):
    contract = sdk.PROVIDER_ROLES[role]
    assert sdk.resolve_type(f"plugins.providers.{role}") is contract
    bind = getattr(sdk, f"bind_{role}")
    recorded = []

    def record(provider):
        recorded.append(provider)
        return None if role == "memory" else object()

    ctx = SimpleNamespace(**{registrar: record})
    factory = _concrete(contract)
    register = bind(factory)
    assert register(ctx) is None
    assert register(ctx) is None
    first, second = recorded
    assert first is not second and type(first) is type(second) is factory
    with pytest.raises(TypeError, match=contract.__name__):
        bind(object)(ctx)
    with pytest.raises(TypeError, match=contract.__name__):
        bind(lambda: object())(ctx)
    assert recorded == [first, second]
    if role != "memory":
        with pytest.raises(RuntimeError, match="host refused"):
            register(SimpleNamespace(**{registrar: lambda provider: None}))
