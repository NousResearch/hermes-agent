"""Profile-isolation, thread-safety, and catalog-compat tests for lazy provider URL maps."""

from __future__ import annotations

from contextlib import contextmanager
import logging
import textwrap
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agent import model_metadata as mm
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tests._fixtures.provider_registry_isolation import forget_discovery, isolated_provider_registry

_PLUGIN_SOURCE = textwrap.dedent(
    """
    from providers import register_provider
    from providers.base import ProviderProfile

    register_provider(ProviderProfile(
        name="{name}",
        base_url="https://api.{name}.example/v1",
    ))
    """
)


@contextmanager
def _bound_home(home: Path):
    token = set_hermes_home_override(home)
    try:
        yield
    finally:
        reset_hermes_home_override(token)


def _install_provider_plugin(home: Path, name: str) -> None:
    plugin_dir = home / "plugins" / name
    plugin_dir.mkdir(parents=True, exist_ok=True)
    (plugin_dir / "plugin.yaml").write_text(f"name: {name}\nkind: model-provider\n", encoding="utf-8")
    (plugin_dir / "__init__.py").write_text(_PLUGIN_SOURCE.format(name=name), encoding="utf-8")


def test_url_to_provider_map_is_profile_scoped_and_leaves_static_table_unmutated(tmp_path):
    """A user provider plugin installed only in home A must resolve under A, never leak to home B,
    and never mutate the static module-level _URL_TO_PROVIDER dict."""
    home_a = tmp_path / "home_a"
    home_b = tmp_path / "home_b"
    home_a.mkdir()
    home_b.mkdir()
    _install_provider_plugin(home_a, "acme")

    with isolated_provider_registry():
        mm._url_to_provider_by_home.clear()
        with _bound_home(home_a):
            assert mm._infer_provider_from_url("https://api.acme.example/v1") == "acme"
        with _bound_home(home_b):
            assert mm._infer_provider_from_url("https://api.acme.example/v1") is None
        with _bound_home(home_a):
            assert mm._infer_provider_from_url("https://api.acme.example/v1") == "acme"

    assert "api.acme.example" not in mm._URL_TO_PROVIDER


def test_url_to_provider_map_is_thread_safe_on_cold_reads(tmp_path):
    """Concurrent cold lookups wait for discovery and never observe a half-built URL map."""
    with isolated_provider_registry(), _bound_home(tmp_path):
        def _lookup(_: int) -> str | None:
            return mm._infer_provider_from_url("https://ai-gateway.vercel.sh/v1")

        for _ in range(5):
            forget_discovery()
            mm._url_to_provider_by_home.clear()
            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(_lookup, range(8)))
            assert results == ["ai-gateway"] * 8


def test_list_providers_and_bound_registry_key_never_stall_mid_discovery(tmp_path, monkeypatch, caplog):
    """Import-time callers (models_catalog_static, auth) invoke list_providers() and
    bound_registry_key() while holding a module import lock; blocking them on _DISCOVERY_DONE
    inverts locks with plugins that import those modules during discovery."""
    import providers

    entered = threading.Event()
    release = threading.Event()

    def _paused_discovery() -> None:
        entered.set()
        release.wait(2.0)

    with isolated_provider_registry(), _bound_home(tmp_path):
        monkeypatch.setattr(providers, "_DISCOVERY_WAIT_S", 0.2)
        monkeypatch.setattr(providers, "_run_discovery_steps", _paused_discovery)
        monkeypatch.setattr(providers, "_discover_bundled_providers", _paused_discovery)

        worker = threading.Thread(target=providers._discover_providers)
        worker.start()
        assert entered.wait(2.0)
        try:
            with caplog.at_level(logging.WARNING, logger="providers"):
                providers.list_providers()
                providers.bound_registry_key()
        finally:
            release.set()
            worker.join(timeout=2.0)

    assert not any("still running" in rec.getMessage() for rec in caplog.records)


def test_codex_900k_base_remains_importable_from_model_metadata_for_catalog_plugins():
    """Pinned catalog plugins (codex-truly) import is_codex_900k_base from agent.model_metadata."""
    from agent.codex_context_variants import is_codex_900k_base as canonical
    from agent.model_metadata import is_codex_900k_base as compat

    assert compat is canonical
