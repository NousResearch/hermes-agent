"""PluginContext's explicit ``register_<category>_provider`` methods each run their own row of the
registrar table."""

import importlib

import pytest

from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest
from hermes_cli.plugins_registrars import _SCOPED_PROVIDER_REGISTRARS
from hermes_constants import get_hermes_home


def _provider_for(base_ref: str, name: str):
    module, attr = base_ref.split(":")
    base = getattr(importlib.import_module(module), attr)
    attrs = {"name": name, "prefix": f"{name}:", "label": "Probe", "implementation_revision": "1"}
    if hasattr(base, "assignees"):  # a Kanban worker lane must name an assignee or a board
        attrs["assignees"] = (name,)
    cls = type(f"Probe{attr}", (base,), attrs)
    cls.__abstractmethods__ = frozenset()
    return cls()


def _configure_catalog_row(ctx, method, name):
    if method != "register_skill_catalog":
        return name
    from hermes_cli.config import atomic_config_write
    from hermes_cli.skill_catalog.identity import source_id
    ctx.manifest.capabilities = ["skills.catalog"]
    atomic_config_write(ctx._manager.home_path / "config.yaml", {"plugins": {
        "enabled": ["probe"], "entries": {"probe": {"granted_capabilities": ["skills.catalog"]}}}})
    return source_id("probe", name)


@pytest.mark.parametrize("row", _SCOPED_PROVIDER_REGISTRARS, ids=lambda row: row[0])
def test_each_registrar_registers_into_its_rows_registry(row):
    method, kind, registry_mod, base_ref = row[:4]
    name = "probe" + kind.replace("_", "")
    provider = _provider_for(base_ref, name)
    manager = PluginManager()
    ctx = PluginContext(PluginManifest(name="probe", source="bundled"), manager)
    registry = importlib.import_module(registry_mod)
    name = _configure_catalog_row(ctx, method, name)

    handle = getattr(ctx, method)(provider)
    try:
        assert handle is not None and handle.kind == kind
        assert registry.snapshot_registration(name, scope=manager.scope_key) is provider
    finally:
        if handle is not None:
            handle.dispose()
    assert registry.snapshot_registration(name, scope=manager.scope_key) is None


@pytest.mark.parametrize(
    "row", [r for r in _SCOPED_PROVIDER_REGISTRARS if r[6].get("admit")], ids=lambda row: row[0]
)
def test_admission_is_judged_under_the_managers_home(row, tmp_path, monkeypatch):
    method, kind, _registry_mod, base_ref, *_rest, options = row
    module, attr = options["admit"].split(":")
    homes = []
    monkeypatch.setattr(
        importlib.import_module(module), attr, lambda manifest: homes.append(get_hermes_home()) or "refused"
    )
    owner_home = tmp_path / "owner-home"
    owner_home.mkdir()
    manager = PluginManager(scope_key=str(owner_home))
    ctx = PluginContext(PluginManifest(name="probe", source="user"), manager)

    assert getattr(ctx, method)(_provider_for(base_ref, "probeadmit" + kind.replace("_", ""))) is None
    assert homes == [manager.home_path] and manager.home_path != get_hermes_home()
