"""Behaviour contract of ``find_external_tool`` and its ``find_bws`` / ``find_iron_proxy`` callers (#163410)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import pm
from agent import external_tools
from agent.proxy_sources.iron_proxy import find_iron_proxy
from agent.secret_sources.bitwarden import find_bws


@pytest.fixture
def no_path_tool(monkeypatch):
    monkeypatch.setattr(external_tools.shutil, "which", lambda name: None)


def test_path_hit_wins_without_touching_pm(monkeypatch):
    monkeypatch.setattr(external_tools.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(pm, "installed_package", lambda name: pytest.fail("PM consulted despite PATH hit"))

    assert external_tools.find_external_tool("bws", install_if_missing=True) == Path("/usr/bin/bws")


def test_pm_installed_binary_is_used_without_installing(no_path_tool, monkeypatch):
    monkeypatch.setattr(pm, "installed_package", lambda name: SimpleNamespace(binary=Path(f"/store/{name}")))
    monkeypatch.setattr(pm, "ensure", lambda *a, **k: pytest.fail("ensure called for an installed package"))

    assert external_tools.find_external_tool("iron-proxy", install_if_missing=True) == Path("/store/iron-proxy")


def test_missing_tool_is_not_installed_unless_asked(no_path_tool, monkeypatch):
    monkeypatch.setattr(pm, "installed_package", lambda name: None)
    monkeypatch.setattr(pm, "ensure", lambda *a, **k: pytest.fail("lazy install without install_if_missing"))

    assert external_tools.find_external_tool("bws") is None


def test_missing_tool_is_ensured_on_request(no_path_tool, monkeypatch):
    installed: list[str] = []
    monkeypatch.setattr(pm, "installed_package",
                        lambda name: SimpleNamespace(binary=Path(f"/store/{name}")) if name in installed else None)
    monkeypatch.setattr(pm, "ensure", lambda name, **k: installed.append(name))

    assert external_tools.find_external_tool("bws", install_if_missing=True) == Path("/store/bws")
    assert installed == ["bws"]


def test_install_failure_reads_as_not_found_and_warns(no_path_tool, monkeypatch, caplog):
    def boom(name, **k):
        raise RuntimeError("offline")

    monkeypatch.setattr(pm, "installed_package", lambda name: None)
    monkeypatch.setattr(pm, "ensure", boom)

    with caplog.at_level("WARNING", logger=external_tools.logger.name):
        assert external_tools.find_external_tool("iron-proxy", install_if_missing=True) is None
    assert "iron-proxy auto-install failed: offline" in caplog.text


@pytest.mark.parametrize("finder, tool", [(find_bws, "bws"), (find_iron_proxy, "iron-proxy")])
def test_named_finders_look_up_their_own_tool(finder, tool, monkeypatch):
    calls = []
    monkeypatch.setattr(external_tools, "shutil", SimpleNamespace(which=lambda name: calls.append(name) or f"/x/{name}"))

    assert finder(install_if_missing=True) == Path(f"/x/{tool}")
    assert calls == [tool]
