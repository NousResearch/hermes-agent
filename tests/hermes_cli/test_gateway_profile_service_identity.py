"""Service installation/discovery must agree without cross-root collisions (#93349)."""
from pathlib import Path

import hermes_constants
from hermes_cli import gateway
from hermes_cli.gateway_runtime_service import service_suffix


def test_native_profile_service_names_remain_stable(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    root = tmp_path / ".hermes"
    monkeypatch.setattr(hermes_constants, "account_default_hermes_home", lambda: root)
    for home, suffix in ((root, ""), (root / "profiles" / "coder", "coder")):
        home.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv("HERMES_HOME", str(home))
        ending = f"-{suffix}" if suffix else ""
        assert gateway.get_service_name() == f"hermes-gateway{ending}"
        assert gateway.get_launchd_label() == f"ai.hermes.gateway{ending}"
        assert service_suffix(home) == suffix


def test_custom_profiles_have_distinct_install_and_discovery_names(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "account")
    identities = []
    for root in (tmp_path / "a", tmp_path / "b"):
        home = root / "profiles" / "coder"
        home.mkdir(parents=True)
        (home / "config.yaml").write_text("{}\n")
        monkeypatch.setenv("HERMES_HOME", str(home))
        suffix = service_suffix(home)
        assert gateway.get_service_name() == f"hermes-gateway-{suffix}"
        assert gateway.get_launchd_label() == f"ai.hermes.gateway-{suffix}"
        assert f"ai.hermes.gateway-{suffix}" in gateway.launchd_gateway_labels_for_install()
        identities.append(suffix)
    assert identities[0] != identities[1]
