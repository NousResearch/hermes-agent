"""One gateway serves several profiles; each passive update check belongs to its own home."""
from types import SimpleNamespace

import pytest

import hermes_yaml as yaml

from hermes_cli import banner, source_check
from hermes_cli.update_source import configured_repo_url, source_label


@pytest.fixture
def profiles(tmp_path, monkeypatch):
    root = tmp_path / ".hermes"
    homes = {name: root / "profiles" / name for name in ("work", "play")}
    for name, home in homes.items():
        home.mkdir(parents=True)
        (home / "config.yaml").write_text(
            yaml.safe_dump({"updates": {"repo_url": f"{name}/fork"}}), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))

    def check(**_kwargs):  # reads the ambient home, as the real probe's helpers do
        source = source_label(configured_repo_url(), "main")
        return {"behind": 1 if source.startswith("work/") else 2, "source": source}
    monkeypatch.setattr(source_check, "check_for_updates", check)
    monkeypatch.setattr(banner, "_skip_background_prefetch", lambda: False)
    monkeypatch.setattr(banner, "_update_checks", {})
    return homes


EXPECTED = {"work": (1, "work/fork@main"), "play": (2, "play/fork@main")}


def test_gateway_inventory_reports_each_owners_source(profiles):
    from gateway.session_local_inventory import volatile_inventory

    for name in ("work", "play", "work"):
        authority = SimpleNamespace(profile_id=str(profiles[name]), runner=SimpleNamespace(
            config=SimpleNamespace(multiplex_profiles=True)))
        fields = volatile_inventory(authority, None)
        assert (fields["update_behind"], fields["update_source"]) == EXPECTED[name]


def test_tui_session_info_reports_each_sessions_source(profiles):
    from tui_gateway import server

    for name in ("work", "play"):
        info = server._session_info(None, {"profile_home": str(profiles[name])})
        assert (info["update_behind"], info["update_source"]) == EXPECTED[name]
