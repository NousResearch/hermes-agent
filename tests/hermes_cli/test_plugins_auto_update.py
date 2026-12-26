"""Unattended plugin updates: catalog installs ride ``plugins.auto_apply``, one updater per plugin, the
Desktop/TUI RPC switch + update-all, and the catalog notice after ``hermes update``."""

from __future__ import annotations

import json
import threading
import time
from unittest.mock import Mock

import pytest


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "hermes-home"
    (home / "plugins").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


class _Row:
    def __init__(self, name, klass, update_available=True):
        self.name, self.klass, self.update_available = name, klass, update_available
        self.needs_fixing = self.reason = self.min_hermes = None
        self.current, self.latest = "a" * 40, "b" * 40

    def to_json(self):
        return {"name": self.name, "class": self.klass, "update_available": self.update_available}


def test_auto_apply_moves_catalog_installs_too(home):
    """A catalog install is re-pinned by auto-apply like a git install; pip rows still never move."""
    from hermes_cli import plugins_cadence as cad

    applied = []
    rows = [_Row("git-plug", "git"), _Row("catalog-plug", "catalog"), _Row("pip-plug", "pip")]
    cad.run_scheduled_check(run_checks_fn=lambda _dir: rows, plugins_dir=home / "plugins",
                            apply_updates_fn=applied.append,
                            config_get=lambda _s, key: True if key == "auto_apply" else 24)
    assert applied == ["git-plug", "catalog-plug"]


def test_second_updater_of_the_same_plugin_is_refused_without_touching_it(home):
    """The gateway's auto-apply tick holds the plugin; a Desktop click on Update changes nothing."""
    from hermes_cli.plugins_auto_update import plugin_update_lock
    from hermes_cli.plugins_cmd_update import dashboard_update_user_plugin

    target = home / "plugins" / "busy-plug"
    target.mkdir()
    (target / "plugin.yaml").write_text("name: busy-plug\nversion: 1.0.0\n", encoding="utf-8")
    held, release = threading.Event(), threading.Event()

    def holder():
        with plugin_update_lock(target):
            held.set()
            release.wait(10)

    thread = threading.Thread(target=holder)
    thread.start()
    try:
        assert held.wait(5)
        result = dashboard_update_user_plugin("busy-plug")
    finally:
        release.set()
        thread.join(5)
    assert result["ok"] is False and "already being updated" in result["error"]
    assert (target / "plugin.yaml").read_text(encoding="utf-8").startswith("name: busy-plug")


def test_rpc_switch_and_update_all_round_trip(home, monkeypatch):
    """Desktop's switch writes the profile's plugins.auto_apply; Update all reports each plugin and
    never accepts a widened pin on the user's behalf."""
    from hermes_cli import plugins_cmd_update, plugins_updates
    from tui_gateway import server

    def rpc(**params):
        return server.handle_request({"id": "1", "method": "plugins.manage", "params": params})["result"]

    assert rpc(action="auto_update")["auto_apply"] is True  # on by default
    assert rpc(action="auto_update", enable=False)["auto_apply"] is False
    assert "auto_apply: false" in (home / "config.yaml").read_text(encoding="utf-8")
    assert rpc(action="auto_update", enable=True)["auto_apply"] is True

    rows = [_Row("fresh", "git"), _Row("widened", "catalog"), _Row("pinned", "git", update_available=False)]
    rows[2].reason = "pinned to an exact revision"
    monkeypatch.setattr(plugins_updates, "run_checks", lambda _dir: rows)
    replies = {"fresh": {"ok": True, "name": "fresh", "unchanged": False},
               "widened": {"ok": False, "consent_required": True, "error": "adds tools"}}
    calls = []
    monkeypatch.setattr(plugins_cmd_update, "dashboard_update_user_plugin",
                        lambda name, **kw: calls.append((name, kw)) or replies[name])
    out = rpc(action="update_all")
    assert [(r["name"], r["status"]) for r in out["results"]] == [("fresh", "updated"), ("widened", "needs_review")]
    assert out["skipped"] == [{"name": "pinned", "reason": "pinned to an exact revision"}]
    assert calls == [("fresh", {"unattended": True}), ("widened", {"unattended": True})]  # no accept_capabilities / force


def _stub_catalogs(monkeypatch, *, shipped, live, checkout_time=0.0):
    """Shipped and published catalogs as ``{name: sha}`` (*live* ``None``: offline). Returns a spy on the live read."""
    from hermes_cli import plugin_catalog

    def rows(pins):
        return [{"name": name, "repo": "https://example.invalid/r", "sha": sha} for name, sha in pins.items()]

    entries = [plugin_catalog.entry_from_mapping(row, "shipped") for row in rows(shipped)]
    monkeypatch.setattr(plugin_catalog, "load_catalog", lambda catalog_dir=None: entries)
    monkeypatch.setattr(plugin_catalog, "in_tree_catalog_time", lambda: checkout_time)
    monkeypatch.setattr(plugin_catalog, "_live_fetch_failed_until", 0.0)
    download = Mock(side_effect=OSError("offline")) if live is None else Mock(
        return_value=json.dumps({"entries": rows(live)}).encode())
    monkeypatch.setattr(plugin_catalog, "_download_live_catalog", download)
    live_read = Mock(wraps=plugin_catalog.load_catalog_live)
    monkeypatch.setattr(plugin_catalog, "load_catalog_live", live_read)
    return live_read


_OLD, _INSTALLED, _NEW = "a" * 40, "b" * 40, "c" * 40


@pytest.mark.parametrize("shipped, live, checkout_newer, named, live_reads", [
    pytest.param(_OLD, {"cat-plug": _INSTALLED}, False, False, 1, id="installed-from-newer-live-catalog"),
    pytest.param(_OLD, {"cat-plug": _NEW}, False, True, 1, id="live-pin-newer-than-install"),
    pytest.param(_OLD, {"other": _NEW}, False, False, 1, id="not-in-live-catalog"),
    pytest.param(_OLD, None, False, False, 1, id="offline-install-newer-than-checkout"),
    pytest.param(_NEW, None, True, True, 1, id="offline-checkout-newer-than-install"),
    pytest.param(_INSTALLED, {"cat-plug": _NEW}, False, False, 0, id="at-shipped-pin-needs-no-live-read"),
])
def test_hermes_update_notice_names_only_plugins_the_next_check_would_move(
        home, tmp_path, monkeypatch, capsys, shipped, live, checkout_newer, named, live_reads):
    """The notice and the re-armed check agree with ``plugins update``: the newer catalog's pin decides,
    and every profile shares one read of the live catalog."""
    from hermes_cli.plugins_auto_update import report_catalog_updates_after_hermes_update

    live_read = _stub_catalogs(monkeypatch, shipped={"cat-plug": shipped}, live=live,
                               checkout_time=time.time() + 3600 if checkout_newer else 0.0)
    markers = []
    for profile_home in (home, tmp_path / "work"):
        (profile_home / "plugins" / "cat-plug").mkdir(parents=True)
        (profile_home / "plugins" / ".install-metadata.json").write_text(json.dumps({
            "cat-plug": {"catalog": {"name": "cat-plug", "sha": _INSTALLED, "pin": _INSTALLED}}}), encoding="utf-8")
        markers.append(profile_home / "plugin-update-checks" / "last-run")
        markers[-1].parent.mkdir()
        markers[-1].write_text("1", encoding="utf-8")

    report_catalog_updates_after_hermes_update(home, [("work", tmp_path / "work")])

    out = capsys.readouterr().out
    assert [f"1 plugin update(s) from the new catalog in {label}: cat-plug" in out
            for label in ("this profile", "work")] == [named, named]
    assert [marker.exists() for marker in markers] == [not named, not named]
    assert live_read.call_count == live_reads


def _held_install_metadata(home):
    """`hermes plugins install cat-plug --ref <older sha>`: pinned, off the catalog pin (empty `pin`), next
    to a catalog install that is simply behind its pin."""
    (home / "plugins" / ".install-metadata.json").write_text(json.dumps({
        "held": {"pinned": True, "revision": "a" * 40,
                 "catalog": {"name": "held", "sha": "a" * 40, "pin": ""}},
        "behind": {"pinned": True, "revision": "a" * 40,
                   "catalog": {"name": "behind", "sha": "a" * 40, "pin": "a" * 40}}}), encoding="utf-8")


def test_auto_apply_leaves_a_catalog_install_held_with_ref_alone(home, caplog):
    """A user who rolled a catalog plugin back with --ref keeps it there: the tick moves only the
    install that is merely behind its pin, and names the held one."""
    from hermes_cli import plugins_cadence as cad

    _held_install_metadata(home)
    applied = []
    rows = [_Row("held", "catalog"), _Row("behind", "catalog")]
    with caplog.at_level("INFO"):
        cad.run_scheduled_check(run_checks_fn=lambda _dir: rows, plugins_dir=home / "plugins",
                                apply_updates_fn=applied.append,
                                config_get=lambda _s, key: True if key == "auto_apply" else 24)
    assert applied == ["behind"]
    assert "held with --ref" in caplog.text


def test_update_all_and_hermes_update_notice_skip_a_held_catalog_install(home, monkeypatch, capsys):
    from hermes_cli import plugins_cmd_update, plugins_updates
    from hermes_cli.plugins_auto_update import report_catalog_updates_after_hermes_update, update_all_unattended

    _held_install_metadata(home)
    monkeypatch.setattr(plugins_updates, "run_checks", lambda _dir: [_Row("held", "catalog"), _Row("behind", "catalog")])
    calls = []
    monkeypatch.setattr(plugins_cmd_update, "dashboard_update_user_plugin",
                        lambda name, **kw: calls.append(name) or {"ok": True, "name": name})
    out = update_all_unattended()
    assert calls == ["behind"]
    assert [s["name"] for s in out["skipped"]] == ["held"] and "--ref" in out["skipped"][0]["reason"]

    pins = {"held": "c" * 40, "behind": "c" * 40}
    _stub_catalogs(monkeypatch, shipped=pins, live=pins)
    report_catalog_updates_after_hermes_update(home, [])
    assert "in this profile: behind\n" in capsys.readouterr().out


def test_widened_pin_is_one_review_line_not_a_traceback(home, caplog):
    """The real tick seam lets a widened catalog pin surface as a pending review naming the command."""
    from hermes_cli import plugins_auto_update, plugins_cadence as cad
    from hermes_cli.plugins_cmd_catalog import RepinConsentRequired

    def widened(name):
        raise RepinConsentRequired(name, "c" * 40, {"tools": ["new_tool"]})

    with caplog.at_level("INFO"):
        cad.run_scheduled_check(run_checks_fn=lambda _dir: [_Row("wide", "catalog")], plugins_dir=home / "plugins",
                                apply_updates_fn=widened,
                                config_get=lambda _s, key: True if key == "auto_apply" else 24)
    lines = [r for r in caplog.records if "wide" in r.getMessage()]
    assert [r.getMessage() for r in lines if "review" in r.getMessage()] == [
        "plugin wide has an update that needs your review: run `hermes plugins update wide`"]
    assert not any(r.exc_info for r in lines)


def test_gateway_tick_seam_raises_the_review_instead_of_exiting(home, monkeypatch):
    """`maybe_run_gateway_check`'s default apply hands the refusal back (cmd_update turned it into
    SystemExit, which the tick logged as a failure with a traceback)."""
    from hermes_cli import plugins_auto_update, plugins_cmd_update
    from hermes_cli.plugins_cmd_catalog import RepinConsentRequired

    (home / "plugins" / "wide").mkdir()
    calls = []

    def update_one(name, target, console, *, interactive, unattended):
        calls.append((name, target.name, interactive, unattended))
        raise RepinConsentRequired(name, "c" * 40, {"tools": ["new_tool"]})

    monkeypatch.setattr(plugins_cmd_update, "update_one", update_one)
    with pytest.raises(RepinConsentRequired):
        plugins_auto_update.apply_unattended("wide")
    assert calls == [("wide", "wide", False, True)]


def test_update_all_runs_updates_at_the_same_time_and_answers_in_order(home, monkeypatch):
    from hermes_cli import plugins_cmd_update, plugins_updates
    from hermes_cli.plugins_auto_update import update_all_unattended

    names = ["first", "second", "third"]
    monkeypatch.setattr(plugins_updates, "run_checks", lambda _dir: [_Row(name, "git") for name in names])
    together = threading.Barrier(len(names), timeout=20)  # breaks unless every update is running at once

    def update(name, **_kw):
        together.wait()
        if name == "second":
            raise RuntimeError("boom")
        return {"ok": True, "name": name}

    monkeypatch.setattr(plugins_cmd_update, "dashboard_update_user_plugin", update)
    results = update_all_unattended()["results"]
    assert [(row["name"], row["status"]) for row in results] == [
        ("first", "updated"), ("second", "failed"), ("third", "updated")]


@pytest.mark.parametrize("conflicting", [None, "beta"])
def test_installs_arriving_together_share_one_rebuild_unless_one_conflicts(home, monkeypatch, conflicting):
    from hermes_cli import default_plugins, plugins_admission, plugins_cmd
    from hermes_cli.plugins_admission import DependencyConflict, enable_queue

    names = ["alpha", "beta", "gamma"]
    published, saved = [], set()

    def publish(enabled, _disabled, **_kw):
        if conflicting in enabled:
            raise DependencyConflict("no solution")
        published.append(enabled - saved)
        saved.update(enabled)

    monkeypatch.setattr(plugins_admission, "_GATHER_SECONDS", 20)
    monkeypatch.setattr(default_plugins, "wait_out_other_pass", lambda *_a, **_kw: None)
    monkeypatch.setattr(plugins_cmd, "_admit_and_save_plugin_sets", publish)
    monkeypatch.setattr("pm.plugins_state.read_home_selection", lambda _home: {"plugins": {"enabled": sorted(saved)}})
    placed, answers = threading.Barrier(len(names), timeout=20), {}

    def install(name):
        with enable_queue().arriving() as arrived:
            placed.wait()
            try:
                answers[name] = plugins_cmd._set_plugin_enabled(name, enable=True, together=arrived)
            except DependencyConflict:
                answers[name] = "conflict"

    threads = [threading.Thread(target=install, args=(name,)) for name in names]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert answers == {name: "conflict" if name == conflicting else True for name in names}
    assert saved == set(names) - {conflicting}
    assert conflicting or published == [set(names)]
