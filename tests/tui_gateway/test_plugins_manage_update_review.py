"""``plugins.manage list`` says why an available update has not landed, from local files only, and stops saying
it as soon as the install or its target is no longer the one that was refused."""

from __future__ import annotations

import json

import pytest

OLD, NEW, NEWER = "a" * 40, "b" * 40, "c" * 40
GIT = {"source": "https://example.invalid/tern.git", "revision": OLD, "pinned": False}


@pytest.fixture
def home(tmp_path, monkeypatch):
    from hermes_cli import plugin_catalog

    home = tmp_path / "hermes-home"
    plugin = home / "plugins" / "tern"
    plugin.mkdir(parents=True)
    # The manifest name differs from the folder the records are keyed by.
    (plugin / "plugin.yaml").write_text("name: Tern Tools\nversion: 1.0.0\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(plugin_catalog, "load_catalog_live", list)
    _install(home, GIT)
    return home


def _install(home, record):
    (home / "plugins" / ".install-metadata.json").write_text(
        json.dumps({"tern": record} if record else {}), encoding="utf-8")


def _pin_catalog(monkeypatch, sha):
    from hermes_cli import plugins_cmd_catalog
    monkeypatch.setattr(plugins_cmd_catalog, "catalog_rows_maps", lambda: ({"tern": sha}, {}, {}, set()))


def _tick(home, refuse=None, *, auto_apply=True, latest=NEW, klass="git", min_hermes=None):
    from hermes_cli import plugins_cadence as cad
    from hermes_cli.plugins_updates import CheckResult

    def apply(_name):
        raise refuse

    (home / cad._MARKERS_DIR / "last-run").unlink(missing_ok=True)
    row = CheckResult(name="tern", klass=klass, current=OLD, latest=latest, update_available=True,
                      min_hermes=min_hermes)
    cad.run_scheduled_check(run_checks_fn=lambda _dir: [row], plugins_dir=home / "plugins", apply_updates_fn=apply,
                            config_get=lambda _s, key: auto_apply if key == "auto_apply" else 24)


def _review():
    from tui_gateway import server
    rows = server.handle_request(
        {"id": "1", "method": "plugins.manage", "params": {"action": "list"}})["result"]["plugins"]
    row = next(r for r in rows if r["name"] == "Tern Tools")
    return row.get("update_review_status"), row.get("update_review_detail")


def _widened():
    from hermes_cli.plugins_cmd_catalog import RepinConsentRequired
    return RepinConsentRequired("tern", NEW, {"tools": ["new_tool"]})


@pytest.mark.parametrize("change", [
    {"revision": NEW},                                      # updated from a terminal or the app
    {"source": "https://example.invalid/fork.git"},         # reinstalled from elsewhere
    {"pinned": True},                                       # held with --ref
])
def test_a_refused_git_update_needs_review_until_the_install_changes(home, change):
    _tick(home, _widened())
    status, detail = _review()
    assert status == "needs_review" and "new_tool" in detail

    _install(home, {**GIT, **change})
    assert _review() == (None, None)


def test_the_review_does_not_depend_on_the_notice_and_survives_a_manual_check(home, monkeypatch):
    """A chat turn may have drained the one-time notice, and "Check for updates" rewrites the check results."""
    from hermes_cli import plugins_updates

    _tick(home, _widened())
    (home / "plugin-update-checks" / "auto-apply.json").unlink()
    row = plugins_updates.CheckResult(name="tern", klass="git", current=OLD, latest=NEW, update_available=True)
    monkeypatch.setattr(plugins_updates, "run_checks", lambda _dir, **_kw: [row])
    from tui_gateway import server
    server.handle_request({"id": "1", "method": "plugins.manage", "params": {"action": "check"}})
    assert _review()[0] == "needs_review"

    row.latest = NEWER  # nothing has refused the newer commit yet
    server.handle_request({"id": "1", "method": "plugins.manage", "params": {"action": "check"}})
    assert _review() == ("available", None)


def test_an_update_nothing_refused_is_available_not_a_review(home):
    _tick(home, _widened(), auto_apply=False)
    assert _review() == ("available", None)


def test_turning_automatic_updates_off_drops_what_they_refused(home, monkeypatch):
    from hermes_cli import plugins_manifest
    from hermes_cli.plugins_auto_update import set_auto_update

    monkeypatch.setattr(plugins_manifest, "running_hermes_version", lambda: "1.0.0")
    _tick(home, _widened())
    assert _review()[0] == "needs_review"
    set_auto_update(False)
    assert _review() == ("available", None)
    _tick(home, auto_apply=False)
    assert _review() == ("available", None)
    # What no automatic pass decided still holds.
    _tick(home, auto_apply=False, min_hermes=">=2.0.0")
    assert _review()[0] == "needs_hermes"


def test_a_failure_is_not_called_a_review(home):
    from hermes_cli.plugins_cmd import PluginOperationError

    _tick(home, PluginOperationError("clone failed"))
    assert _review() == ("failed", "clone failed")


def test_waiting_for_a_newer_hermes_ends_when_hermes_is_updated(home, monkeypatch):
    """Answered for the running Hermes on every listing, with auto-apply off too."""
    from hermes_cli import plugins_manifest

    monkeypatch.setattr(plugins_manifest, "running_hermes_version", lambda: "1.0.0")
    _tick(home, _widened(), auto_apply=False, min_hermes=">=2.0.0")
    assert _review() == ("needs_hermes", "needs Hermes >=2.0.0; this is 1.0.0")
    monkeypatch.setattr(plugins_manifest, "running_hermes_version", lambda: "2.0.0")
    assert _review() == ("available", None)


def test_a_catalog_review_follows_the_catalog_pin_and_a_ref_hold(home, monkeypatch):
    block = {"name": "tern", "repo": GIT["source"], "sha": OLD, "pin": OLD, "tier": "community"}
    record = {**GIT, "pinned": True, "catalog": block}
    _install(home, record)
    _pin_catalog(monkeypatch, NEW)
    _tick(home, _widened(), klass="catalog")
    assert _review()[0] == "needs_review"

    # `install tern --ref <the same commit>`: same fingerprint, but now the user's own choice.
    _install(home, {**record, "catalog": {**block, "pin": ""}})
    assert _review()[0] == "held"

    _install(home, record)
    _pin_catalog(monkeypatch, NEWER)
    assert _review() == ("available", None)
    _pin_catalog(monkeypatch, OLD)
    assert _review() == (None, None)


def test_a_newer_catalog_pin_is_judged_by_its_own_hermes_requirement_before_the_next_check(home, monkeypatch):
    from hermes_cli import plugin_catalog, plugins_cmd_catalog, plugins_manifest

    entry = plugin_catalog.PluginCatalogEntry(name="tern", repo=GIT["source"], sha=NEW, description="d", maintainer="t")
    monkeypatch.setattr(plugins_manifest, "running_hermes_version", lambda: "1.0.0")
    monkeypatch.setattr(plugins_cmd_catalog, "load_catalog_live", lambda: [entry])
    _install(home, {**GIT, "pinned": True, "catalog": {
        "name": "tern", "repo": GIT["source"], "sha": OLD, "pin": OLD, "tier": "community"}})
    _tick(home, _widened(), klass="catalog")
    assert _review()[0] == "needs_review"

    entry.sha, entry.requires_hermes = NEWER, ">=2.0.0"
    assert _review() == ("needs_hermes", "needs Hermes >=2.0.0; this is 1.0.0")
    entry.requires_hermes = ">=1.0.0"
    assert _review() == ("available", None)


@pytest.mark.parametrize("content", ["{not json", "[]", '{"tern": 3}'])
def test_a_damaged_record_never_breaks_the_listing(home, content):
    _tick(home, _widened())
    (home / "plugin-update-checks" / "outcomes.json").write_text(content, encoding="utf-8")
    assert _review() == ("available", None)


@pytest.mark.parametrize("bad", [{"name": []}, {"name": {}}, {"name": None}, 3])
def test_a_damaged_check_row_is_skipped_and_the_rest_still_count(home, bad):
    _tick(home, _widened())
    results = home / "plugin-update-checks" / "results.json"
    rows = json.loads(results.read_text(encoding="utf-8"))
    damaged = {"class": "git", "update_available": True, "latest": NEW, **bad} if isinstance(bad, dict) else bad
    results.write_text(json.dumps([damaged, *rows]), encoding="utf-8")
    assert _review()[0] == "needs_review"
