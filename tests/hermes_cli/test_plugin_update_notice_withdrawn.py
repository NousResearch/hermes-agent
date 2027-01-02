"""The auto-apply tick tells the user once that a plugin update needs review; the notice asks them to run
``hermes plugins update <name>``. Once that update lands — a later pass, the CLI, or Desktop — the kept
notice must go with it, or the next turn sends the user back to a command that does nothing."""

from __future__ import annotations

import json
import logging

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


def _install(home, *names, revision="a" * 40):
    """The install records the tick compared; the reporter re-reads them before queueing a review."""
    path = home / "plugins" / ".install-metadata.json"
    rows = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    rows.update({name: {"source": "https://example.invalid/repo", "revision": revision} for name in names})
    path.write_text(json.dumps(rows), encoding="utf-8")


def _set_record(home, name, **record):
    """One install record, as the installer would have written it."""
    path = home / "plugins" / ".install-metadata.json"
    rows = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    rows[name] = {"source": "https://example.invalid/repo", **record}
    path.write_text(json.dumps(rows), encoding="utf-8")


def _queue_review(home, *names, latest="b" * 40):
    """The gateway's own notice path: an auto-apply pass that left each plugin for review."""
    from hermes_cli.plugins_cadence import _report_auto_apply

    _install(home, *names)
    outcomes = [{"name": name, "status": "needs_review", "detail": f"{name} adds tools",
                 "current": "a" * 40, "latest": latest} for name in names]
    _report_auto_apply(outcomes, logging.getLogger("test"), plugins_dir=home / "plugins")


def _claim(home):
    from hermes_cli.left_core_migration.notices import _claim_notices

    return _claim_notices(home)


def _review_lines(home, *names):
    return [n for n in _claim(home)
            if any(n.startswith(f"Plugin update for {name} needs your review;") for name in names)]


@pytest.mark.parametrize("moved", [True, False])
def test_update_one_withdraws_only_this_plugins_review_notice(home, monkeypatch, moved):
    """`hermes plugins update <name>` (and the gateway tick that shares update_one) clears the kept
    review it just walked — moved or already at the target — while another plugin's review stays kept."""
    from hermes_cli import plugins_cmd_update

    _queue_review(home, "wide", "wide-extra")
    target = home / "plugins" / "wide"
    target.mkdir()
    monkeypatch.setattr(plugins_cmd_update, "_update_one_locked", lambda *a, **kw: moved)

    assert plugins_cmd_update.update_one("wide", target, console=None) is moved

    kept = _claim(home)
    assert not [n for n in kept if n.startswith("Plugin update for wide ")]
    assert [n for n in kept if n.startswith("Plugin update for wide-extra ")]


def test_second_auto_update_pass_withdraws_the_notice_its_apply_made_stale(home, monkeypatch):
    """A later gateway pass applies the plugin the earlier pass left for review (or finds it already
    at the pin): the review notice is withdrawn, the pass's own update line is kept."""
    from hermes_cli import plugins_cadence, plugins_cmd_update

    _queue_review(home, "wide")
    target = home / "plugins" / "wide"
    target.mkdir()
    monkeypatch.setattr(plugins_cmd_update, "_update_one_locked", lambda *a, **kw: True)

    plugins_cadence.run_scheduled_check(
        run_checks_fn=lambda _dir: [_Row("wide", "catalog")], plugins_dir=home / "plugins",
        apply_updates_fn=lambda name: plugins_cmd_update.update_one(name, target, console=None),
        config_get=lambda _s, key: True if key == "auto_apply" else 24)

    kept = _claim(home)
    assert not [n for n in kept if n.startswith("Plugin update for wide ")]
    assert any("Plugins updated automatically" in n and "wide" in n for n in kept)


def test_desktop_update_withdraws_the_review_notice(home, monkeypatch):
    """Desktop's Update click goes through dashboard_update_user_plugin: a successful (or unchanged)
    update withdraws the same kept review."""
    from hermes_cli import plugins_cmd, plugins_cmd_update

    _queue_review(home, "wide")
    target = home / "plugins" / "wide"
    target.mkdir()
    monkeypatch.setattr(plugins_cmd, "_user_installed_plugin_dir", lambda _name: target)
    monkeypatch.setattr(plugins_cmd_update, "_dashboard_update_locked",
                        lambda *a, **kw: {"ok": True, "name": "wide", "unchanged": True})

    assert plugins_cmd_update.dashboard_update_user_plugin("wide")["ok"] is True
    assert not _review_lines(home, "wide")


def test_refused_update_keeps_the_review_notice(home, monkeypatch):
    """Nothing changed: the user still has to walk the review, so its notice stays."""
    from hermes_cli import plugins_cmd, plugins_cmd_update

    _queue_review(home, "wide")
    target = home / "plugins" / "wide"
    target.mkdir()
    monkeypatch.setattr(plugins_cmd, "_user_installed_plugin_dir", lambda _name: target)
    monkeypatch.setattr(plugins_cmd_update, "_dashboard_update_locked",
                        lambda *a, **kw: {"ok": False, "consent_required": True, "name": "wide",
                                          "error": "adds tools"})

    assert plugins_cmd_update.dashboard_update_user_plugin("wide")["consent_required"] is True
    assert _review_lines(home, "wide")


def test_a_review_notice_is_not_requeued_after_an_overlapping_update_of_that_plugin(home):
    """While the batch updated plugin b, another surface applied plugin a's review. Re-reading the installs
    before queueing keeps a's now-stale review notice out of the next turn."""
    from hermes_cli import plugins_cadence
    from hermes_cli.plugins_cmd_catalog import RepinConsentRequired

    _install(home, "a", "b")

    def apply(name):
        if name == "a":
            raise RepinConsentRequired(name, "b" * 40, {"tools": ["new_tool"]})
        _install(home, "a", revision="b" * 40)  # the overlapping update of a lands mid-batch
        return True

    plugins_cadence.run_scheduled_check(
        run_checks_fn=lambda _dir: [_Row("a", "catalog"), _Row("b", "git")], plugins_dir=home / "plugins",
        apply_updates_fn=apply, config_get=lambda _s, key: True if key == "auto_apply" else 24)

    kept = _claim(home)
    assert not [n for n in kept if n.startswith("Plugin update for a ")]
    assert any("Plugins updated automatically" in n and "b" in n for n in kept)


def test_a_semantic_version_feed_review_notice_is_still_queued(home):
    """A feed reports semver, not a git SHA: comparing that against the install record's revision dropped the
    notice. The re-check compares the install record before and after the pass instead."""
    from hermes_cli import plugins_cadence
    from hermes_cli.plugins_cmd_catalog import RepinConsentRequired

    _install(home, "feed")

    def apply(name):
        raise RepinConsentRequired(name, "", {"python_dependencies": ["newdep"]})

    rows = [_Row("feed", "git")]
    rows[0].current, rows[0].latest = "1.0.0", "1.1.0"
    plugins_cadence.run_scheduled_check(
        run_checks_fn=lambda _dir: rows, plugins_dir=home / "plugins",
        apply_updates_fn=apply, config_get=lambda _s, key: True if key == "auto_apply" else 24)

    assert _review_lines(home, "feed")


def test_invalid_utf8_notice_file_is_left_untouched(home):
    """A corrupt notices file must not crash the post-update path (or break clear_update_notices)."""
    from hermes_cli import plugins_cadence
    from hermes_cli.left_core_migration.notices import _notice_file

    path = _notice_file(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = b'"\xff\xfe not utf-8"\n'
    path.write_bytes(raw)

    plugins_cadence.clear_update_notices("wide")  # never raises
    assert path.read_bytes() == raw


def test_a_catch_all_predicate_leaves_non_string_json_lines_untouched(home):
    """Only JSON strings are notices: an object, number or list line is not coerced and not withdrawn."""
    from hermes_cli.left_core_migration.notices import _notice_file, withdraw_kept_notices

    path = _notice_file(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    foreign = ['{"name": "wide"}', "42", '["wide"]']
    notice = ('"Plugin update for wide needs your review; nothing was changed. '
              'Run `hermes plugins update wide` in a terminal. (adds tools)"')
    path.write_text("\n".join([*foreign, notice]) + "\n", encoding="utf-8")

    assert withdraw_kept_notices(lambda _message: True, home=home) == 1
    assert path.read_text(encoding="utf-8").splitlines() == foreign


def test_removing_a_plugin_withdraws_its_review_notice(home):
    """Uninstall: the review's `hermes plugins update <name>` would fail, so the notice goes."""
    from hermes_cli import plugins_cmd

    target = home / "plugins" / "wide"
    target.mkdir()
    (target / "plugin.yaml").write_text("name: wide\nversion: '1.0'\n", encoding="utf-8")
    (target / "__init__.py").write_text("def register(ctx):\n    pass\n", encoding="utf-8")
    _queue_review(home, "wide", "other")

    assert plugins_cmd.dashboard_remove_user_plugin("wide")["ok"] is True
    kept = _claim(home)
    assert not [n for n in kept if n.startswith("Plugin update for wide ")]
    assert [n for n in kept if n.startswith("Plugin update for other ")]


def test_removing_a_symlink_alias_keeps_the_sibling_plugins_review_notice(home):
    """`plugins/alias -> plugins/victim` unlinks only the alias (a caller may hand the resolved target):
    victim is still installed, so its pending review notice must stay queued."""
    from hermes_cli.plugins_cmd_remove import _remove_user_plugin

    victim = home / "plugins" / "victim"
    victim.mkdir()
    (victim / "plugin.yaml").write_text("name: victim\nversion: '1.0'\n", encoding="utf-8")
    (victim / "__init__.py").write_text("def register(ctx):\n    pass\n", encoding="utf-8")
    (home / "plugins" / "alias").symlink_to(victim, target_is_directory=True)
    _queue_review(home, "victim")

    assert _remove_user_plugin(home / "plugins", "alias", victim)["ok"] is True
    assert not (home / "plugins" / "alias").is_symlink() and victim.is_dir()
    assert _review_lines(home, "victim")


def test_forgetting_a_missing_plugin_withdraws_its_review_notice(home):
    """The tree is already gone and the record is forgotten: its review notice cannot be walked either."""
    from hermes_cli import plugins_cmd

    _install(home, "wide")
    (home / "config.yaml").write_text("plugins:\n  enabled: [wide]\n", encoding="utf-8")
    _queue_review(home, "wide")

    assert plugins_cmd.dashboard_remove_user_plugin("wide")["ok"] is True
    assert not _review_lines(home, "wide")


@pytest.mark.parametrize("entry_sha,record,ref,settled", [
    # A forced reinstall at the reviewed catalog pin settles the update the tick left for review.
    ("b" * 40, {"pinned": False, "revision": "b" * 40,
                "catalog": {"name": "wide", "sha": "b" * 40, "pin": "b" * 40}}, None, True),
    # An off-pin --ref hold is the user's own choice: its notice stays.
    ("b" * 40, {"pinned": True, "revision": "c" * 40,
                "catalog": {"name": "wide", "sha": "c" * 40, "pin": ""}}, "c" * 40, False),
    # An unpinned replacement of a custom source settles it too.
    (None, {"pinned": False, "revision": "d" * 40}, None, True),
])
def test_a_forced_reinstall_settles_the_notice_only_when_the_update_is_moot(home, monkeypatch,
                                                                          entry_sha, record, ref, settled):
    """Desktop/dashboard install --force replaces the tree: an update kept for review is moot at the
    reviewed pin or for an unpinned replacement, but an off-pin --ref hold keeps its notice."""
    from hermes_cli import plugins_cmd_install

    class Entry:
        name, sha, known_issues = "wide", entry_sha, ()

    target = home / "plugins" / "wide"
    _queue_review(home, "wide")

    def place(_entry, _identifier, **_kwargs):
        target.mkdir(parents=True, exist_ok=True)
        (target / "plugin.yaml").write_text("name: wide\nversion: '1.0'\n", encoding="utf-8")
        return target, {"name": "wide"}, "wide"

    monkeypatch.setattr(plugins_cmd_install, "_place_tree", place)
    monkeypatch.setattr(plugins_cmd_install, "_resolve_source",
                        lambda *_: (Entry() if entry_sha else None, "https://example.invalid/repo", [], None))
    _set_record(home, "wide", **record)

    result = plugins_cmd_install.dashboard_install_plugin(
        "https://example.invalid/repo", force=True, enable=False, catalog_name="wide", ref=ref)

    assert result["ok"] is True
    assert bool(_review_lines(home, "wide")) is not settled


def test_cmd_update_all_clears_already_current_notices_even_with_nothing_to_apply(home, monkeypatch):
    """`hermes plugins update` with no name and nothing movable still settles a review whose plugin is
    already at its target; a held (--ref) and an unrelated plugin keep theirs."""
    from hermes_cli import plugins_cmd_update_all, plugins_updates

    _queue_review(home, "current", "held", "unrelated")
    _set_record(home, "held", pinned=True, revision="a" * 40,
                catalog={"name": "held", "sha": "a" * 40, "pin": ""})
    monkeypatch.setattr(plugins_updates, "run_checks",
                        lambda _dir, **_kw: [_Row("current", "catalog", update_available=False),
                                             _Row("held", "catalog")])

    plugins_cmd_update_all.cmd_update_all(yes=True)

    kept = _claim(home)
    assert not [n for n in kept if n.startswith("Plugin update for current ")]
    assert [n for n in kept if n.startswith("Plugin update for held ")]
    assert [n for n in kept if n.startswith("Plugin update for unrelated ")]


def test_update_all_unattended_clears_already_current_notices(home, monkeypatch):
    """The Desktop/`/plugins update` batch settles the same already-current rows; held and unrelated
    notices stay untouched."""
    from hermes_cli import plugins_auto_update, plugins_updates

    _queue_review(home, "current", "held", "unrelated")
    _set_record(home, "held", pinned=True, revision="a" * 40,
                catalog={"name": "held", "sha": "a" * 40, "pin": ""})
    monkeypatch.setattr(plugins_updates, "run_checks",
                        lambda _dir, **_kw: [_Row("current", "catalog", update_available=False),
                                             _Row("held", "catalog")])

    out = plugins_auto_update.update_all_unattended()

    assert out["current"] == 1
    kept = _claim(home)
    assert not [n for n in kept if n.startswith("Plugin update for current ")]
    assert [n for n in kept if n.startswith("Plugin update for held ")]
    assert [n for n in kept if n.startswith("Plugin update for unrelated ")]


def test_a_reinstall_can_report_the_same_unseen_review_again(home):
    """A reinstall withdraws the queued notice; its told-once row must go too, or the same review at the same
    target can never be reported again."""
    from hermes_cli import plugins_cadence

    _queue_review(home, "wide")
    plugins_cadence.clear_update_notices("wide")

    _queue_review(home, "wide")
    assert _review_lines(home, "wide")


def test_a_failure_after_publication_still_reports_its_retry(home):
    """The apply published the new revision, then housekeeping failed: the retry notice must survive the
    revision change the pre-check snapshot no longer matches."""
    from hermes_cli import plugins_cadence
    from hermes_cli.plugins_cmd import PluginOperationError

    _install(home, "half")

    def apply(name):
        _install(home, name, revision="b" * 40)  # published, then failed
        raise PluginOperationError("housekeeping failed")

    plugins_cadence.run_scheduled_check(
        run_checks_fn=lambda _dir: [_Row("half", "git")], plugins_dir=home / "plugins",
        apply_updates_fn=apply, config_get=lambda _s, key: True if key == "auto_apply" else 24)

    kept = _claim(home)
    assert [n for n in kept if n.startswith("Plugin update for half could not be applied")]


def test_a_failure_notice_is_dropped_once_another_surface_updates_after_it():
    """The failure line is only suppressed when the plugin moved past the revision the failed apply left."""
    from hermes_cli.plugins_cadence import _review_still_applies

    outcome = {"name": "half", "status": "failed", "failed_revision": "b" * 40}
    assert _review_still_applies(outcome, {"half": {"revision": "b" * 40}}, {}) is True
    assert _review_still_applies(outcome, {"half": {"revision": "c" * 40}}, {}) is False
    assert _review_still_applies(outcome, {}, {}) is False


def test_withdrawal_preserves_foreign_line_endings(home):
    """A carried line keeps its CRLF, and a last line without a newline stays without one."""
    import json as _json

    from hermes_cli.left_core_migration.notices import _notice_file, withdraw_kept_notices

    path = _notice_file(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    notice = _json.dumps("Plugin update for wide needs your review; nothing was changed. "
                         "Run `hermes plugins update wide` in a terminal. (adds tools)")
    path.write_bytes(f"{notice}\r\nnot from hermes\r\nlast line without newline".encode())

    assert withdraw_kept_notices(lambda _message: True, home=home) == 1
    assert path.read_bytes() == b"not from hermes\r\nlast line without newline"


def test_a_non_utf8_foreign_line_does_not_block_withdrawal(home):
    """One line from outside Hermes that is not UTF-8 stays byte for byte; the valid notice next to it is
    still withdrawn."""
    import json as _json

    from hermes_cli.left_core_migration.notices import _notice_file, withdraw_kept_notices

    path = _notice_file(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    notice = _json.dumps("Plugin update for wide needs your review; nothing was changed. "
                         "Run `hermes plugins update wide` in a terminal. (adds tools)")
    foreign = b"\xff\xfe not utf-8\r\n"
    path.write_bytes(notice.encode() + b"\n" + foreign)

    assert withdraw_kept_notices(lambda _message: True, home=home) == 1
    assert path.read_bytes() == foreign


def test_withdraw_removes_an_emptied_file_and_keeps_foreign_lines(home):
    """Only the selected notice goes: a file whose notices were all withdrawn is removed (the next
    turn has nothing to claim), and a line from outside Hermes stays byte for byte."""
    from hermes_cli import plugins_cadence
    from hermes_cli.left_core_migration.notices import _notice_file

    path = _notice_file(home)
    _queue_review(home, "wide")
    plugins_cadence.clear_update_notices("wide")
    assert not path.exists()

    _queue_review(home, "wide", latest="c" * 40)
    path.write_text(path.read_text(encoding="utf-8") + "not from hermes\n", encoding="utf-8")
    plugins_cadence.clear_update_notices("wide")
    assert path.read_text(encoding="utf-8") == "not from hermes\n"
    plugins_cadence.clear_update_notices("wide")  # nothing selected: no rewrite
    assert path.read_text(encoding="utf-8") == "not from hermes\n"

    path.unlink()
    plugins_cadence.clear_update_notices("wide")  # no file: no error, none created
    assert not path.exists()
