"""Former names of catalog entries (``aliases``): one lookup finds a renamed entry by the name an install record, a
link or a user still has, in the live, the saved and the shipped catalog. The end-to-end update is in
``test_plugins_cmd_catalog.py``."""

from __future__ import annotations

import json
import os
import textwrap
import time
from pathlib import Path

import pytest

import hermes_yaml as yaml
from hermes_cli import plugin_catalog as pc
from hermes_cli import plugins_cmd
from hermes_constants import get_hermes_home

OLD_SHA, NEW_SHA = "a" * 40, "b" * 40
OFFICIAL = "https://github.com/NousResearch/hermes-official-plugins"


def _row(name, *aliases, sha=NEW_SHA, **over):
    row = {"name": name, "repo": OFFICIAL, "sha": sha, "description": f"{name} does things.", "maintainer": "Nous",
           "tier": "official", **over}
    return {**row, "aliases": list(aliases)} if aliases else row


def _alias_row(alias, name, **over):
    return {**_row(alias, **over), "alias_of": name, "default": False, "onboarding": False}


def _in_tree(root: Path, *rows) -> None:
    root.mkdir(exist_ok=True)
    for row in rows:
        (root / f"{row['name']}.yaml").write_text(yaml.safe_dump(row), encoding="utf-8")


@pytest.fixture
def catalogs(tmp_path, monkeypatch):
    """``(ship, publish)``: write the checkout's catalog, and the saved copy of the published one. No network."""
    root = tmp_path / "plugin-catalog"
    root.mkdir()
    monkeypatch.setattr(pc, "get_catalog_dir", lambda: root)
    monkeypatch.setattr(pc, "in_tree_catalog_time", lambda: None)

    def no_connection(_httpx):
        raise AssertionError("a connection was opened")
    monkeypatch.setattr(pc, "_download_live_catalog", no_connection)
    monkeypatch.setattr(pc, "_live_fetch_failed_until", 0.0)

    def publish(*rows, age_hours=0.0, **document):
        cache = pc._live_cache_path()
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({"entries": list(rows), "removed": [], **document}), encoding="utf-8")
        then = time.time() - age_hours * 3600
        os.utime(cache, (then, then))
    return (lambda *rows: _in_tree(root, *rows)), publish


def _install(folder: str, catalog_name: str, repo: str = OFFICIAL, manifest: str = "") -> Path:
    tree = get_hermes_home() / "plugins" / folder
    tree.mkdir(parents=True)
    (tree / "plugin.yaml").write_text(manifest or f"name: {folder}\nversion: 1.0.0\n", encoding="utf-8")
    (tree / "__init__.py").write_text("def register(ctx):\n    pass\n", encoding="utf-8")
    records = tree.parent / ".install-metadata.json"
    rows = json.loads(records.read_text(encoding="utf-8")) if records.exists() else {}
    rows[folder] = {"source": repo, "revision": OLD_SHA, "pinned": True,
                    "catalog": {"name": catalog_name, "repo": repo, "tier": "official", "pin": OLD_SHA, "sha": OLD_SHA}}
    records.write_text(json.dumps(rows), encoding="utf-8")
    return tree


def _entry(name, *aliases, **over):
    return pc.entry_from_mapping(_row(name, *aliases, **over), name)


# ── the lookup ───────────────────────────────────────────────────────────────

def test_an_exact_name_wins_and_a_former_name_needs_a_single_owner():
    entries = [_entry("new", "old", "older"), _entry("a", "both"), _entry("b", "both"), _entry("c", "real"), _entry("real")]
    found = {name: getattr(pc.entry_by_name(entries, name), "name", None)
             for name in ("new", "old", "older", "both", "real", "never")}
    assert found == {"new": "new", "old": "new", "older": "new", "both": None, "real": "real", "never": None}


def test_a_typed_name_tries_the_entry_then_its_former_names_then_the_name_from_core(monkeypatch):
    def typed(*entries):
        monkeypatch.setattr(pc, "load_catalog_live", lambda: list(entries))
        return pc.find_catalog_entry_for_user("google_meet").name
    core, renamed, exact = _entry("google-meet"), _entry("meet", "google_meet"), _entry("google_meet")
    assert typed(core) == "google-meet" and typed(core, renamed) == "meet" and typed(core, renamed, exact) == "google_meet"
    # The plugin a core name points to may itself have been renamed.
    assert typed(_entry("meet", "google-meet")) == "meet"


def test_a_malformed_alias_is_dropped_and_the_entry_stays(caplog):
    entry = pc.entry_from_mapping(_row("new", "ok", "Not Valid", "new", "line\n", 7), "new.yaml")
    assert entry.aliases == ("ok",) and "Not Valid" in caplog.text
    assert pc.entry_from_mapping({**_row("new"), "aliases": "old"}, "new.yaml").aliases == ()


def test_the_warning_for_an_alias_that_is_not_text_quotes_the_file(catalogs, caplog):
    path = pc.get_catalog_dir() / "new.yaml"
    path.write_text(yaml.safe_dump(_row("new")) + "aliases: [on, 001, old]\n", encoding="utf-8")
    assert pc.load_catalog()[0].aliases == ("old",)
    assert 'Put it in quotes: "on"' in caplog.text and 'Put it in quotes: "001"' in caplog.text


def test_search_finds_a_renamed_entry_by_the_name_it_had():
    entries = [_entry("memory-wiki", "hermes-memory-wiki"), _entry("other")]
    assert [e.name for e in pc.filter_entries(entries, "hermes-mem")] == ["memory-wiki"]


# ── live and shipped catalog ─────────────────────────────────────────────────

def test_the_rows_published_for_older_releases_are_not_entries(catalogs):
    _ship, publish = catalogs
    publish(_alias_row("old", "new"), _row("new", "old"), _row("plain"))
    assert [e.name for e in pc.load_catalog_live()] == ["new", "plain"]
    assert pc.get_live_catalog_entry("old").name == "new"


def test_a_record_finds_its_entry_when_only_one_catalog_knows_the_rename(catalogs, monkeypatch):
    """The newer catalog supplies the pin, as for an entry both call by one name."""
    ship, publish = catalogs
    ship(_row("new", "old", sha=NEW_SHA))
    publish(_row("old", sha=OLD_SHA), generated_at="2026-01-01T00:00:00+00:00")
    pins = []
    for tree_time in (0.0, time.time()):  # the checkout is older, then newer than the published document
        monkeypatch.setattr(pc, "in_tree_catalog_time", lambda now=tree_time: now)
        found = {pc.get_live_catalog_entry(name).sha for name in ("old", "new")}
        assert len(found) == 1
        pins += found
    assert pins == [OLD_SHA, NEW_SHA]


def test_a_newer_shipped_pin_does_not_lose_a_published_former_name(catalogs, monkeypatch):
    ship, publish = catalogs
    ship(_row("accent-picker", sha=NEW_SHA))
    publish(_row("accent-picker", "accent-old", sha=OLD_SHA), generated_at="2026-01-01T00:00:00+00:00")
    monkeypatch.setattr(pc, "in_tree_catalog_time", time.time)
    entry = pc.get_live_catalog_entry("accent-old")
    assert (entry.name, entry.sha) == ("accent-picker", NEW_SHA)


def test_a_former_default_entry_does_not_become_a_default_again_under_its_new_name(catalogs):
    ship, publish = catalogs
    ship(_row("old", default=True))
    publish(_row("new", "old"))  # same pin, and the published row says nothing about ``default``
    assert [(e.name, e.default) for e in pc.load_catalog_live()] == [("new", False)]


# ── commands: an install found by another name of its entry, offline ─────────

@pytest.mark.parametrize("age_hours", [7, 30, 24 * 400])
def test_a_command_finds_the_install_through_the_saved_catalog_at_any_age(catalogs, age_hours):
    ship, publish = catalogs
    tree = _install("memory-wiki", "memory-wiki", manifest="name: wiki-manifest\n")
    ship(_row("hermes-memory-wiki"))  # released before the rename
    publish(_row("memory-wiki", "hermes-memory-wiki"), age_hours=age_hours)
    assert plugins_cmd._find_plugin_entry("hermes-memory-wiki")[4] == tree
    assert plugins_cmd._find_plugin_entry("no-such-name") is None


def test_a_command_reads_the_saved_rows_before_the_shipped_catalog_replaces_them(catalogs, monkeypatch):
    ship, publish = catalogs
    tree = _install("accent", "accent-picker")
    ship(_row("accent-picker", sha=NEW_SHA))
    publish(_row("accent-picker", "accent-old", sha=OLD_SHA), age_hours=7, generated_at="2026-01-01T00:00:00+00:00")
    monkeypatch.setattr(pc, "in_tree_catalog_time", time.time)
    assert plugins_cmd._find_plugin_entry("accent-old")[4] == tree


def test_a_former_name_moved_to_the_right_entry_finds_its_install_beside_an_older_shipped_catalog(catalogs):
    """The shipped catalog still lists the name on the wrong entry; the two lists together would claim it twice."""
    ship, publish = catalogs
    tree = _install("tree", "right")
    ship(_row("wrong", "old"), _row("right"))
    publish(_row("wrong"), _row("right", "old"), age_hours=7)
    assert plugins_cmd._catalog_installed_dir("old") == tree


def test_a_lookup_parses_only_the_shipped_entries_that_can_answer_it(catalogs, monkeypatch):
    ship, publish = catalogs
    ship(_row("bystander"), _row("asked"), _row("new", "old"))
    odd = {"quoted": '"quoted"', "noted": "noted  # why", "7": "007", "tagged": "!!str tagged"}
    for name, written in odd.items():
        text = yaml.safe_dump({key: value for key, value in _row(name).items() if key != "name"})
        (pc.get_catalog_dir() / f"odd-{name}.yaml").write_text(f"name: {written}\n{text}", encoding="utf-8")
    parsed, read = [], pc._read_yaml
    monkeypatch.setattr(pc, "_read_yaml", lambda path: parsed.append(path.stem) or read(path))
    names = {"asked", "old", *odd}
    tree = pc.offline_catalogs(names)[1]
    assert "bystander" not in parsed
    publish(_row("bystander"), _row("new", "old"))
    assert [entry.name for entry in pc.offline_catalogs({"old"})[0]] == ["new"]
    everything = pc.load_catalog()
    for name in names:
        assert pc.entry_by_name(tree, name) == pc.entry_by_name(everything, name) is not None


@pytest.mark.parametrize("head, asked", [
    ('capabilities: {provides_tools: [t],\nname: inner\n}\nname: outer\n', "outer"),
    ('name: outer\n"\\x61liases": [was-outer]\n', "was-outer"),
    ('title: "one\nname: inner\n two"\nname: outer\n', "outer"),
    ('title: "one\nname: inner\n two"\nversion: "1"\u2028name: outer\n', "outer"),
    (' name: outer\n title: "one\nname: inner\n two"\n', "outer"),
], ids=["name-in-a-mapping", "escaped-key", "name-in-a-text", "unicode-line-break", "indented-file"])
def test_a_lookup_finds_an_entry_whose_text_only_the_yaml_parser_reads_right(catalogs, head, asked):
    rest = yaml.safe_dump({key: value for key, value in _row("outer").items() if key != "name"})
    text = head + (textwrap.indent(rest, " ") if head.startswith(" ") else rest)
    (pc.get_catalog_dir() / "outer.yaml").write_text(text, encoding="utf-8")
    found = pc.entry_by_name(pc.offline_catalogs({asked})[1], asked)
    assert found == pc.entry_by_name(pc.load_catalog(), asked) is not None


def test_without_a_saved_catalog_the_shipped_one_answers_or_the_message_names_the_list(catalogs):
    ship, _publish = catalogs
    tree = _install("wiki", "memory-wiki")
    ship(_row("hermes-memory-wiki"))
    assert plugins_cmd._find_plugin_entry("hermes-memory-wiki") is None
    assert "hermes plugins list" in plugins_cmd._unknown_plugin_message("hermes-memory-wiki").plain
    ship(_row("memory-wiki", "hermes-memory-wiki"))
    # That catalog still has the entry called by the old name, which now means that one.
    assert plugins_cmd._find_plugin_entry("hermes-memory-wiki") is None
    (pc.get_catalog_dir() / "hermes-memory-wiki.yaml").unlink()
    assert plugins_cmd._find_plugin_entry("hermes-memory-wiki")[4] == tree


def test_the_recorded_name_wins_and_two_installs_of_one_entry_are_no_answer(catalogs):
    ship, _publish = catalogs
    ship(_row("new", "old", "older"))
    old, new = _install("tree-a", "old"), _install("tree-b", "new")
    assert plugins_cmd._catalog_installed_dirs(["old", "new", "older", "gone"]) == {"old": old, "new": new}


def test_a_former_name_that_is_also_a_recorded_entry_joins_only_that_entry(catalogs):
    """The recorded names are looked up too: unread, the entry ``q`` would leave its install to ``p``, which lists it."""
    ship, _publish = catalogs
    ship(_row("p", "p0", "q"), _row("q"))
    former, own = _install("rp", "p0"), _install("rq", "q")
    assert plugins_cmd._catalog_installed_dirs(["p", "q", "p0"]) == {"p": former, "q": own, "p0": former}


def test_a_catalog_name_that_is_recorded_needs_no_catalog(catalogs, monkeypatch):
    tree = _install("tree", "left-the-catalog")
    monkeypatch.setattr(pc, "offline_catalogs", lambda _names: pytest.fail("no catalog is needed"))
    assert plugins_cmd._catalog_installed_dir("left-the-catalog") == tree


# ── recalls ──────────────────────────────────────────────────────────────────

MOVED = "https://github.com/NousResearch/hermes-plugin-touchdesigner"


def _update_check(tree: Path):
    from hermes_cli.plugins_provenance import Provenance, ProvenanceClass
    from hermes_cli.plugins_updates import check_provenanced
    row = json.loads((tree.parent / ".install-metadata.json").read_text(encoding="utf-8"))[tree.name]
    return check_provenanced(Provenance(tree.name, ProvenanceClass.GIT, tree, row), fetch=pytest.fail,
                             ls_remote=pytest.fail)


def test_an_update_check_follows_a_rename_and_a_moved_repository(catalogs):
    _ship, publish = catalogs
    publish(_row("td", "touchdesigner"))
    checked = _update_check(_install("td", "touchdesigner", repo=MOVED))
    assert (checked.update_available, checked.latest) == (True, NEW_SHA)
    assert pc.get_live_catalog_entry("touch") is None


@pytest.mark.parametrize("recalled", [{"name": "touchdesigner"}, {"name": "td"}, {"name": "x", "repo": MOVED}])
def test_a_recall_under_either_name_or_the_recorded_repository_stops_a_renamed_install(catalogs, recalled, capsys):
    from hermes_cli import plugins_cmd_catalog as cat
    _ship, publish = catalogs
    publish(_row("td", "touchdesigner"), removed=[{**recalled, "reason": "pulled"}])
    tree = _install("td-tree", "touchdesigner", repo=MOVED)
    checked = _update_check(tree)
    assert checked.reason == "removed from catalog: pulled" and not checked.update_available
    with pytest.raises(plugins_cmd.PluginOperationError, match="pulled"):
        cat.repin_catalog_plugin(tree, cat.catalog_install_record(tree))

    if "repo" not in recalled:
        from hermes_cli.desktop_plugin_install import install_desktop_plugin
        from hermes_cli.plugin_packs import PackPluginEntry, PluginPack, install_pack_plugins, resolve_pack_plugins
        from hermes_cli.plugins_cmd_inspect import inspect_plugin_source
        pack = PluginPack(name="p", plugins=[PackPluginEntry(ref=NEW_SHA, name="touchdesigner")])
        said = [plugins_cmd.dashboard_install_plugin("", force=False, enable=False, catalog_name="touchdesigner"),
                install_desktop_plugin("", ref=NEW_SHA, catalog_name="touchdesigner"),
                inspect_plugin_source("", catalog_name="touchdesigner")]
        assert ["pulled" in answer["error"] for answer in said] == [True] * 3
        assert "pulled" in install_pack_plugins(pack, resolve_pack_plugins(pack), plugins_cmd._console())[0].error
        capsys.readouterr()  # the pack printed the reason too
        with pytest.raises(SystemExit):
            plugins_cmd.cmd_install("touchdesigner", enable=False)
        said = capsys.readouterr()
        assert "pulled" in said.out + said.err
        cat.cmd_info("touchdesigner")
        assert "REMOVED from catalog: pulled" in " ".join(capsys.readouterr().out.split())


def test_an_install_that_bypassed_the_recall_is_still_exempt_after_a_rename(catalogs):
    _ship, publish = catalogs
    publish(_row("td", "touchdesigner"), removed=[{"name": "td", "reason": "pulled"}])
    tree = _install("td-tree", "touchdesigner")
    records = tree.parent / ".install-metadata.json"
    rows = json.loads(records.read_text(encoding="utf-8"))
    rows["td-tree"]["allow_removed"] = True
    records.write_text(json.dumps(rows), encoding="utf-8")
    assert _update_check(tree).update_available is True


# ── joins ────────────────────────────────────────────────────────────────────

def test_the_dashboard_and_the_plugin_rows_show_a_renamed_entry_as_installed(catalogs):
    from hermes_cli import plugins_cmd_catalog as cat
    from tools.connectors.catalog_tool import _plugin_rows
    _ship, publish = catalogs
    publish(_row("new", "old", version="2.0", title="New"), _row("other"))
    tree = _install("tree", "old")
    state = cat.installed_catalog_state({"tree": {"dir": str(tree), "runtime_status": "enabled"}})
    assert {e["name"]: (e["installed"], e["update_available"]) for e in state["entries"]} == {
        "new": (True, True), "other": (False, False)}
    pins, versions, titles, _defaults = cat.catalog_rows_maps()
    row = cat.catalog_row_fields(tree, pins, versions)
    assert (row["catalog_name"], row["catalog_sha"], row["catalog_version"], row["update_available"]) == (
        "old", NEW_SHA, "2.0", True)
    assert titles["old"] == "New" and cat.catalog_pins()["old"] == NEW_SHA
    assert {r["id"]: r["installed"] for r in _plugin_rows("")} == {"new": True, "other": False}


def test_an_install_recorded_under_the_current_name_is_shown_before_one_under_a_former(catalogs):
    from hermes_cli import plugins_cmd_catalog as cat
    _ship, publish = catalogs
    publish(_row("new", "old"))
    installed = {folder: {"dir": str(_install(folder, name)), "runtime_status": folder}
                 for folder, name in (("a", "new"), ("b", "old"))}
    assert cat.installed_catalog_state(installed)["entries"][0]["runtime_status"] == "a"


def test_a_name_with_two_claimants_or_an_entry_of_its_own_joins_the_same_everywhere(catalogs):
    """The catalog check refuses such a catalog; a reader that meets one still gives one answer."""
    from hermes_cli import plugins_cmd_catalog as cat
    from hermes_cli.catalog_platform_listing import available_catalog_platforms
    from tools.connectors.catalog_tool import _plugin_rows
    ship, publish = catalogs
    rows = [_row("x2", "x1", "shared", category="platform"), _row("y2", "shared", category="platform"),
            _row("p", "q", category="platform"), _row("q", category="platform")]
    publish(*rows)
    trees = [_install("ry", "shared"), _install("rq", "q")]
    (get_hermes_home() / "config.yaml").write_text("plugins:\n  enabled: [ry, rq]\n", encoding="utf-8")
    state = cat.installed_catalog_state({tree.name: {"dir": str(tree), "runtime_status": "enabled"} for tree in trees})
    hub = {e["name"]: e["installed"] for e in state["entries"]}
    assert hub == {"x2": False, "y2": False, "p": False, "q": True}
    assert {r["id"]: r["installed"] for r in _plugin_rows("")} == hub
    assert {row.name for row in available_catalog_platforms(provided=())} == {name for name, here in hub.items() if not here}
    ship(*rows)
    for entries in (pc.load_catalog_live(), pc.load_catalog()):
        assert {e.name: e.aliases for e in entries} == {"x2": ("x1",), "y2": (), "p": (), "q": ()}


def test_a_pack_that_names_a_former_name_installs_and_records_the_current_one(catalogs, monkeypatch):
    from hermes_cli import plugins_cmd_install
    from hermes_cli.plugin_packs import PackPluginEntry, PluginPack, install_pack_plugins, resolve_pack_plugins
    _ship, publish = catalogs
    publish(_row("new", "old", subdir="new"))
    pack = PluginPack(name="p", plugins=[PackPluginEntry(ref=NEW_SHA, name="old")])
    found = resolve_pack_plugins(pack)
    assert (found[0].identifier, found[0].catalog_name) == (f"{OFFICIAL}#new", "new")

    recorded = []

    def stop_before_the_clone(_install, *, catalog_name, identifier):
        recorded.append((catalog_name, identifier))
        raise plugins_cmd.PluginOperationError("stop")
    monkeypatch.setattr(plugins_cmd_install, "recorded_install", stop_before_the_clone)
    install_pack_plugins(pack, found, plugins_cmd._console())
    assert recorded == [("new", f"{OFFICIAL}#new")]


def test_an_old_in_tree_record_is_adopted_under_the_name_it_has(catalogs):
    """Installs from before the installer kept the record name their entry only in a file inside the tree."""
    from hermes_cli import plugins_cmd_catalog as cat
    _ship, publish = catalogs
    publish(_row("new", "old"))
    tree = _install("tree", "old")
    records = tree.parent / ".install-metadata.json"
    rows = json.loads(records.read_text(encoding="utf-8"))
    del rows["tree"]["catalog"]
    records.write_text(json.dumps(rows), encoding="utf-8")
    (tree / cat.CATALOG_SIDECAR).write_text(json.dumps({"catalog_name": "old", "sha": OLD_SHA}), encoding="utf-8")
    assert cat.catalog_install_record(tree)["catalog_name"] == "old"
    assert json.loads(records.read_text(encoding="utf-8"))["tree"]["catalog"]["name"] == "old"


# ── platforms ────────────────────────────────────────────────────────────────

CHAT = {"category": "platform", "capabilities": {"requires_env": ["CHAT_TOKEN"]}}


@pytest.fixture
def chat_home(catalogs, monkeypatch):
    _ship, publish = catalogs
    publish(_row("new", "old", **CHAT))
    monkeypatch.delenv("HERMES_DISABLE_LAZY_INSTALLS", raising=False)
    monkeypatch.delenv("CHAT_TOKEN", raising=False)
    home = get_hermes_home()
    (home / ".env").write_text("CHAT_TOKEN=t\n", encoding="utf-8")
    return home


def _pending(home: Path) -> list[str]:
    from hermes_cli.catalog_platforms import pending_entries
    return [entry.name for entry in pending_entries(home)]


def test_the_start_notice_knows_a_renamed_platform_by_its_former_name(chat_home):
    config = chat_home / "config.yaml"
    assert _pending(chat_home) == ["new"]
    config.write_text("plugins:\n  disabled: [old]\n", encoding="utf-8")
    assert _pending(chat_home) == []
    config.write_text("_default_plugins_installed: [old]\n", encoding="utf-8")
    assert _pending(chat_home) == []
    config.unlink()
    by_hand = chat_home / "plugins" / "old"  # a copy without an install record is known by its folder
    by_hand.mkdir(parents=True)
    assert _pending(chat_home) == []
    by_hand.rmdir()
    _install("chat", "old")
    assert _pending(chat_home) == []


def test_the_installer_takes_the_install_under_the_current_name_before_one_under_a_former(catalogs):
    from hermes_cli.default_plugins import _installed_dir
    former, current = _install("a", "old"), _install("b", "new")
    assert _installed_dir(get_hermes_home(), _entry("new", "old")) == current
    assert _installed_dir(get_hermes_home(), _entry("other", "old")) == former


def test_an_installed_platform_is_not_offered_again_after_a_rename(chat_home):
    from hermes_cli.catalog_platform_listing import available_catalog_platforms, install_catalog_platform
    assert [row.name for row in available_catalog_platforms(provided=())] == ["new"]
    _install("chat", "old", manifest="name: chat\nkind: platform\n")
    (chat_home / "config.yaml").write_text("plugins:\n  enabled: [chat]\n", encoding="utf-8")
    assert available_catalog_platforms(provided=()) == []
    answer = install_catalog_platform("new")
    assert (answer["ok"], answer["already_installed"], answer["plugin_name"]) == (True, True, "chat")
