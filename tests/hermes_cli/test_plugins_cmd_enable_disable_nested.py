"""Canonical keys and privilege consent through real admission."""
import shutil

import pytest
import hermes_yaml as yaml

from tests.hermes_cli.plugin_worker_support import (
    plugin_world as plugin_world,  # noqa: PLC0414 -- the self-alias is load-bearing: it suppresses F811 for the pytest fixture parameter shadowing this import
    isolated_python as isolated_python,  # noqa: PLC0414 -- the self-alias is load-bearing: it suppresses F811 for the pytest fixture parameter shadowing this import
)


@pytest.mark.parametrize("query", ["trace-leaf", "trace-manifest", "observability/trace-leaf"])
def test_nested_enable_disable_and_composite_use_canonical_key(plugin_world, monkeypatch, query):
    from hermes_cli import plugins_cmd
    from rich.console import Console

    world = plugin_world
    origin, _ = world.origin(name="trace-manifest")
    key = "observability/trace-leaf"
    target = world.home / "plugins" / key
    shutil.copytree(origin, target)
    (world.home / "config.yaml").write_text(yaml.safe_dump({"plugins": {
        "enabled": [], "disabled": [key, "trace-leaf", "trace-manifest"]}}), encoding="utf-8")
    world.command("enable", name=query, no_allow_tool_override=True)
    assert world.enabled() == [key]
    config = yaml.safe_load((world.home / "config.yaml").read_text())
    assert config["plugins"]["disabled"] == []
    world.imports(key)
    world.command("disable", name=query)
    assert world.enabled() == []
    assert yaml.safe_load((world.home / "config.yaml").read_text())["plugins"]["disabled"] == [key]
    # The fallback menu must persist canonical keys too, not labels: the row opens unticked (disabled)
    # and the user ticks it.
    answers = iter(("1", ""))
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    plugins_cmd._run_composite_fallback([key], ["trace-manifest"], set(), {key}, [], Console())
    assert world.enabled() == [key]
    world.imports(key)


def test_ambiguous_and_unknown_names_cannot_change_config(plugin_world):
    from hermes_cli import plugins_cmd

    world = plugin_world
    for category in ("image_gen", "model-providers"):
        directory = world.home / "plugins" / category / "same-leaf"
        directory.mkdir(parents=True)
        (directory / "plugin.yaml").write_text(f"name: {category}-fixture\n", encoding="utf-8")
    before = (world.home / "config.yaml").read_bytes()
    for query in ("same-leaf", "not-installed"):
        with pytest.raises(SystemExit) as exc:
            world.command("enable", name=query)
        assert exc.value.code == 1
    assert plugins_cmd._resolve_plugin_key("image_gen/same-leaf") == "image_gen/same-leaf"
    assert (world.home / "config.yaml").read_bytes() == before


def test_exact_key_beats_nested_manifest_name_and_duplicate_names_fail(plugin_world, caplog, capsys):
    """Regression for #166417 (A): exact key wins over a nested manifest-name match; duplicate
    manifest names without an exact key refuse and name both directories."""
    import logging
    from hermes_cli import plugins_cmd

    world = plugin_world
    for rel, mname in (("REPO/plugin", "my-provider"), ("my-provider", "my-provider"),
                       ("REPO1/plugin", "dup-provider"), ("REPO2/plugin", "dup-provider")):
        d = world.home / "plugins" / rel
        d.mkdir(parents=True)
        (d / "plugin.yaml").write_text(f"name: {mname}\n", encoding="utf-8")
        (d / "__init__.py").write_text("def register(ctx):\n    pass\n", encoding="utf-8")
    (world.home / "config.yaml").write_text(
        yaml.safe_dump({"plugins": {"enabled": ["REPO/plugin"], "disabled": []}}), encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="hermes_cli.plugins_cmd"):
        entry = plugins_cmd._find_plugin_entry("my-provider")
    assert entry is not None and entry[5] == "my-provider"
    assert "REPO/plugin" in caplog.text and "my-provider" in caplog.text
    world.command("enable", name="my-provider", no_allow_tool_override=True)
    assert "my-provider" in world.enabled()

    before = (world.home / "config.yaml").read_bytes()
    assert plugins_cmd._find_plugin_entry("dup-provider") is None
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        world.command("enable", name="dup-provider")
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert "REPO1/plugin" in out and "REPO2/plugin" in out
    assert (world.home / "config.yaml").read_bytes() == before
    from hermes_cli import plugins_cmd_listing
    with pytest.raises(SystemExit):
        plugins_cmd_listing.cmd_show("dup-provider")
    out = capsys.readouterr().out
    assert "Ambiguous" in out and "REPO1/plugin" in out and "REPO2/plugin" in out


@pytest.mark.parametrize("old_kind, new_kind, active_after", [
    ("standalone", "model-provider", True),
    ("model-provider", "standalone", False),
])
def test_update_changing_kind_gates_and_publishes_on_post_update_state(plugin_world, old_kind, new_kind, active_after):
    """Regression for #166417: an update that adds or drops ``kind: model-provider`` is judged on the
    staged tree by both the unattended consent gate and staged publication, so they agree."""
    from hermes_cli import plugins_cmd
    from hermes_cli.plugins_transaction import _refresh_declared_dependencies
    from pm.publication import StagedPlugin
    from pm.store import tree_digest

    world = plugin_world
    (world.home / "config.yaml").write_text(yaml.safe_dump({"plugins": {"enabled": [], "disabled": []}}),
                                            encoding="utf-8")
    target = world.home / "plugins" / "switcher"
    staged = world.root / "stage" / "switcher"
    for tree, kind, deps in ((target, old_kind, ""), (staged, new_kind, "python_dependencies: [kind-switch-dep==1]\n")):
        tree.mkdir(parents=True)
        (tree / "plugin.yaml").write_text(f"name: switcher\nkind: {kind}\n{deps}", encoding="utf-8")
        (tree / "__init__.py").write_text("", encoding="utf-8")

    if active_after:
        with pytest.raises(plugins_cmd.PluginOperationError, match="new Python dependencies"):
            _refresh_declared_dependencies(target, staged, {"name": "switcher"}, interactive=False)
    else:
        _refresh_declared_dependencies(target, staged, {"name": "switcher"}, interactive=False)
    publication = StagedPlugin({"staged": str(staged), "target": str(target), "old_metadata": {},
                                "new_metadata": {"switcher": {}}, "target_digest": tree_digest(target)})
    assert publication.active is active_after
    assert (target in publication.members) is active_after


def test_enabling_an_exact_key_selects_and_loads_only_that_copy(plugin_world, monkeypatch):
    """Regression for #166417: ``my-provider`` is the flat copy's exact key, so enabling it never also selects
    or loads a nested ``REPO/plugin`` that merely declares ``name: my-provider``."""
    from hermes_cli import plugins as plugins_mod
    from pm.workspace import enabled_plugin_dirs

    world = plugin_world
    flat, nested = world.home / "plugins" / "my-provider", world.home / "plugins" / "REPO" / "plugin"
    for d in (flat, nested):
        d.mkdir(parents=True)
        (d / "plugin.yaml").write_text("name: my-provider\n", encoding="utf-8")
        (d / "__init__.py").write_text("def register(ctx):\n    pass\n", encoding="utf-8")
    world.command("enable", name="my-provider", no_allow_tool_override=True)
    assert world.enabled() == ["my-provider"]
    assert [d for d in enabled_plugin_dirs() if d.is_relative_to(world.home)] == [flat]

    manager = plugins_mod.PluginManager()
    loaded = []
    monkeypatch.setattr(manager, "_load_plugin", lambda m: loaded.append(m.key or m.name))
    monkeypatch.setattr(manager, "_register_deferred_platform", lambda m: None)
    monkeypatch.setattr(manager, "_scan_entry_points", list)
    manager._discover_and_load_inner()
    assert "my-provider" in loaded and "REPO/plugin" not in loaded
    assert manager._plugins["REPO/plugin"].error.startswith("not enabled in config")


@pytest.mark.parametrize("interactive", [False, True])
def test_update_turning_a_plugin_on_asks_for_its_unchanged_requirements(plugin_world, monkeypatch, interactive):
    """Regression for #166417: an inactive standalone plugin that an update turns into a default-on model
    provider never had its requirements admitted, so identical requirements still need consent."""
    from hermes_cli import plugins_cmd
    from hermes_cli.plugins_transaction import _refresh_declared_dependencies

    world = plugin_world
    target, staged = world.home / "plugins" / "switcher", world.root / "stage" / "switcher"
    for tree, kind in ((target, "standalone"), (staged, "model-provider")):
        tree.mkdir(parents=True)
        (tree / "plugin.yaml").write_text(
            f"name: switcher\nkind: {kind}\npython_dependencies: [kind-switch-dep==1]\n", encoding="utf-8")
        (tree / "__init__.py").write_text("", encoding="utf-8")
    asked = []
    monkeypatch.setattr(plugins_cmd, "_consent_python_deps",
                        lambda name, specs, console: asked.append(tuple(specs)) or (True, None))
    if not interactive:
        with pytest.raises(plugins_cmd.PluginOperationError, match="new Python dependencies"):
            _refresh_declared_dependencies(target, staged, {"name": "switcher"}, interactive=False)
        assert asked == []
    else:
        _refresh_declared_dependencies(target, staged, {"name": "switcher"}, interactive=True)
        assert asked == [("kind-switch-dep==1",)]


def test_assume_deps_consent_skips_prompt_only_when_already_active(plugin_world, monkeypatch):
    """``assume_deps_consent=True`` admits new Python deps unattended only when the plugin is already
    active; an inactive plugin flipping to ``kind: model-provider`` still refuses unattended and still
    prompts (refusing on decline) when interactive."""
    from hermes_cli import plugins_cmd
    from hermes_cli.plugins_transaction import _refresh_declared_dependencies

    world = plugin_world
    target, staged = world.home / "plugins" / "switcher", world.root / "stage" / "switcher"
    for tree, kind, deps in (
        (target, "standalone", ""),
        (staged, "standalone", "python_dependencies: [kind-switch-dep==1]\n"),
    ):
        tree.mkdir(parents=True)
        (tree / "plugin.yaml").write_text(f"name: switcher\nkind: {kind}\n{deps}", encoding="utf-8")
        (tree / "__init__.py").write_text("", encoding="utf-8")
    (world.home / "config.yaml").write_text(yaml.safe_dump({"plugins": {"enabled": ["switcher"], "disabled": []}}),
                                            encoding="utf-8")

    asked: list[tuple[str, ...]] = []
    answer = [(False, "dependency install declined")]
    monkeypatch.setattr(plugins_cmd, "_consent_python_deps",
                        lambda _name, specs, _console: asked.append(tuple(specs)) or answer[0])

    # Already active: assume_deps_consent skips refusal/prompt; default still refuses.
    _refresh_declared_dependencies(
        target, staged, {"name": "switcher"}, interactive=False, assume_deps_consent=True,
    )
    assert asked == []
    with pytest.raises(plugins_cmd.PluginOperationError) as exc:
        _refresh_declared_dependencies(target, staged, {"name": "switcher"}, interactive=False)
    assert exc.value.failure_class == "deps_declined"

    # Inactive plugin turning on via kind: model-provider still refuses unattended and prompts interactively.
    (world.home / "config.yaml").write_text(yaml.safe_dump({"plugins": {"enabled": [], "disabled": []}}),
                                            encoding="utf-8")
    (staged / "plugin.yaml").write_text(
        "name: switcher\nkind: model-provider\npython_dependencies: [kind-switch-dep==1]\n", encoding="utf-8",
    )
    with pytest.raises(plugins_cmd.PluginOperationError) as exc:
        _refresh_declared_dependencies(
            target, staged, {"name": "switcher"}, interactive=False, assume_deps_consent=True,
        )
    assert exc.value.failure_class == "deps_declined" and asked == []

    with pytest.raises(plugins_cmd.PluginOperationError, match="Update declined"):
        _refresh_declared_dependencies(
            target, staged, {"name": "switcher"}, interactive=True, assume_deps_consent=True,
        )
    assert asked == [("kind-switch-dep==1",)]

    answer[0] = (True, None)
    _refresh_declared_dependencies(
        target, staged, {"name": "switcher"}, interactive=True, assume_deps_consent=True,
    )
    assert len(asked) == 2


def test_default_on_model_provider_install_prepares_python_dependencies_without_enable(plugin_world):
    """Regression for #166417 (B): a flat kind: model-provider plugin installed with --no-enable
    is active by default and must get its declared python_dependencies installed by PM."""
    from pm import client
    from tests.hermes_cli.plugin_worker_support import git

    world = plugin_world
    client.sync_venv(explicit=True)
    repo = world.root / "mp-proof-origin"
    repo.mkdir()
    git(repo, "init", "-qb", "main")
    (repo / "plugin.yaml").write_text(
        yaml.safe_dump({"name": "mp-proof", "kind": "model-provider", "version": "1.0",
                        "python_dependencies": ["plugin-proof-dep==1.0"]}), encoding="utf-8")
    (repo / "__init__.py").write_text(
        "import plugin_proof_dep\nVERSION = '1.0'\n"
        "def register(ctx):\n    return (VERSION, plugin_proof_dep.__version__)\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "fixture 1.0")
    sha = git(repo, "rev-parse", "HEAD")

    world.command("install", identifier=repo.as_uri(), ref=sha, no_enable=True, yes_deps=True, allow_removed=True)
    assert world.enabled() == []
    world.imports("mp-proof")


def test_dependency_free_enable_no_churn_and_tool_override_fails_closed(plugin_world, monkeypatch):
    from hermes_cli import plugins_cmd
    from pm import client, receipt

    world = plugin_world
    client.sync_venv(explicit=True)
    selected = world.selected()
    origin, sha = world.origin(surface=None)
    facts = (world.home / "config.yaml").read_bytes()
    world.command("install", identifier=origin.as_uri(), ref=sha, no_enable=True, allow_removed=True)
    assert world.selected() == selected
    assert (world.home / "config.yaml").read_bytes() == facts
    monkeypatch.setattr(plugins_cmd.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(plugins_cmd.sys.stdout, "isatty", lambda: True)
    def eof(*args, **kwargs):
        raise EOFError
    monkeypatch.setattr("rich.console.Console.input", eof)
    world.command("enable", name="plugin-worker-proof")
    config = yaml.safe_load((world.home / "config.yaml").read_text())
    # Enabling is not a request for undeclared privileges (#64228): no grant is prompted for or
    # written; only an explicit flag persists one.
    assert "allow_tool_override" not in config.get("plugins", {}).get("entries", {}).get("plugin-worker-proof", {})
    world.command("enable", name="plugin-worker-proof", no_allow_tool_override=True)
    config = yaml.safe_load((world.home / "config.yaml").read_text())
    assert config["plugins"]["entries"]["plugin-worker-proof"]["allow_tool_override"] is False
    assert world.selected() == selected
    assert receipt.latest()["venv_rebuild"]["ok"] is False

    bundled = world.core / "plugins/trusted-fixture"
    bundled.mkdir(parents=True)
    (bundled / "plugin.yaml").write_text("name: trusted-fixture\n", encoding="utf-8")
    monkeypatch.setattr("hermes_cli.plugins.get_bundled_plugins_dir", lambda: world.core / "plugins")
    def unexpected(*args, **kwargs):
        pytest.fail("bundled plugin requested privilege consent")
    monkeypatch.setattr("rich.console.Console.input", unexpected)
    world.command("enable", name="trusted-fixture")
    config = yaml.safe_load((world.home / "config.yaml").read_text())
    assert "trusted-fixture" not in config["plugins"]["entries"]
    assert world.selected() == selected


@pytest.mark.parametrize("config_changes", [False, True])
def test_fallback_compares_the_preinteraction_selection(plugin_world, monkeypatch, config_changes):
    from hermes_cli import plugins_cmd
    from pm import receipt

    world = plugin_world
    origin, sha = world.origin()
    world.command("install", identifier=origin.as_uri(), ref=sha, no_enable=True, allow_removed=True)
    world.command("enable", name="plugin-worker-proof", no_allow_tool_override=True)
    config_path = world.home / "config.yaml"
    before = config_path.read_bytes()
    selected = world.selected()
    monkeypatch.setattr("hermes_cli.plugins.get_bundled_plugins_dir", lambda: world.core / "plugins")
    monkeypatch.setattr(plugins_cmd, "_provider_categories", list)
    monkeypatch.setattr(plugins_cmd.sys.stdin, "isatty", lambda: True)
    monkeypatch.setitem(plugins_cmd.sys.modules, "curses", None)
    answers = iter(("1", ""))
    edited = before + b"model: edited-during-input\n"

    def respond(_prompt):
        answer = next(answers)
        if config_changes and answer == "1":
            config_path.write_bytes(edited)
        return answer

    monkeypatch.setattr("builtins.input", respond)
    plugins_cmd.cmd_toggle()
    latest = receipt.latest()
    assert latest is not None
    if config_changes:
        assert config_path.read_bytes() == edited
        assert world.enabled() == ["plugin-worker-proof"]
        assert world.selected() == selected
        assert latest["outcome"] == "failed"
        world.imports()
    else:
        assert world.enabled() == []
        assert yaml.safe_load(config_path.read_text())["plugins"]["disabled"] == ["plugin-worker-proof"]
        assert latest["outcome"] == "ok"


@pytest.mark.platforms("linux")
class TestCompositeMenuRawArrowKeys:
    """The interactive plugins menu should decode raw CSI arrows via the shared
    curses decoder instead of treating the leading ESC byte as "done"."""

    class FakeStdscr:
        def __init__(self, keys):
            self.keys = list(keys)
            self.timeout_ms = -1

        def clear(self):
            pass

        def refresh(self):
            pass

        def addnstr(self, *_args, **_kwargs):
            pass

        def getmaxyx(self):
            return (30, 120)

        def getch(self):
            if self.timeout_ms > 0:
                return self.keys.pop(0) if self.keys else -1
            if not self.keys:
                raise StopIteration
            return self.keys.pop(0)

        def timeout(self, ms):
            self.timeout_ms = ms

    class FakeCurses:
        A_BOLD = 1
        A_DIM = 2
        A_NORMAL = 0
        COLOR_GREEN = 2
        COLOR_YELLOW = 3
        COLOR_CYAN = 6
        COLOR_WHITE = 7
        COLORS = 8
        KEY_NPAGE = 338
        KEY_PPAGE = 339
        KEY_HOME = 262
        KEY_END = 360
        KEY_ENTER = 343
        KEY_UP = 259  # real curses values: read_key() translates raw arrows into these
        KEY_DOWN = 258

        class error(Exception):
            pass

        def __init__(self, keys):
            self.stdscr = TestCompositeMenuRawArrowKeys.FakeStdscr(keys)

        def wrapper(self, fn):
            fn(self.stdscr)

        def curs_set(self, _value):
            pass

        def has_colors(self):
            return False

        def color_pair(self, _idx):
            return 0

    def _run_menu(self, keys, monkeypatch):
        from hermes_cli import plugins_cmd
        from hermes_cli.plugins_cmd_toggle import _run_composite_ui
        from rich.console import Console

        saved = {}

        def _capture_save(new_enabled, new_disabled, **_kwargs):
            saved["enabled"] = set(new_enabled)
            saved["disabled"] = set(new_disabled)

        monkeypatch.setattr(plugins_cmd, "_plugin_selection_version", lambda: None)
        monkeypatch.setattr(plugins_cmd, "_get_enabled_set", set)
        monkeypatch.setattr(plugins_cmd, "_discover_all_plugins", list)
        monkeypatch.setattr(plugins_cmd, "_refuse_recalled_entry", lambda _entry: None)
        monkeypatch.setattr(plugins_cmd, "_admit_and_save_plugin_sets", _capture_save)
        monkeypatch.setattr("hermes_cli.curses_ui.flush_stdin", lambda: None)

        _run_composite_ui(
            self.FakeCurses(keys),
            ["alpha", "beta", "gamma"],
            ["alpha", "beta", "gamma"],
            set(),
            set(),
            [],
            Console(),
        )
        return saved["enabled"], saved["disabled"]

    def test_raw_csi_down_toggles_second_plugin(self, monkeypatch):
        saved_en, saved_dis = self._run_menu(
            [27, ord("["), ord("B"), ord(" "), ord("q")],
            monkeypatch,
        )

        assert saved_en == {"beta"}
        assert "beta" not in saved_dis
