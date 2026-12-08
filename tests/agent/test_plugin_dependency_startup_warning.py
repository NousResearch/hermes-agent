"""An enabled plugin whose declared Python dependency is missing from the environment Hermes runs in
(an update, repair or Store update rebuilt it without them) must not be silently off (#134469):
agent init names the dependency and the repair once per home, like the memory provider's notice."""

from agent import agent_init_memory_provider


def _install_plugin(home, name, *, needs, lazy=False):
    plugin = home / "plugins" / name
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text(
        f"name: {name}\nversion: '1.0'\npip_dependencies:\n  - {needs}\n", encoding="utf-8")
    module = needs.split('>')[0].replace('-', '_')
    (plugin / "__init__.py").write_text(
        f"def register(ctx):\n    pass\n\ndef call():\n    import {module}\n" if lazy
        else f"import {module}\n\ndef register(ctx):\n    pass\n", encoding="utf-8")


def _setup(monkeypatch):
    from hermes_cli.plugins import discover_plugins
    from hermes_constants import get_hermes_home
    from run_agent import AIAgent

    home = get_hermes_home()
    _install_plugin(home, "lostdeps", needs="hermes-missing-package-for-test>=1")
    _install_plugin(home, "leftoff", needs="hermes-other-missing-package>=1")  # not enabled: never ran
    (home / "config.yaml").write_text("plugins:\n  enabled: [lostdeps]\n", encoding="utf-8")
    discover_plugins(force=True)
    agent_init_memory_provider._warned_unavailable_providers.clear()
    said: list[tuple[str, str]] = []
    monkeypatch.setattr(AIAgent, "_emit_startup_warning",
                        lambda self, message: said.append((self.platform or "cli", message)))

    def build(**kwargs):
        return AIAgent(model="test/model", api_key="test-key", base_url="http://127.0.0.1:9/v1", quiet_mode=True,
                       skip_context_files=True, skip_memory=True, **kwargs)

    return build, said


def _turn_starts(agent):
    from agent.turn_context import _reset_per_turn_agent_state
    _reset_per_turn_agent_state(agent)  # what every run_conversation does before its first call


def test_the_first_watched_turn_names_a_plugins_missing_dependencies_once_per_home(monkeypatch):
    build, said = _setup(monkeypatch)

    # A cron run before the first chat only logs; then the gateway builds an agent per message.
    for platform in ("cron", "cli", "cli"):
        _turn_starts(build(platform=platform))

    assert len(said) == 1, said
    message = said[0][1]
    assert "lostdeps" in message and "hermes-missing-package-for-test>=1" in message, said
    assert "`hermes pm repair`" in message, said
    assert "leftoff" not in message, said


def test_helper_agents_built_first_leave_the_notice_for_the_users_chat(monkeypatch):
    """Helper agents look like a chat agent at init: gateway hygiene gets its platform and a
    background-review fork its ``_persist_disabled`` only after construction."""
    build, said = _setup(monkeypatch)

    _turn_starts(build(platform="curator"))
    hygiene = build()
    hygiene.platform = "gateway_hygiene"
    review = build(platform="telegram")
    review._persist_disabled = review.suppress_status_output = True
    _turn_starts(review)
    assert said == [], "a helper agent nobody watches used up the notice"

    chat = build(platform="telegram")
    chat.notice_callback = lambda notice: None  # the gateway wires it per turn, after __init__
    _turn_starts(chat)
    assert [platform for platform, _ in said] == ["telegram"], said


def test_a_plugin_that_loads_but_imports_its_dependency_lazily_is_named_too(monkeypatch):
    """The reporter's provider registered its tools and failed only when they ran ("not
    initialized"): a plugin importing its dependency inside a tool loads fine, so a notice
    keyed on failed loads never fired for it."""
    from hermes_cli.plugins import discover_plugins
    from hermes_constants import get_hermes_home

    build, said = _setup(monkeypatch)
    home = get_hermes_home()
    _install_plugin(home, "lazydeps", needs="hermes-lazy-missing-package>=1", lazy=True)
    (home / "config.yaml").write_text("plugins:\n  enabled: [lazydeps]\n", encoding="utf-8")
    discover_plugins(force=True)

    _turn_starts(build(platform="cli"))

    assert len(said) == 1, said
    message = said[0][1]
    assert "lazydeps" in message and "hermes-lazy-missing-package>=1" in message, said
    assert "failed to load" not in message and "`hermes pm repair`" in message, said


def test_a_dependency_adopted_after_an_unattended_turn_is_not_reported_missing(monkeypatch, tmp_path):
    """An unattended turn reads the plugin's dependency as missing; the process then adopts an
    environment that has it (pm.environments_adopt). The next watched turn must not still ask
    for a repair and restart."""
    import importlib

    from hermes_cli.plugins import discover_plugins
    from hermes_constants import get_hermes_home

    build, said = _setup(monkeypatch)
    home = get_hermes_home()
    _install_plugin(home, "lazydeps", needs="hermes-adopted-package>=1", lazy=True)
    (home / "config.yaml").write_text("plugins:\n  enabled: [lazydeps]\n", encoding="utf-8")
    discover_plugins(force=True)

    _turn_starts(build(platform="cron"))  # nobody watches: logs only
    site = tmp_path / "adopted-site"
    (site / "hermes_adopted_package-1.0.dist-info").mkdir(parents=True)
    (site / "hermes_adopted_package-1.0.dist-info" / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: hermes-adopted-package\nVersion: 1.0\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(site))
    importlib.invalidate_caches()
    _turn_starts(build(platform="cli"))

    assert said == [], said


def _generation(root, name, *dists):
    """A PM dependency generation (``environments/<name>/venv``) carrying ``dists``."""
    import sys

    from pm.environments import site_packages

    venv = root / "environments" / name / "venv"
    venv.mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text(f"version = {sys.version_info.major}.{sys.version_info.minor}.0\n",
                                     encoding="utf-8")
    site = site_packages(venv)
    site.mkdir(parents=True)
    for dist in dists:
        info = site / f"{dist.replace('-', '_')}-1.0.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {dist}\nVersion: 1.0\n", encoding="utf-8")
    return venv


def test_a_dependency_an_adopted_generation_dropped_is_named_after_an_unattended_turn(monkeypatch, tmp_path):
    """An unattended turn reads the plugin's dependency as installed; the process then adopts a
    generation without it (the real pm.environments_adopt.adopt). The next watched turn must name it,
    not reuse the verdict read in the previous environment."""
    from hermes_cli.plugins import discover_plugins
    from hermes_constants import get_hermes_home
    from pm.environments import site_packages
    from pm.environments_adopt import adopt

    build, said = _setup(monkeypatch)
    home = get_hermes_home()
    _install_plugin(home, "lazydeps", needs="hermes-dropped-package>=1", lazy=True)
    (home / "config.yaml").write_text("plugins:\n  enabled: [lazydeps]\n", encoding="utf-8")
    discover_plugins(force=True)
    previous = _generation(tmp_path, "g1", "hermes-dropped-package")
    selected = _generation(tmp_path, "g2")
    monkeypatch.syspath_prepend(str(site_packages(previous)))
    monkeypatch.setenv("PATH", str(previous / "bin"))

    _turn_starts(build(platform="cron"))  # nobody watches; the dependency is there
    assert adopt(previous, selected, previous)
    _turn_starts(build(platform="cli"))

    assert len(said) == 1, said
    assert "lazydeps" in said[0][1] and "hermes-dropped-package>=1" in said[0][1], said
