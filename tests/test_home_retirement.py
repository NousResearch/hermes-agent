"""A removed agent (profile) leaves nothing behind in a process that served it (#148333)."""
from __future__ import annotations

import gc
import os
import random
import shutil
import sys
import threading
import weakref
from contextlib import contextmanager

import pytest

from hermes_constants import hermes_home_key, reset_hermes_home_override, set_hermes_home_override


@pytest.fixture(autouse=True)
def nothing_pending(monkeypatch):
    import home_retirement
    monkeypatch.setattr(home_retirement, "_pending", {})


def write_home(home, version):
    """Settings, a secret and a plugin that all say *version*; the plugin holds an open file, as a store would."""
    plugin = home / "plugins" / "probe"
    shutil.rmtree(home, ignore_errors=True)
    plugin.mkdir(parents=True)
    (home / "config.yaml").write_text(f"plugins:\n  enabled: [probe]\nprobe_version: {version}\n")
    (home / ".env").write_text(f"PROBE_KEY=secret-{version}\n")
    (plugin / "plugin.yaml").write_text(f"name: probe\nversion: 0.0.{version}\ndescription: d\nauthor: t\n")
    (plugin / "helper.py").write_text(f"VERSION = {version}\n")
    (plugin / "__init__.py").write_text(
        "from .helper import VERSION\n"
        "HELD = []\n"
        "def hook(**_):\n    return VERSION\n"
        "def register(ctx):\n"
        "    HELD.append(open(__file__))\n"
        "    ctx.on_unload(HELD[-1].close)\n"
        "    ctx.register_hook('pre_tool_call', hook)\n")


@contextmanager
def under(home):
    token = set_hermes_home_override(str(home))
    try:
        yield
    finally:
        reset_hermes_home_override(token)


def seen(home):
    """What an agent working under *home* reads: (settings, secret, the plugin's answer), and its hooks."""
    from hermes_cli.config import load_config
    from hermes_cli.plugins import get_plugin_manager
    from hermes_cli.profile_env import load_env_file
    with under(home):
        manager = get_plugin_manager()
        manager.discover_and_load()
        hooks = [hook for hook in manager._hooks.get("pre_tool_call", []) if "probe" in hook.__module__]
        return (load_config().get("probe_version"), load_env_file(home / ".env").get("PROBE_KEY"),
                [hook() for hook in hooks]), hooks


def expected(version):
    return (version, f"secret-{version}", [version])


def leftovers(home):
    """Every module and module-level table entry that still names *home*."""
    prefix = str(home) + os.sep

    def names(value):
        if isinstance(value, (tuple, frozenset)):
            return any(names(part) for part in value)
        return isinstance(value, (str, os.PathLike)) and f"{value}{os.sep}".startswith(prefix)

    found = [name for name, module in list(sys.modules.items())
             if str(getattr(module, "__file__", None) or "").startswith(prefix)]
    for name, module in list(sys.modules.items()):
        if name.startswith(("hermes_cli.plugins", "hermes_cli.config", "hermes_cli.profile_env", "providers", "tools.")):
            found += [f"{name}:{table}" for table, value in list(vars(module).items())
                      if isinstance(value, dict) and any(names(key) for key in list(value))]
    return sorted(set(found))


class Turn:
    """A turn's agent: works under a home, with the hooks it began with."""

    def __init__(self, home, version):
        import home_retirement
        self.version, (_, self.hooks) = version, seen(home)
        with under(home):
            home_retirement.agent_started(self)

    def finish(self):
        import home_retirement
        assert [hook() for hook in self.hooks] == [self.version]
        home_retirement.agent_ended(self)


def test_a_retired_home_leaves_no_manager_module_or_entry(tmp_path):
    import home_retirement
    from hermes_cli.plugins import get_plugin_manager
    home = tmp_path / "profiles" / "a"
    write_home(home, 1)
    read, hooks = seen(home)
    assert read == expected(1) and leftovers(home)
    held = sys.modules[hooks[0].__module__].HELD[0]
    with under(home):
        gone = weakref.ref(get_plugin_manager())
    del hooks
    home_retirement.retire(home)
    assert home_retirement.release_idle() == 1
    gc.collect()
    assert leftovers(home) == [] and gone() is None and held.closed


def test_a_running_turn_keeps_its_plugins_until_it_ends(tmp_path):
    import home_retirement
    from hermes_cli import plugins
    home = tmp_path / "a"
    write_home(home, 1)
    turn = Turn(home, 1)
    home_retirement.retire(home)
    assert home_retirement.release_soon(home, wait=0) is False and home_retirement.release_idle() == 0
    assert hermes_home_key(home) in plugins._plugin_managers_by_home
    turn.finish()
    assert home_retirement.release_idle() == 1
    assert leftovers(home) == []


def test_the_process_home_and_a_served_home_never_go(tmp_path):
    import home_retirement
    from hermes_constants import get_process_hermes_home
    home_retirement.retire(get_process_hermes_home())
    assert home_retirement.release_idle() == 0
    home = tmp_path / "a"
    write_home(home, 1)
    seen(home)
    home_retirement.retire(home)
    assert home_retirement.release_idle(keep=[home]) == 0 == home_retirement.release_idle()
    assert seen(home)[0] == expected(1)


def test_a_reload_does_not_keep_the_old_plugin(tmp_path):
    """The verdict on a tool's ``check_fn`` held the function, and so the whole module it came from."""
    from hermes_cli.plugins import get_plugin_manager
    from tools import registry
    home = tmp_path / "a"
    write_home(home, 1)
    _read, hooks = seen(home)
    old = weakref.ref(hooks[0])
    with under(home):
        assert registry._check_fn_cached(hooks[0])
        del hooks
        get_plugin_manager().discover_and_load(force=True)
    gc.collect()
    assert old() is None and seen(home)[0] == expected(1)


def test_one_owner_failing_does_not_keep_the_rest(tmp_path, monkeypatch):
    import home_retirement

    def broken(_key):
        raise RuntimeError("no")
    monkeypatch.setattr(home_retirement, "_handlers", [broken, *home_retirement._handlers])
    home = tmp_path / "a"
    write_home(home, 1)
    seen(home)
    home_retirement.retire(home)
    home_retirement.release_idle()
    assert leftovers(home) == []


def test_a_plugin_that_hangs_while_unloading_holds_up_its_own_home_only(tmp_path, monkeypatch):
    import home_retirement
    stuck, other = hermes_home_key(tmp_path / "stuck"), hermes_home_key(tmp_path / "other")
    hanging, free, released = threading.Event(), threading.Event(), []

    def unload(key):
        if key == stuck:
            hanging.set()
            free.wait(30)
        released.append(key)
    monkeypatch.setattr(home_retirement, "_handlers", [unload])
    monkeypatch.setattr(home_retirement, "_stores", [])
    home_retirement.retire(stuck)
    first = threading.Thread(target=home_retirement.release_soon, args=(stuck,), daemon=True)
    first.start()
    try:
        assert hanging.wait(10)
        home_retirement.retire(other)
        second = threading.Thread(target=home_retirement.renew, args=(other,), daemon=True)
        second.start()
        second.join(10)
        assert released == [other]
    finally:
        free.set()
        first.join(10)


def test_a_job_still_running_keeps_the_plugins_of_a_home_cron_left(tmp_path, monkeypatch):
    import home_retirement
    from cron import scheduler
    home = tmp_path / "b"
    write_home(home, 1)
    seen(home)
    monkeypatch.setattr(scheduler, "_running_job_ids", {(hermes_home_key(home), "job")})
    home_retirement.retire(home)
    assert home_retirement.release_idle() == 0 and seen(home)[0] == expected(1)
    monkeypatch.setattr(scheduler, "_running_job_ids", set())
    assert home_retirement.release_idle() == 1


ORDERS = 40


@pytest.mark.parametrize("seed", range(4))
def test_any_order_of_add_use_remove_reload_reads_the_current_agent(tmp_path, seed):
    import home_retirement
    from hermes_cli.plugins import get_plugin_manager
    rng = random.Random(seed)
    for order in range(ORDERS // 4):
        homes = [tmp_path / f"o{order}" / name for name in ("a", "b")]
        served: dict = {}
        turns: list[Turn] = []
        version = 0
        for _ in range(12):
            home = rng.choice(homes)
            step = rng.choice(("add", "add", "use", "turn", "turn", "finish", "remove", "remove", "reload", "tick"))
            if step == "add" and home not in served:
                version += 1
                home_retirement.renew(home)
                write_home(home, version)
                served[home] = version
            elif step == "remove" and home in served:
                del served[home]
                home_retirement.retire(home)
                home_retirement.release_soon(home, wait=0)
                shutil.rmtree(home)
            elif step == "turn" and home in served:
                turns.append(Turn(home, served[home]))
            elif step == "finish" and turns:
                turns.pop(rng.randrange(len(turns))).finish()
            elif step == "reload" and home in served:
                with under(home):
                    get_plugin_manager().discover_and_load(force=True)
            elif step == "tick":
                home_retirement.release_idle(keep=served)
            for current, held in served.items():
                assert seen(current)[0] == expected(held), (seed, order, step)
        for turn in turns:
            turn.finish()
        for home in served:
            home_retirement.retire(home)
        for _ in range(2):
            home_retirement.release_idle()
        assert [leftovers(home) for home in homes] == [[], []], (seed, order)
