"""A plugin whose files changed under the running process shows it on its row, and reloads in place.

Before, ``plugins.manage list`` described only the disk: a same-version commit pulled into a plugin
directory (or an in-place edit) left the running process on the old code with nothing on the row to
say so, and the only ways to the new code were a reinstall, an update that had nothing to move, or a
restart. Now each loaded row carries ``load_state`` (``current`` / ``stale`` / ``failed``) with the
loaded and on-disk revisions, and ``plugins.manage reload`` loads the files as they are on disk.
"""

from __future__ import annotations

import importlib.util
import json
import os
import py_compile
import threading
from pathlib import Path
from unittest.mock import patch

import providers

from hermes_cli.plugins import get_plugin_manager
from hermes_cli.plugins_auto_update import plugin_update_lock
from tui_gateway import server

_CODE = '''
ANSWER = "{answer}"


def register(ctx):
    {prelude}
'''


def _write_plugin(name: str, answer: str, *, prelude: str = "pass") -> Path:
    plugin = Path(os.environ["HERMES_HOME"]) / "plugins" / name
    plugin.mkdir(parents=True, exist_ok=True)
    (plugin / "plugin.yaml").write_text(f"name: {plugin.name}\nversion: 1.0.0\ndescription: probe\n", encoding="utf-8")
    (plugin / "__init__.py").write_text(_CODE.format(prelude=prelude, answer=answer), encoding="utf-8")
    return plugin


def _enable(*names: str) -> None:
    Path(os.environ["HERMES_HOME"], "config.yaml").write_text(
        "plugins:\n  enabled:\n" + "".join(f"    - {n}\n" for n in names), encoding="utf-8")


def _manage(**params) -> dict:
    return server.handle_request({"id": "1", "method": "plugins.manage", "params": params})


def _row(key: str) -> dict:
    return next(r for r in _manage(action="list")["result"]["plugins"] if r["key"] == key)


def _answer(name: str) -> str:
    """What the module this process imported for the plugin says: the code it runs."""
    return get_plugin_manager()._plugins[name].module.ANSWER


def test_same_version_change_reads_stale_until_reload_and_a_held_pin_stays_current():
    _write_plugin("edited", "old")
    _write_plugin("switched-off", "old")
    held = _write_plugin("held", "pinned")
    # ``install --ref``: the user held this plugin on a commit of their choosing.
    (held.parent / ".install-metadata.json").write_text(
        json.dumps({"held": {"pinned": True, "revision": "a" * 40}}), encoding="utf-8")
    _enable("edited", "held", "switched-off")
    get_plugin_manager().discover_and_load(force=True)
    _enable("edited", "held")  # switched off after it loaded; this process still holds its entry
    _write_plugin("switched-off", "new")
    assert "load_state" not in _row("switched-off")  # what new chats run is nothing: no warning
    loaded = _row("edited")
    assert loaded["load_state"] == "current" and loaded["loaded_digest"] == loaded["disk_digest"]

    source = _write_plugin("edited", "old") / "__init__.py"
    stamp = source.stat().st_mtime_ns
    # Bytecode a later import would trust: same size and timestamp as the edit below.
    py_compile.compile(str(source), cfile=importlib.util.cache_from_source(str(source)))
    _write_plugin("edited", "new")  # a same-version commit lands in place: version 1.0.0 both times
    os.utime(source, ns=(stamp, stamp))

    stale = _row("edited")
    assert _answer("edited") == "old"  # the process still runs the old code...
    assert stale["load_state"] == "stale"  # ...and the row now says so, with both revisions
    assert stale["loaded_version"] == stale["version"] == "1.0.0"
    assert stale["loaded_digest"] == loaded["loaded_digest"] != stale["disk_digest"]
    pinned = _row("held")
    assert pinned["pinned_sha"] == "a" * 40 and pinned["load_state"] == "current"  # a hold is not breakage

    with patch("gateway.control_socket.reload_gateway_plugins", return_value=None):  # no gateway here
        reply = _manage(action="reload", key="edited")["result"]

    assert reply["ok"] is True and _answer("edited") == "new"
    assert reply["plugin"]["load_state"] == "current"  # verified by the row read after the load
    assert reply["plugin"]["loaded_digest"] == stale["disk_digest"]


def test_reload_refusals_change_nothing_and_a_failed_load_reads_failed():
    _write_plugin("edited", "old")
    _enable("edited")
    get_plugin_manager().discover_and_load(force=True)
    _write_plugin("edited", "new")

    with patch("gateway.code_skew.detect_code_skew", return_value=("boot", "disk")):
        refused = _manage(action="reload", key="edited")
    assert "error" in refused and "restart" in refused["error"]["message"]
    assert _row("edited")["load_state"] == "stale" and _answer("edited") == "old"
    assert "error" in _manage(action="reload", key="no-such-plugin")

    other = _write_plugin("other", "old")
    held, release = threading.Event(), threading.Event()

    def _update_other() -> None:  # another process's update of a plugin the reload would also re-read
        with plugin_update_lock(other):
            held.set()
            release.wait(10)

    updater = threading.Thread(target=_update_other)
    updater.start()
    try:
        assert held.wait(10)
        busy = _manage(action="reload", key="edited")
    finally:
        release.set()
        updater.join()
    assert "error" in busy and "other" in busy["error"]["message"] and _answer("edited") == "old"

    _write_plugin("edited", "broken", prelude='raise RuntimeError("bad build")')
    with patch("gateway.control_socket.reload_gateway_plugins", return_value=None):
        reply = _manage(action="reload", key="edited")["result"]
    assert reply["plugin"]["load_state"] == "failed" and "bad build" in reply["plugin"]["load_error"]


def test_a_busy_update_of_a_nested_plugin_refuses_the_reload():
    """A category plugin (``plugins/<category>/<leaf>``) is locked by the updater on its leaf
    directory; the reload must take that same lock, not the category's."""
    nested = _write_plugin("tools/nested", "old")
    _enable("tools/nested")
    get_plugin_manager().discover_and_load(force=True)
    _write_plugin("tools/nested", "new")
    held, release = threading.Event(), threading.Event()

    def _update_nested() -> None:
        with plugin_update_lock(nested):
            held.set()
            release.wait(10)

    updater = threading.Thread(target=_update_nested)
    updater.start()
    try:
        assert held.wait(10)
        with patch("gateway.control_socket.reload_gateway_plugins", return_value=None):
            busy = _manage(action="reload", key="tools/nested")
    finally:
        release.set()
        updater.join()
    assert "error" in busy and _answer("tools/nested") == "old"
    assert _row("tools/nested")["load_state"] == "stale"


def test_language_packs_and_model_providers_read_stale_after_a_same_version_edit():
    pack = Path(os.environ["HERMES_HOME"]) / "plugins" / "pack"
    (pack / "locales").mkdir(parents=True)
    (pack / "plugin.yaml").write_text("name: pack\nversion: 1.0.0\nprovides_locales: [xx]\n", encoding="utf-8")
    (pack / "locales" / "xx.yaml").write_text("greeting: one\n", encoding="utf-8")
    provider = Path(os.environ["HERMES_HOME"]) / "plugins" / "acme-provider"
    provider.mkdir(parents=True)
    (provider / "plugin.yaml").write_text("name: acme-provider\nversion: 1.0.0\nkind: model-provider\n",
                                          encoding="utf-8")
    (provider / "__init__.py").write_text("ANSWER = 1\n", encoding="utf-8")
    _enable("pack", "acme-provider")
    get_plugin_manager().discover_and_load(force=True)
    providers.refresh_bound_home()  # providers/ discovery imports model-provider plugins
    assert _row("pack")["load_state"] == _row("acme-provider")["load_state"] == "current"

    (pack / "locales" / "xx.yaml").write_text("greeting: two\n", encoding="utf-8")
    (provider / "__init__.py").write_text("ANSWER = 22\n", encoding="utf-8")

    assert _row("pack")["load_state"] == _row("acme-provider")["load_state"] == "stale"
    with patch("gateway.control_socket.reload_gateway_plugins", return_value=None):
        for key in ("pack", "acme-provider"):
            assert _manage(action="reload", key=key)["result"]["plugin"]["load_state"] == "current"
