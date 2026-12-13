import threading

import pytest

from hermes_cli import plugins_loader


def test_nested_plugin_load_runs_inline_on_deadline_worker(monkeypatch):
    monkeypatch.setattr(plugins_loader, "_resolve_plugin_load_timeout", lambda: 0.3)
    abandoned = []

    class Context:
        def __init__(self, name):
            self.name = name

        def _abandon_load(self):
            abandoned.append(self.name)

    observed_threads = []
    release = threading.Event()

    def outer_load():
        observed_threads.append(threading.current_thread())
        plugins_loader.run_with_load_deadline(
            "done", Context("done"), lambda: observed_threads.append(threading.current_thread()),
        )
        plugins_loader.run_with_load_deadline("hung", Context("hung"), release.wait)

    with pytest.raises(plugins_loader.PluginLoadTimeout):
        plugins_loader.run_with_load_deadline("outer", Context("outer"), outer_load)
    release.set()

    assert len(observed_threads) == 2
    assert observed_threads[0] is observed_threads[1]
    # The outer timeout abandons only contexts still loading, not a nested load that already finished.
    assert abandoned == ["outer", "hung"]


def test_fast_parse_plugin_yaml_matches_ruamel_for_bundled_manifests():
    from pathlib import Path
    from hermes_cli.plugins_manifest import fast_parse_plugin_yaml
    from utils.files import load_yaml_file_readonly

    manifests = sorted((Path(__file__).resolve().parents[2] / "plugins").rglob("plugin.yaml"))
    assert manifests
    hits = 0
    for manifest_path in manifests:
        parsed = fast_parse_plugin_yaml(manifest_path.read_text(encoding="utf-8"))
        if parsed is not None:
            hits += 1
            assert parsed == load_yaml_file_readonly(manifest_path), f"Mismatch on {manifest_path}"
    assert hits / len(manifests) >= 0.8


@pytest.mark.parametrize("doc", [
    "name: demo\ndescription: # inline comment\n",
    "name: demo\nitems:\n  - key: # comment\n",
    "name: demo\nflag: tRuE\n",
    "name: demo\nflag: fAlSe\n",
    "name: demo\nflag: True\nother: FALSE\n",
    "name: demo\nval: :colon\n",
    "on: ok\n",
    "yes: ok\n",
    "true: ok\n",
    "items:\n  - on: ok\n",
    "a: >-\n  hello \n",
    "a: >\n  hello   \n  world\n",
    "a: >\n  line1\n  line2",
    "a: >\n  line1\n  \tworld\n",
    "a: >\n  line1\n   \n  line2\n",
    "a: \xa0foo\n",
    "a: foo\xa0\n",
    "a: foo\x85bar\n",
])
def test_fast_parse_plugin_yaml_edge_cases_match_ruamel(doc, tmp_path):
    from hermes_cli.plugins_manifest import fast_parse_plugin_yaml, load_plugin_yaml_readonly
    from utils.files import load_yaml_file_readonly

    manifest = tmp_path / "plugin.yaml"
    manifest.write_text(doc, encoding="utf-8")
    expected = load_yaml_file_readonly(manifest)
    fast = fast_parse_plugin_yaml(doc)
    if fast is not None:
        assert fast == expected
    assert load_plugin_yaml_readonly(manifest) == expected


@pytest.mark.parametrize("doc", [
    "name: demo\nval: ,comma\n",
    "name: demo\nval: ]bracket\n",
    "name: demo\nval: }brace\n",
    "name: \"a\x00b\"\n",
    "name: a\x07b\n",
    "a: =\n",
    "a: <<\n",
    "a:\n  - =\n",
    "a:\n  - <<\n",
    "\t# top tab comment\na: 1\n",
    "  \t# indented\na: 1\n",
    "\t\na: 1\n",
    "a:\n\t# c\n  - x\n",
    "a:\n  - k: v\n    \t# c\n    k2: v2\n",
    "a:\n  - k: v\n  \t\n    k2: v2\n",
])
def test_fast_parse_plugin_yaml_invalid_indicators_fall_back_to_ruamel_error(doc, tmp_path):
    from hermes_cli.plugins_manifest import fast_parse_plugin_yaml, load_plugin_yaml_readonly

    manifest = tmp_path / "plugin.yaml"
    manifest.write_text(doc, encoding="utf-8")
    assert fast_parse_plugin_yaml(doc) is None
    with pytest.raises(Exception):
        load_plugin_yaml_readonly(manifest)


def test_scoped_discovery_worker_reuses_thread_and_retires_on_timeout(monkeypatch):
    monkeypatch.setattr(plugins_loader, "_resolve_plugin_load_timeout", lambda: 0.2)
    abandoned = []

    class Context:
        def __init__(self, name):
            self.name = name

        def _abandon_load(self):
            abandoned.append(self.name)

    tids = []
    release = threading.Event()
    with plugins_loader._scoped_plugin_load_timeout():
        for name in ("p1", "p2", "p3"):
            plugins_loader.run_with_load_deadline(
                name, Context(name), lambda: tids.append(threading.get_ident()),
            )
        assert len(set(tids)) == 1
        assert tids[0] != threading.get_ident()
        with pytest.raises(plugins_loader.PluginLoadTimeout):
            plugins_loader.run_with_load_deadline("hung", Context("hung"), release.wait)
        with plugins_loader._ABANDONED_LOADERS_LOCK:
            hung_thread = next((t for t in plugins_loader._ABANDONED_LOADERS if t.name == "plugin-load:hung"), None)
        assert hung_thread is not None
        after_tid = []
        plugins_loader.run_with_load_deadline(
            "p4", Context("p4"), lambda: after_tid.append(threading.get_ident()),
        )
        assert len(after_tid) == 1
        assert after_tid[0] != tids[0]
    release.set()
    hung_thread.join(timeout=2.0)
    assert not hung_thread.is_alive()
    assert abandoned == ["hung"]


def test_scoped_discovery_worker_bypasses_pool_when_thread_patched(monkeypatch):
    seen_args = []

    class FakeThread:
        def __init__(self, *, target, args=(), name=None, daemon=None):
            seen_args.append((target, args, name))

        def start(self):
            target, args, _ = seen_args[-1]
            target(*args)

        def is_alive(self):
            return False

        def join(self, timeout=None):
            pass

    monkeypatch.setattr(threading, "Thread", FakeThread)

    class Context:
        def _abandon_load(self):
            pass

    with plugins_loader._scoped_plugin_load_timeout():
        res = plugins_loader.run_with_load_deadline("fake", Context(), lambda: 42)
    assert res == 42
    # Unpooled path passes args=(_worker,) rather than starting the long-lived _loop worker.
    assert len(seen_args) == 1 and len(seen_args[0][1]) == 1
