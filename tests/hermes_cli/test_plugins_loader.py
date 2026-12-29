import importlib.machinery
import os
import sys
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


def test_installed_plugin_is_recompiled_only_when_its_source_changes(tmp_path, monkeypatch):
    """Every command loads the installed plugins, so their bytecode is kept between processes. It is tied to the
    source's content: two releases of equal size installed within one timestamp tick must not share it."""
    compiled = []
    compile_source = importlib.machinery.SourceFileLoader.source_to_code
    monkeypatch.setattr(importlib.machinery.SourceFileLoader, "source_to_code",
                        lambda self, data, path, **kw: compiled.append(path) or compile_source(self, data, path, **kw))
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    entry = tmp_path / "plugins" / "demo" / "__init__.py"
    entry.parent.mkdir(parents=True)
    entry.write_text("release = 1\n", encoding="utf-8")

    def release_in_a_new_process():
        monkeypatch.setattr(plugins_loader, "_COMPILED", {})
        namespace = {}
        exec(plugins_loader._PackageSource("demo_plugin", str(entry)).get_code("demo_plugin"), namespace)
        return namespace["release"]

    assert [release_in_a_new_process(), release_in_a_new_process()] == [1, 1]
    assert len(compiled) == 1
    first = entry.stat()
    entry.write_text("release = 2\n", encoding="utf-8")
    os.utime(entry, ns=(first.st_atime_ns, first.st_mtime_ns))
    assert entry.stat().st_size == first.st_size
    assert release_in_a_new_process() == 2
