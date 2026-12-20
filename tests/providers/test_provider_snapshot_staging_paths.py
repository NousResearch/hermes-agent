"""The frozen provider-plugin copy: skipped trees stay out, and a deep file cannot defeat the staging.

Regression: ``_SNAPSHOT_IGNORE`` listed the caches but not ``tests``/``evals``, which ``_SKIP_DIRS``
(and with it ``tree_fingerprint``) already skips. A plugin shipping a deep ``tests/`` tree therefore
landed past MAX_PATH on Windows (``LongPathsEnabled`` is 0 by default), ``shutil.copytree`` raised
``OSError``, the tree was never staged and the provider stayed unregistered -- the host logged
"Primary provider auth failed (Unknown provider '<name>' ...)" and silently fell back to another
provider, which is how a working Claude subscription ended up running on the fallback model.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from providers import plugin_reload


def _plugin_tree(root: Path) -> Path:
    """A plugin tree with the two shapes that matter: a skipped ``tests/`` dir and a deep code file."""
    plugin = root / "deep-plugin"
    (plugin / "assets").mkdir(parents=True)
    (plugin / "tests").mkdir()
    (plugin / "__init__.py").write_text("", encoding="utf-8")
    (plugin / "assets" / ("a" * 100 + ".bin")).write_bytes(b"x")
    (plugin / "tests" / "test_deep_regression_case.py").write_text("", encoding="utf-8")
    return plugin


def test_snapshot_ignore_covers_every_skipped_dir():
    """The copy and the fingerprint skip one and the same set; a new skip dir must land in both."""
    skipped = sorted(plugin_reload._SKIP_DIRS)
    assert set(plugin_reload._SNAPSHOT_IGNORE(".", skipped)) == set(skipped)


def test_snapshot_leaves_skipped_trees_out_of_the_frozen_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(plugin_reload, "_snapshot_root", tmp_path / "snap")
    plugin = _plugin_tree(tmp_path / "src")

    copied = plugin_reload._snapshot(plugin, "deep_plugin_deadbeef")

    assert (copied / "__init__.py").is_file()
    assert not (copied / "tests").exists()
    assert not (copied / "evals").exists()


@pytest.mark.skipif(os.name != "nt", reason="MAX_PATH is a Windows limit")
def test_snapshot_copies_a_file_past_max_path(tmp_path, monkeypatch):
    """The files can cross MAX_PATH while every directory on the way stays under it."""
    monkeypatch.setattr(plugin_reload, "_snapshot_root", tmp_path / ("s" * 30))
    plugin = _plugin_tree(tmp_path / "src")
    module_name = "m" * 30
    deepest = len(str(tmp_path / ("s" * 30))) + 1 + len(module_name) + 1 + len(plugin.name) + 1 + len("assets") + 1 + 104
    if deepest <= 260:  # a short temp root cannot reproduce the limit; never a silent pass
        pytest.skip(f"temp root too short to cross MAX_PATH (deepest {deepest} chars)")

    copied = plugin_reload._snapshot(plugin, module_name)

    # The check needs the same extended-length spelling: an ordinary stat is cut at MAX_PATH too.
    from pm.filesystem import long_root

    assert (long_root(copied) / "assets" / ("a" * 100 + ".bin")).is_file()
