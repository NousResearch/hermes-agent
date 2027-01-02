"""``_manifest_kind`` auto-detects a plugin's kind from its ``__init__.py`` markers
when the manifest declares no kind (#163966): a long module docstring must not
hide the registration call below it, or an exclusive provider is mis-routed to
the general manager as ``standalone``."""

from pathlib import Path

from hermes_cli.plugins_manifest import _manifest_kind


def _mk_plugin(tmp_path: Path, name: str, prose_words: int) -> Path:
    plugin_dir = tmp_path / name
    plugin_dir.mkdir(parents=True)
    prose = "documented memory provider notes. " * prose_words
    (plugin_dir / "__init__.py").write_text(
        '"""' + prose + '\n"""\n'
        "from agent.memory_provider import MemoryProvider\n\n"
        "class Demo(MemoryProvider):\n    pass\n\n"
        "def register(ctx):\n    ctx.register_memory_provider(Demo())\n",
        encoding="utf-8",
    )
    return plugin_dir


def test_long_docstring_memory_provider_detected_as_exclusive(tmp_path: Path):
    plugin_dir = _mk_plugin(
        tmp_path, "mem_documented", prose_words=400
    )  # ~11 KB docstring
    assert _manifest_kind({}, "mem_documented", plugin_dir) == "exclusive"


def test_plain_plugin_without_provider_markers_stays_standalone(tmp_path: Path):
    plugin_dir = tmp_path / "notes"
    plugin_dir.mkdir()
    (plugin_dir / "__init__.py").write_text(
        "def register(ctx): pass\n", encoding="utf-8"
    )
    assert _manifest_kind({}, "notes", plugin_dir) == "standalone"
