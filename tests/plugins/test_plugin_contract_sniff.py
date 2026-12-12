"""The shared no-import discovery sniff must see a plugin's contract marker wherever it sits.

Every ``plugins/<kind>/__init__.py`` family decides whether a user-installed directory implements
its contract by scanning the module text without importing it. Scanning only the first 8 KB skipped
documented plugins: the registration entry point lives at the bottom, after the author's prose, so
the directory was never offered and the configured choice (``context.engine``, ``cron.provider``,
the computer-use provider) silently degraded to the built-in.
"""
from pathlib import Path

from plugins import plugin_loader as loader


def _write(path: Path, doc_chars: int, tail: str) -> str:
    prose = "documented plugin. full read, low loss, inherits all of the built-in machinery. "
    src = '"""' + prose * (doc_chars // len(prose) + 1) + '\n"""\n\n' + tail
    path.mkdir(parents=True, exist_ok=True)
    (path / "__init__.py").write_text(src, encoding="utf-8")
    return src


def test_marker_past_the_old_window_is_seen(tmp_path: Path):
    plugin = tmp_path / "ctx_documented"
    src = _write(plugin, 9_000, "def register(ctx):\n    ctx.register_context_engine(None)\n")
    assert src.index("register_context_engine") > 8_192  # the old window would have missed it
    assert loader.module_mentions_contract(plugin, "register_context_engine", "ContextEngine")


def test_unrelated_module_is_not_claimed(tmp_path: Path):
    plugin = tmp_path / "notes"
    _write(plugin, 9_000, "def register(ctx):\n    ctx.register_command('/notes', lambda *a: None)\n")
    assert not loader.module_mentions_contract(plugin, "register_context_engine", "ContextEngine")
    assert not loader.module_mentions_contract(plugin, "register_cron_scheduler", "CronScheduler")
    assert not loader.module_mentions_contract(plugin, "register_computer_use_provider",
                                               "ComputerUseProvider")


def test_missing_module_returns_false_without_raising(tmp_path: Path, caplog):
    assert not loader.module_mentions_contract(tmp_path / "absent", "ContextEngine")


def test_the_cap_bounds_the_read_not_just_the_match(tmp_path: Path):
    """The cap is a work bound: a module larger than it is not slurped whole, and by design a
    marker sitting past the cap is not matched."""
    plugin = tmp_path / "huge"
    plugin.mkdir(parents=True)
    pad = "x" * (loader.SNIFF_MAX_CHARS + 4_096)
    (plugin / "__init__.py").write_text(pad + "\nregister_context_engine", encoding="utf-8")
    assert not loader.module_mentions_contract(plugin, "register_context_engine", "ContextEngine")


def test_bom_and_undecodable_bytes_do_not_break_the_sniff(tmp_path: Path):
    plugin = tmp_path / "bom"
    plugin.mkdir(parents=True)
    (plugin / "__init__.py").write_bytes(
        "\ufeff".encode("utf-8")
        + b"def register(ctx):\n    ctx.register_context_engine(None)  # trailing: \xff\xfe\n")
    assert loader.module_mentions_contract(plugin, "register_context_engine", "ContextEngine")


def test_cron_provider_registered_past_the_window_is_discovered(tmp_path: Path, monkeypatch):
    src = _write(tmp_path / "cron_documented", 9_000,
                 "def register(ctx):\n    ctx.register_cron_scheduler(None)\n")
    assert src.index("register_cron_scheduler") > 8_192
    from plugins.cron_providers import _is_cron_provider_dir

    assert _is_cron_provider_dir(tmp_path / "cron_documented")


def test_computer_use_provider_registered_past_the_window_is_discovered(tmp_path: Path):
    src = _write(tmp_path / "cu_documented", 9_000,
                 "def register(ctx):\n    ctx.register_computer_use_provider(None)\n")
    assert src.index("register_computer_use_provider") > 8_192
    from plugins.computer_use import _is_computer_use_dir

    assert _is_computer_use_dir(tmp_path / "cu_documented")


def test_memory_provider_registered_by_name_past_the_window_is_discovered(tmp_path: Path):
    """The shape that hid oh-my-hermes' provider: the marker only appears as text past 8 KB (a
    method-name string handed to a helper, a ``getattr`` base), so neither the old window nor
    the AST fallback saw it."""
    src = _write(tmp_path / "mem_documented", 9_000,
                 "_Base = getattr(object, 'MemoryProvider', object)\n"
                 "def register(ctx):\n    getattr(ctx, 'register_memory_provider')(_Base())\n")
    assert src.index("register_memory_provider") > 8_192
    from plugins.memory import _defines_memory_provider, _is_memory_provider_dir

    assert not _defines_memory_provider(tmp_path / "mem_documented")
    assert _is_memory_provider_dir(tmp_path / "mem_documented")
