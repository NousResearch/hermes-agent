"""``context.engine: <name>`` names the active engine, so an engine dropped into
``$HERMES_HOME/plugins/<name>/`` loads without a ``plugins.enabled`` entry and never trips the
"Context engine 'X' not found — falling back to built-in compressor" warning (#61839)."""

import logging
from pathlib import Path
from textwrap import dedent

_ENGINE_SRC = dedent('''
    from agent.context_engine import ContextEngine

    class Demo(ContextEngine):
        @property
        def name(self):
            return "ctx_demo"
        def update_from_response(self, usage):
            pass
        def should_compress(self, prompt_tokens=None):
            return False
        def compress(self, messages, current_tokens=None):
            return messages

    def register(ctx):
        ctx.register_context_engine(Demo())
''')


def test_user_installed_engine_is_selected_by_name(tmp_path: Path, monkeypatch, caplog):
    engine_dir = tmp_path / "plugins" / "ctx_demo"
    engine_dir.mkdir(parents=True)
    (engine_dir / "__init__.py").write_text(_ENGINE_SRC)
    (tmp_path / "plugins" / "notes").mkdir()  # unrelated user plugin: never treated as an engine
    (tmp_path / "plugins" / "notes" / "__init__.py").write_text("def register(ctx): pass\n")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    from agent.agent_init import _select_context_engine
    from plugins.context_engine import discover_context_engines, load_context_engine

    assert load_context_engine("notes") is None
    assert "ctx_demo" in {name for name, _, _ in discover_context_engines()}
    with caplog.at_level(logging.WARNING, logger="run_agent"):
        engine = _select_context_engine({"context": {"engine": "ctx_demo"}})
    assert engine is not None and engine.name == "ctx_demo"
    assert "not found" not in caplog.text


def test_user_installed_engine_with_long_docstring_is_found(
    tmp_path: Path, monkeypatch
):
    """Regression for #163966: discovery sniffed only the first 8 KB of ``__init__.py``,
    so an engine whose ``register_context_engine`` call sits below a long module
    docstring was invisible (``find_engine_dir`` returned None)."""
    prose = "documented engine notes. " * 400  # ~11 KB of module docstring
    engine_dir = tmp_path / "plugins" / "ctx_documented"
    engine_dir.mkdir(parents=True)
    (engine_dir / "__init__.py").write_text(
        '"""' + prose + '\n"""\n' + _ENGINE_SRC.replace("ctx_demo", "ctx_documented")
    )
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    from plugins.context_engine import (
        discover_context_engines,
        find_engine_dir,
        load_context_engine,
    )

    assert find_engine_dir("ctx_documented") == engine_dir
    assert "ctx_documented" in {name for name, _, _ in discover_context_engines()}
    engine = load_context_engine("ctx_documented")
    assert engine is not None and engine.name == "ctx_documented"
