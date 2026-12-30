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


def _engine_src_with_doc(doc_chars: int) -> str:
    """The same engine, front-loaded with a long prose docstring (what a documented user
    engine ships): the registration marker sits past byte ``doc_chars`` instead of near the top."""
    doc = ("faithful — full-read, low-loss context engine for Hermes Agent. "
           "WHAT IT DOES: it subclasses the built-in compressor and inherits all of its machinery. ")
    src = f'"""{doc * (doc_chars // len(doc) + 1)}\n"""\n{_ENGINE_SRC}'
    return src.replace('"ctx_demo"', '"ctx_documented"')


def test_engine_registered_past_the_sniff_window_is_still_discovered(tmp_path: Path, monkeypatch, caplog):
    """A user engine whose ``register_context_engine`` call sits past the first kilobytes of a long
    module docstring was invisible to discovery: the engine never loads and the user silently gets
    the built-in compressor behind ``context.engine: <name>``."""
    engine_dir = tmp_path / "plugins" / "ctx_documented"
    engine_dir.mkdir(parents=True)
    src = _engine_src_with_doc(9_000)
    (engine_dir / "__init__.py").write_text(src, encoding="utf-8")
    assert src.index("register_context_engine") > 8_192  # the whole point of the fixture
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    from agent.agent_init import _select_context_engine
    from plugins.context_engine import discover_context_engines, load_context_engine

    assert "ctx_documented" in {name for name, _, _ in discover_context_engines()}
    assert load_context_engine("ctx_documented") is not None
    with caplog.at_level(logging.WARNING, logger="run_agent"):
        engine = _select_context_engine({"context": {"engine": "ctx_documented"}})
    assert engine is not None and engine.name == "ctx_documented"
    assert "not found" not in caplog.text


def test_non_engine_user_plugin_dir_is_still_skipped(tmp_path: Path, monkeypatch):
    """The sniff may read more of the file, but an unrelated user plugin (no engine contract in
    its source at all) must never be offered as a context engine."""
    engine_dir = tmp_path / "plugins" / "notes"
    engine_dir.mkdir(parents=True)
    (engine_dir / "__init__.py").write_text(
        '"""' + ("release notes for the notes plugin. " * 400) + '\n"""\n\n'
        "def register(ctx):\n    ctx.register_command('/notes', lambda *a: None)\n",
        encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    from plugins.context_engine import load_context_engine

    assert load_context_engine("notes") is None
    assert "notes" not in {name for name, _, _ in __import__("plugins.context_engine", fromlist=["x"]).discover_context_engines()}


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
