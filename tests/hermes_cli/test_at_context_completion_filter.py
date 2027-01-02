"""Regression test: `@folder:` completion must only surface directories and
`@file:` must only surface regular files.

Reported during TUI v2 blitz testing: typing `@folder:` showed .dockerignore,
.env, .gitignore, etc. alongside the actual directories because the path-
completion branch yielded every entry regardless of the explicit prefix, and
auto-switched the completion kind based on `is_dir`. That defeated the user's
explicit choice and rendered the `@folder:` / `@file:` prefixes useless for
filtering.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from hermes_cli.commands_completion import SlashCommandCompleter


def _run(tmp_path: Path, word: str) -> list[tuple[str, str]]:
    (tmp_path / "readme.md").write_text("x")
    (tmp_path / ".env").write_text("x")
    (tmp_path / "src").mkdir()
    (tmp_path / "docs").mkdir()

    completer = SlashCommandCompleter.__new__(SlashCommandCompleter)
    completions: Iterable = completer._context_completions(word)

    return [(c.text, c.display_meta) for c in completions if c.text.startswith(("@file:", "@folder:"))]


def test_at_folder_only_yields_directories(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    texts = [t for t, _ in _run(tmp_path, "@folder:")]

    assert all(t.startswith("@folder:") for t in texts), texts
    assert any(t == "@folder:src/" for t in texts)
    assert any(t == "@folder:docs/" for t in texts)
    assert not any(t == "@folder:readme.md" for t in texts)
    assert not any(t == "@folder:.env" for t in texts)






def test_composed_query_finds_decomposed_names(tmp_path, monkeypatch):
    """macOS stores many names decomposed (NFD); keyboards type them composed (NFC)."""
    import unicodedata

    monkeypatch.chdir(tmp_path)
    (tmp_path / unicodedata.normalize("NFD", "Résumé.pdf")).write_text("x")
    completer = SlashCommandCompleter()

    for word in ("@file:résu", "@résumé"):
        texts = [c.text for c in completer._context_completions(unicodedata.normalize("NFC", word))]
        assert unicodedata.normalize("NFD", "@file:Résumé.pdf") in texts, (word, texts)


def test_at_file_bare_without_colon_lists_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    texts = [t for t, _ in _run(tmp_path, "@file")]

    assert any(t == "@file:readme.md" for t in texts), texts
    assert not any(t == "@file:src/" for t in texts)


def test_file_completion_quotes_a_path_with_a_space(tmp_path, monkeypatch):
    """A chosen completion must stay one reference. Unquoted, `@file:report (final).txt` ended at
    the space, so the wrong file ("report") was attached and the tail stranded as text."""
    from agent.context_references import parse_context_references

    monkeypatch.chdir(tmp_path)
    (tmp_path / "report (final).txt").write_text("x")
    (tmp_path / "report").write_text("x")
    completer = SlashCommandCompleter()

    texts = [c.text for c in completer._context_completions("@file:re")]

    assert "@file:`report (final).txt`" in texts, texts
    assert "@file:report" in texts, texts
    refs = parse_context_references("@file:`report (final).txt`")
    assert [(r.kind, r.target) for r in refs] == [("file", "report (final).txt")]


def test_folder_completion_quotes_with_the_trailing_slash_inside(tmp_path, monkeypatch):
    """`/` belongs inside the quotes: outside, the parser ends the value at the closing quote and
    leaves a stray `/` in the message."""
    from agent.context_references import parse_context_references

    monkeypatch.chdir(tmp_path)
    (tmp_path / "my docs").mkdir()
    completer = SlashCommandCompleter()

    texts = [c.text for c in completer._context_completions("@folder:my")]

    assert "@folder:`my docs/`" in texts, texts
    refs = parse_context_references("@folder:`my docs/`")
    assert [(r.kind, r.target) for r in refs] == [("folder", "my docs/")]


def test_fuzzy_at_completion_quotes_a_path_with_a_space(monkeypatch):
    """The bare `@query` branch (fuzzy project files) inserts the same `@file:` shape."""
    completer = SlashCommandCompleter()
    monkeypatch.setattr(completer, "_get_project_files", lambda: ["report (final).txt"])

    texts = [c.text for c in completer._context_completions("@report")]

    assert texts == ["@file:`report (final).txt`"], texts


def test_folder_completion_keeps_paren_and_bracket_dirs_browsable(tmp_path, monkeypatch):
    """No-space paren/bracket folders stay unquoted so typing on after a pick still completes."""
    from agent.context_references import parse_context_references

    monkeypatch.chdir(tmp_path)
    (tmp_path / "app" / "(auth)" / "login").mkdir(parents=True)
    (tmp_path / "app" / "(auth)" / "logout").mkdir(parents=True)
    (tmp_path / "app" / "[id]" / "edit").mkdir(parents=True)
    (tmp_path / "app" / "[id]" / "search").mkdir(parents=True)
    completer = SlashCommandCompleter()

    assert [c.text for c in completer._context_completions("@folder:app/")] == [
        "@folder:app/(auth)/",
        "@folder:app/[id]/",
    ]
    assert [c.text for c in completer._context_completions("@folder:app/(auth)/")] == [
        "@folder:app/(auth)/login/",
        "@folder:app/(auth)/logout/",
    ]
    assert [c.text for c in completer._context_completions("@folder:app/(auth)/lo")] == [
        "@folder:app/(auth)/login/",
        "@folder:app/(auth)/logout/",
    ]
    assert [c.text for c in completer._context_completions("@folder:app/[id]/se")] == [
        "@folder:app/[id]/search/",
    ]
    # Manually quoted completed folders still unwrap and browse their children.
    assert [c.text for c in completer._context_completions("@folder:`app/(auth)/`")] == [
        "@folder:app/(auth)/login/",
        "@folder:app/(auth)/logout/",
    ]
    refs = parse_context_references("@folder:app/(auth)/login/")
    assert [(r.kind, r.target) for r in refs] == [("folder", "app/(auth)/login/")]


def test_file_completion_quotes_only_unparseable_values_and_preserves_literal_backticks(tmp_path, monkeypatch):
    from agent.context_references import parse_context_references

    monkeypatch.chdir(tmp_path)
    (tmp_path / "it's.txt").write_text("x")
    (tmp_path / "it's (draft).txt").write_text("x")
    (tmp_path / "notes").write_text("WRONG")
    (tmp_path / "notes.").write_text("RIGHT")
    (tmp_path / "notes?").write_text("RIGHT")
    (tmp_path / "foo:10").write_text("RIGHT")
    (tmp_path / "weird").mkdir()
    (tmp_path / "`weird`" / "inner").mkdir(parents=True)
    completer = SlashCommandCompleter()

    file_texts = [c.text for c in completer._context_completions("@file:it")]
    assert "@file:it's.txt" in file_texts, file_texts
    assert "@file:`it's (draft).txt`" in file_texts, file_texts
    assert [(r.kind, r.target) for r in parse_context_references("@file:it's.txt")] == [("file", "it's.txt")]
    assert [(r.kind, r.target) for r in parse_context_references("@file:`it's (draft).txt`")] == [
        ("file", "it's (draft).txt")
    ]

    note_texts = [c.text for c in completer._context_completions("@file:no")]
    assert "@file:`notes.`" in note_texts, note_texts
    assert "@file:`notes?`" in note_texts, note_texts
    assert [(r.kind, r.target) for r in parse_context_references("@file:`notes.`")] == [("file", "notes.")]
    assert [(r.kind, r.target) for r in parse_context_references("@file:`notes?`")] == [("file", "notes?")]

    line_texts = [c.text for c in completer._context_completions("@file:foo")]
    assert "@file:`foo:10`" in line_texts, line_texts
    refs = parse_context_references("@file:`foo:10`")
    assert [(r.kind, r.target, r.line_start) for r in refs] == [("file", "foo:10", None)]

    dir_texts = [c.text for c in completer._context_completions("@folder:`")]
    assert dir_texts == ['@folder:"`weird`/"'], dir_texts
    assert [c.text for c in completer._context_completions('@folder:"`weird`/"')] == [
        '@folder:"`weird`/inner/"',
    ]
    # Hand-typed `@folder:`weird`` (no trailing `/` inside quotes) still matches the literal dir.
    assert [c.text for c in completer._context_completions("@folder:`weird`")] == [
        '@folder:"`weird`/"',
    ]
