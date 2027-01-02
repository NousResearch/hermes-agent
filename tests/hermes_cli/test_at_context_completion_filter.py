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


def test_every_completion_parses_back_to_the_path_it_names(tmp_path, monkeypatch):
    """Unquoted, ``@file:report (final).txt`` ended at the space and attached ``report`` (#180888)."""
    from agent.context_references import parse_context_references

    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    files = {"report", "report (final).txt", "it's (draft).txt", "a `b`.md", "notes.", "foo:10", "plain.py"}
    folders = {"my docs/", "my/", "(auth)/", "[id]/"}
    for name in files:
        (work / name).write_text("x")
    for name in folders:
        (work / name).mkdir()
    completer = SlashCommandCompleter()
    monkeypatch.setattr(completer, "_get_project_files", lambda: sorted(files))

    for word, kind, expected in (("@file:", "file", files), ("@folder:", "folder", folders), ("@", "file", files)):
        texts = [c.text for c in completer._context_completions(word) if c.text not in {"@diff", "@staged"}
                 and not c.text.endswith(":")]
        refs = [parse_context_references(text) for text in texts]
        assert all(len(ref) == 1 and ref[0].raw == text for ref, text in zip(refs, texts)), texts
        assert {(ref[0].kind, ref[0].target, ref[0].line_start) for ref in refs} == {
            (kind, path, None) for path in expected}
    # Typing on into these must keep listing, so they stay bare.
    assert {"@folder:(auth)/", "@folder:[id]/"} <= {c.text for c in completer._context_completions("@folder:")}
