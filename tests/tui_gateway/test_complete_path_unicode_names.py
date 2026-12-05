"""`@` completion matches names stored decomposed (NFD, as macOS writes them) against composed typing."""

from __future__ import annotations

import unicodedata

import pytest

from tui_gateway import server


@pytest.mark.parametrize("word, expected", [
    ("@résumé", "@file:Résumé.pdf"),          # fuzzy basename search
    ("@한글", "@file:한글문서.md"),              # Hangul stored as separate jamo
    ("@file:ébau", "@folder:Ébauches/"),      # directory listing prefix match
])
def test_composed_query_finds_decomposed_name(tmp_path, monkeypatch, word, expected):
    for name in ("Résumé.pdf", "한글문서.md"):
        (tmp_path / unicodedata.normalize("NFD", name)).write_text("x")
    (tmp_path / unicodedata.normalize("NFD", "Ébauches")).mkdir()
    monkeypatch.setattr(server, "_effective_terminal_backend", lambda: "local")

    resp = server.handle_request({"id": "1", "method": "complete.path",
                                  "params": {"word": unicodedata.normalize("NFC", word), "cwd": str(tmp_path)}})

    texts = [item["text"] for item in resp["result"]["items"]]
    # Offered under its on-disk spelling, so the inserted reference still opens the file.
    assert unicodedata.normalize("NFD", expected) in texts, texts
