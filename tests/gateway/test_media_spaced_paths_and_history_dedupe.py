"""Regression tests: spaced paths, GIS extensions, cross-turn dedupe plumbing,
and code-block-safe streaming display strip.

Covers the follow-up wave after PR #72170:

* #24032 — GIS extensions (.kmz/.kml/.geojson/.gpx) are deliverable, and
  unknown-extension paths containing spaces extract via the
  validation-gated progressive right-trim (``_spaced_path_candidates``).
* #16434 half — ``strip_media_directives_for_display`` (streaming path) no
  longer strips MEDIA tags out of fenced code blocks / inline-code examples;
  protected spans are a mask-locator, matching ``extract_media``.
* #53586 — ``_collect_history_media_paths`` also collects tags from
  assistant messages, and the post-stream delivery path filters against it.
"""

import os


from gateway.platforms.base import (
    BasePlatformAdapter,
)
from gateway.run_media_append import _collect_history_media_paths




class TestSpacedPaths:


    def test_spaced_path_followed_by_prose_keeps_prose(self, tmp_path):
        p = tmp_path / "my server.log"
        p.write_text("log line\n")
        media, cleaned = BasePlatformAdapter.extract_media(
            f"MEDIA:{p} is the log you asked for"
        )
        assert [os.path.realpath(x) for x, _ in media] == [os.path.realpath(str(p))]
        assert "is the log you asked for" in cleaned


    def test_forward_extension_stops_at_next_media_tag(self, tmp_path):
        a = tmp_path / "Caddyfile"
        b = tmp_path / "Dockerfile"
        a.write_text("localhost\n")
        b.write_text("FROM alpine\n")
        media, cleaned = BasePlatformAdapter.extract_media(
            f"MEDIA:{a} MEDIA:{b}"
        )
        got = sorted(os.path.realpath(x) for x, _ in media)
        assert got == sorted(
            [os.path.realpath(str(a)), os.path.realpath(str(b))]
        )
        assert "MEDIA:" not in cleaned


class TestStreamingDisplayStripCodeBlocks:
    def test_fenced_code_example_preserved(self, tmp_path):
        p = tmp_path / "real.pdf"
        p.write_text("x")
        text = f"Example:\n```\nMEDIA:{p}\n```\ndone MEDIA:{p}"
        out = BasePlatformAdapter.strip_media_directives_for_display(text)
        # The example inside the fence survives verbatim; the real tag outside
        # is stripped.
        assert f"MEDIA:{p}" in out
        assert out.count(f"MEDIA:{p}") == 1
        assert "```" in out


class TestSpacedExtensionAfterDot:
    """A model echoing a human document title splits the name from the extension with a space
    (``… (I9-2022). docx``). No tag regex matched it, so the file was never uploaded and the
    literal tag reached the chat with no log line at all."""

    def test_space_before_extension_delivers_the_file(self, tmp_path):
        p = tmp_path / "23. Breviar de calcul - Casa Balaj (I9-2022).docx"
        p.write_text("brecht\n")
        media, cleaned = BasePlatformAdapter.extract_media(
            f"Cap. MEDIA:{p.with_suffix('')}. docx"
        )
        assert [os.path.realpath(x) for x, _ in media] == [os.path.realpath(str(p))]
        assert "MEDIA:" not in cleaned
        assert cleaned.startswith("Cap.")

    def test_two_spaced_tags_on_one_line(self, tmp_path):
        docx = tmp_path / "22. Breviar (I9-2022).docx"
        pdf = tmp_path / "22. Breviar (I9-2022).pdf"
        docx.write_text("d")
        pdf.write_text("p")
        media, cleaned = BasePlatformAdapter.extract_media(
            f"MEDIA:{docx.with_suffix('')}. docx MEDIA:{pdf.with_suffix('')}. pdf"
        )
        assert sorted(os.path.realpath(x) for x, _ in media) == sorted(
            [os.path.realpath(str(docx)), os.path.realpath(str(pdf))]
        )
        assert "MEDIA:" not in cleaned

    def test_space_before_dot_delivers(self, tmp_path):
        target = tmp_path / "raport.docx"
        target.write_bytes(b"PK\x03\x04")
        media, cleaned = BasePlatformAdapter.extract_media(
            f"MEDIA:{tmp_path / 'raport'} .docx"
        )
        assert [os.path.realpath(p) for p, _ in media] == [os.path.realpath(str(target))]
        assert "MEDIA:" not in cleaned

    def test_spaced_tag_with_no_file_stays_visible(self, tmp_path):
        missing = tmp_path / "17. Nearsurat (I9-2022)"
        media, cleaned = BasePlatformAdapter.extract_media(f"MEDIA:{missing}. pdf")
        assert media == []
        assert "MEDIA:" in cleaned

    def test_display_strip_joins_the_extension(self, tmp_path):
        p = tmp_path / "23. Breviar (I9-2022).pdf"
        p.write_text("p")
        out = BasePlatformAdapter.strip_media_directives_for_display(
            f"Vezi breviarul. MEDIA:{p.with_suffix('')}. pdf"
        )
        assert "MEDIA:" not in out
        assert out.startswith("Vezi breviarul.")


class TestHistoryMediaDedupe:
    def test_assistant_message_tags_collected(self):
        history = [
            {"role": "user", "content": "make a chart"},
            {"role": "assistant", "content": "Done! MEDIA:/tmp/chart.png"},
            {"role": "user", "content": "thanks"},
        ]
        paths = _collect_history_media_paths(history)
        assert "/tmp/chart.png" in paths

    def test_quoted_spaced_home_path_is_collected_in_delivery_form(
        self,
        tmp_path,
        monkeypatch,
    ):
        monkeypatch.setenv("HOME", str(tmp_path))
        # On Windows os.path.expanduser("~") reads USERPROFILE, not HOME.
        monkeypatch.setenv("USERPROFILE", str(tmp_path))
        history = [
            {
                "role": "assistant",
                "content": 'MEDIA:"~/audio cache/old.ogg"',
            },
        ]

        paths = _collect_history_media_paths(history)

        assert os.path.expanduser("~/audio cache/old.ogg") in paths

    def test_empty_history_empty_set(self):
        assert _collect_history_media_paths([]) == set()
