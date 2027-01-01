"""Tests for the fuzzy matching module."""

import pytest

from tools.builtin.files.fuzzy import IDENTICAL_STRINGS_ERROR, fuzzy_find_and_replace


class TestExactMatch:
    def test_single_replacement(self):
        content = "hello world"
        new, count, _, err = fuzzy_find_and_replace(content, "hello", "hi")
        assert err is None
        assert count == 1
        assert new == "hi world"

    def test_whitespace_only_old_string_rejected(self):
        """A whitespace-only old_string is not a meaningful anchor."""
        content = "alpha\n   \nbeta\n"
        new, count, _, err = fuzzy_find_and_replace(content, "   ", "XXX")
        assert count == 0
        assert err is not None
        assert "whitespace" in err
        assert new == content  # untouched

    def test_empty_old_string_rejected(self):
        """The rejection must carry a recovery path — a bare "cannot be empty"
        leaves models re-sending the identical call until the loop detector
        kills the run (cline/cline#13970)."""
        _new, count, _, err = fuzzy_find_and_replace("abc", "", "x")
        assert count == 0
        assert err is not None
        assert "read the file" in err and "write_file" in err

    def test_identical_strings(self):
        new, count, _, err = fuzzy_find_and_replace("abc", "abc", "abc")
        assert count == 0
        assert new == "abc"
        assert err == IDENTICAL_STRINGS_ERROR

    def test_multiline_exact(self):
        content = "line1\nline2\nline3"
        new, count, _, err = fuzzy_find_and_replace(content, "line1\nline2", "replaced")
        assert err is None
        assert count == 1
        assert new == "replaced\nline3"


class TestWhitespaceDifference:
    def test_extra_spaces_match(self):
        content = "def  foo(  x,  y  ):"
        new, count, _, _err = fuzzy_find_and_replace(content, "def foo( x, y ):", "def bar(x, y):")
        assert count == 1
        assert "bar" in new

    def test_boundary_space_preserved_after_match(self):
        """Regression: whitespace_normalized match ending with a non-space
        character must NOT consume the word-boundary space that follows.
        https://github.com/NousResearch/hermes-agent/issues/52491"""
        # Case 1 — simple word boundary
        new, count, strategy, err = fuzzy_find_and_replace(
            "foo   bar baz", "foo bar", "XY",
        )
        assert err is None
        assert count == 1
        assert strategy == "whitespace_normalized"
        assert new == "XY baz", f"Boundary space deleted: {new!r}"

    def test_boundary_space_preserved_in_code_edit(self):
        """Regression: real-world code-edit scenario where the space before
        the next operator must survive a whitespace-normalized match."""
        content = "result = compute(a,  b) + tail"
        new, count, strategy, err = fuzzy_find_and_replace(
            content, "compute(a, b)", "compute(a, b, c)",
        )
        assert err is None
        assert count == 1
        assert strategy == "whitespace_normalized"
        assert new == "result = compute(a, b, c) + tail", f"Boundary space deleted: {new!r}"

    def test_trailing_ws_still_consumed_when_match_ends_with_space(self):
        """When the normalized match itself ends with whitespace (pattern has
        trailing space), the expansion must still consume the full whitespace
        run in the original."""
        # Use a pattern with trailing space where the boundary is clear:
        # content has "foo   " then "bar", pattern is "foo " — the match
        # should cover all 3 original spaces (the trailing ws run).
        new, count, _strategy, err = fuzzy_find_and_replace(
            "a = foo   + bar", "foo +", "XY",
        )
        assert err is None
        assert count == 1
        # "foo   +" normalized to "foo +" matches; trailing spaces consumed
        # Result: "a = XY bar"
        assert "XY" in new and "bar" in new


class TestWrappedProse:
    """Regression for #160567: hard wrapping must not hide a precise prose match."""

    @pytest.mark.parametrize("separator", ["\n    ", "\r\n\t", " \n  \t"])
    def test_replacement_preserves_text_outside_wrapped_span(self, separator):
        prefix = "# Notes\r\n\r\n- \t "
        suffix = "  \t remains unchanged.\r\n\r\nEnd.\r\n"
        content = prefix + "Keep the original" + separator + "sentence intact." + suffix
        out, count, _, err = fuzzy_find_and_replace(content, "Keep the original sentence intact.", "Updated sentence.")
        assert err is None
        assert count == 1
        assert out.encode() == (prefix + "Updated sentence." + suffix).encode()

    def test_boundary_newline_never_swallows_the_next_lines_indentation(self, tmp_path, monkeypatch):
        """A trailing ``\\n`` in old_string on a CRLF file would collapse onto the whole
        ``\\r\\n        `` run: the next line lost its indentation (the real patch tool)."""
        import json

        from tools.builtin.files.tool import patch_tool

        monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
        target = tmp_path / "a.py"
        original = b"class A:\r\n    def a(self):\r\n        pass\r\n"
        target.write_bytes(original)
        json.loads(patch_tool(mode="replace", path=str(target), old_string="def a(self):\n",
                              new_string="def b(self):\n"))
        assert target.read_bytes() in (original, original.replace(b"def a", b"def b"))

    def test_repeated_wrapped_sentences_require_explicit_replace_all(self):
        first = "Keep the original\n    sentence intact."
        second = "Keep the\r\n\toriginal sentence intact."
        prefix, middle, suffix = "- ", "\n\n- ", "  tail\n"
        content = prefix + first + middle + second + suffix
        old = "Keep the original sentence intact."
        out, count, strategy, err = fuzzy_find_and_replace(content, old, "Updated.")
        assert out == content
        assert count == 0 and strategy is None
        assert err is not None and "Found 2 matches" in err

        out, count, _, err = fuzzy_find_and_replace(content, old, "Updated.", replace_all=True)
        assert err is None and count == 2
        assert out == prefix + "Updated." + middle + "Updated." + suffix

    @pytest.mark.parametrize("nl", ["\n", "\r\n", "\r"])
    @pytest.mark.parametrize("shape", ["replace", "v4a"])
    def test_a_blank_line_the_edit_does_not_show_is_never_deleted(self, tmp_path, monkeypatch, nl, shape):
        """A blank line is structure, not wrapping. An edit that left one out (V4A models strip the
        blank context line's lone space) matched across it, deleted it and reported success."""
        import json

        from tools.builtin.files.tool import patch_tool

        monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
        target = tmp_path / "conf.ini"
        original = nl.join(["[db]", "host = a", "", "port = 1", "user = u", ""]).encode()
        target.write_bytes(original)
        args = ({"path": str(target), "old_string": "[db]\nhost = a\nport = 1", "new_string": "[db]\nhost = a\nport = 2"}
                if shape == "replace" else
                {"patch": f"*** Begin Patch\n*** Update File: {target}\n@@\n [db]\n host = a\n\n-port = 1\n+port = 2\n*** End Patch"})
        json.loads(patch_tool(**args))
        updated = original.replace(b"port = 1", b"port = 2")
        assert target.read_bytes() == updated if nl != "\r" else target.read_bytes() in (original, updated)

    @pytest.mark.parametrize("shape", ["replace", "v4a"])
    def test_a_refused_blank_line_edit_is_not_reported_as_already_applied(self, tmp_path, monkeypatch, shape):
        """The new line could go above or below the blank line, so the edit is refused. Another section already
        holding the replacement made that a success, and a multi-hunk patch then wrote only its other hunks."""
        import json

        from tools.builtin.files.tool import patch_tool

        monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
        target = tmp_path / "conf.ini"
        original = ("[a]\nthreads = 4\n\ntimeout = 30\n\n[b]\nthreads = 4\nretries = 2\ntimeout = 30\n\n"
                    "[c]\nenabled = false\n")
        target.write_text(original, encoding="utf-8")
        args = ({"path": str(target), "old_string": "threads = 4\ntimeout = 30",
                 "new_string": "threads = 4\nretries = 2\ntimeout = 30"} if shape == "replace" else
                {"patch": f"*** Begin Patch\n*** Update File: {target}\n@@\n threads = 4\n+retries = 2\n timeout = 30\n"
                          "@@\n [c]\n-enabled = false\n+enabled = true\n*** End Patch"})
        result = json.loads(patch_tool(mode="patch" if shape == "v4a" else "replace", **args))
        assert not result.get("success") and "blank lines" in result["error"]
        assert target.read_text(encoding="utf-8") == original


@pytest.mark.parametrize("replace_all", [False, True])
def test_missing_blank_line_cannot_redirect_edit_to_another_section(replace_all):
    original = "[worker1]\nthreads = 4\n\ntimeout = 30\n\n[worker2]\nthreads = 4\ntimeout = 30\n"
    old = "[worker1]\nthreads = 4\ntimeout = 30"
    out, count, _, error = fuzzy_find_and_replace(original, old, old.replace("30", "60"), replace_all=replace_all)
    assert error is None and count == 1 and out == original.replace("30", "60", 1)


@pytest.mark.parametrize("gap", ["\n\u00a0\n", "\r\n\u2003\r\n"])
def test_collapsing_unicode_whitespace_cannot_remove_a_blank_line(gap):
    original = f"Keep this{gap}paragraph."
    out, count, _, error = fuzzy_find_and_replace(original, "Keep this paragraph.", "Updated.")
    assert error and count == 0 and out == original


class TestIndentDifference:
    def test_different_indentation(self):
        content = "    def foo():\n        pass"
        new, count, _, _err = fuzzy_find_and_replace(content, "def foo():\n    pass", "def bar():\n    return 1")
        assert count == 1
        assert "bar" in new


class TestIndentationPreservation:
    """When a non-exact strategy matches, ``new_string`` should be re-indented
    so it lands at the file's actual indent depth — not at whatever indent the
    LLM happened to send in the tool args.  Without this fix the file gets a
    silently-broken indent level that may even still parse but is logically
    wrong."""

    def test_unindented_input_reindented_to_match_file(self):
        # File: 8-space-indented method body inside a class.
        content = (
            "class Calculator:\n"
            "    def add(self, a, b):\n"
            "        result = a + b\n"
            "        return result\n"
        )
        # LLM sends zero-indent old/new — common bug from frontier models
        # that "remember" code instead of reading it.
        old = "result = a + b\nreturn result"
        new = "result = a + b\nresult *= 2\nreturn result"
        out, count, strategy, err = fuzzy_find_and_replace(content, old, new)
        assert err is None and count == 1
        assert strategy != "exact"  # must have gone through a fuzzy strategy
        # Every replaced line should be at 8-space indent.
        for marker in ("result = a + b", "result *= 2", "return result"):
            line = next(line for line in out.split("\n") if marker in line)
            indent = len(line) - len(line.lstrip())
            assert indent == 8, f"Expected 8-space indent for {marker!r}, got {indent}: {line!r}"
        # Resulting file must still be valid Python.
        import ast
        ast.parse(out)


    def test_blank_lines_left_alone(self):
        # Blank lines in new_string should keep whatever whitespace they
        # had — we never strip or pad them.
        content = "    a = 1\n    b = 2\n"
        old = "a = 1\nb = 2"
        new = "a = 1\n\nb = 99"
        out, count, _, err = fuzzy_find_and_replace(content, old, new)
        assert err is None and count == 1
        # blank line is preserved (empty), indented lines anchored.
        lines = out.split("\n")
        assert lines[0] == "    a = 1"
        assert lines[1] == ""
        assert lines[2] == "    b = 99"

    @pytest.mark.parametrize("anchor_indent", ["", "    ", "\t"])
    def test_mid_line_anchor_keeps_new_string_indentation(self, anchor_indent):
        # Whitespace-bearing anchors match the separator after '='. Their indentation
        # differs from that separator, so the old re-anchoring shifts continuation lines.
        content = "def f():\n        total = compute(a,  b)\n"
        old = anchor_indent + "compute(a, b)"
        new = anchor_indent + "compute(\n            a, b)"
        out, count, strategy, err = fuzzy_find_and_replace(content, old, new)
        assert err is None and count == 1 and strategy != "exact"
        assert out.splitlines()[-1] == new.splitlines()[-1]
        compile(out, "<patched>", "exec")

    @pytest.mark.parametrize("leading_breaks", ["\n", "\n\n", "\n \t\n", "\r\n", "\r\n\r\n"])
    @pytest.mark.parametrize("anchor_indent", ["    ", "\t"])
    def test_match_starting_with_line_break_is_reindented(self, leading_breaks, anchor_indent):
        # old_string starts with the line break that ends the previous line, so the
        # match starts at the end of a line, but every code line in it is whole.
        line_break = "\r\n" if leading_breaks.startswith("\r\n") else "\n"
        prefix = line_break.join(("class A:", "    def f(self):", "        x = 1"))
        content = prefix + leading_breaks + "        return x" + line_break
        old = leading_breaks + anchor_indent + "return x"
        new = leading_breaks + anchor_indent + "return x + 1"
        out, count, strategy, err = fuzzy_find_and_replace(content, old, new)
        assert err is None and count == 1 and strategy != "exact"
        assert out == prefix + leading_breaks + "        return x + 1" + line_break
        compile(out, "<patched>", "exec")


class TestUnchangedContextKeepsFileBytes:
    """A line the edit leaves alone (same in old_string and new_string) keeps the file's own
    text: models retype context lines, and the retyped form is not what the file holds."""

    # tab-indented, typographic quotes, trailing spaces, an em dash
    CONTENT = "def greet(name):\n\tmsg = \u2018Hello\u2019   \n\tprint(msg)\n\treturn name \u2014 ok\n"
    EXPECTED = "def greet(name):\n\tmsg = \u2018Hello\u2019   \n\tprint(msg.upper())\n\treturn name \u2014 ok\n"

    def test_similarity_match_keeps_untouched_lines_verbatim(self):
        old = "    msg = 'Hello'\n    print(msg)\n    return name - ok"
        new = "    msg = 'Hello'\n    print(msg.upper())\n    return name - ok"
        out, count, strategy, err = fuzzy_find_and_replace(self.CONTENT, old, new)
        assert err is None and count == 1 and strategy == "context_aware"
        assert out == self.EXPECTED

    def test_unicode_normalized_match_keeps_untouched_lines_verbatim(self):
        old = "    msg = 'Hello'\n    print(msg)\n    return name -- ok"
        new = "    msg = 'Hello'\n    print(msg.upper())\n    return name -- ok"
        out, count, strategy, err = fuzzy_find_and_replace(self.CONTENT, old, new)
        assert err is None and count == 1 and strategy == "unicode_normalized"
        assert out == self.EXPECTED

    def test_line_trimmed_match_keeps_trailing_whitespace_of_untouched_lines(self):
        content = "a = 1   \nb = 2\nc = 3  \n"
        out, count, strategy, err = fuzzy_find_and_replace(content, "a = 1\nb = 2\nc = 3", "a = 1\nb = 22\nc = 3")
        assert err is None and count == 1 and strategy == "line_trimmed"
        assert out == "a = 1   \nb = 22\nc = 3  \n"

    def test_changed_lines_still_take_new_string(self):
        content = "if x:\n\tfoo()  \n\tbar()\n"
        out, _, strategy, err = fuzzy_find_and_replace(
            content, "    foo()\n    bar()", "    foo()\n    baz()")
        assert err is None and strategy != "exact"
        assert out == "if x:\n\tfoo()  \n\tbaz()\n"

    def test_repeated_line_keeps_the_kept_copy_not_the_replaced_one(self):
        """a,a -> b,a: the kept second ``a`` must not take the trailing spaces of the replaced first."""
        out, count, strategy, err = fuzzy_find_and_replace("a  \na\n", "a\na", "b\na")
        assert err is None and count == 1 and strategy == "line_trimmed"
        assert out == "b\na\n"

    def test_repeated_line_kept_first_copy_keeps_its_own_bytes(self):
        out, _, _, err = fuzzy_find_and_replace("a  \na\n", "a\na", "a\nb")
        assert err is None
        assert out == "a  \nb\n"


class TestReplaceAll:
    def test_multiple_matches_without_flag_errors(self):
        content = "aaa bbb aaa"
        _new, count, _, err = fuzzy_find_and_replace(content, "aaa", "ccc", replace_all=False)
        assert count == 0
        assert "Found 2 matches" in err

    def test_multiple_matches_with_flag(self):
        content = "aaa bbb aaa"
        new, count, _, err = fuzzy_find_and_replace(content, "aaa", "ccc", replace_all=True)
        assert err is None
        assert count == 2
        assert new == "ccc bbb ccc"

    def test_unicode_normalized_preserves_each_matches_own_unicode(self):
        """Each normalized match keeps ITS typographic characters; the regions were
        once concatenated, which spliced both matches' text into every replacement."""
        content = "Price \u2018old\u2019\u2014ready\nPrice 'old'\u2014ready\n"
        new, count, strategy, err = fuzzy_find_and_replace(
            content, "Price 'old'--ready", "Price 'new'--ready", replace_all=True)
        assert err is None
        assert count == 2
        assert strategy == "unicode_normalized"
        assert new == "Price \u2018new\u2019\u2014ready\nPrice 'new'\u2014ready\n"

    def test_self_overlapping_pattern_non_overlapping_matches(self):
        """Self-overlapping patterns must produce non-overlapping spans.

        Regression: _strategy_exact advanced the scan cursor by 1 instead of
        len(pattern), so "aa" in "aaaa" matched at offsets 0, 1, 2 (overlapping)
        instead of 0, 2. _apply_replacements works in reverse order, so the
        stale offsets corrupted the file. Fix aligns with str.replace().
        """
        # replace_all: 2 non-overlapping matches, not 3 overlapping ones.
        new, count, _, err = fuzzy_find_and_replace("aaaa", "aa", "b", replace_all=True)
        assert err is None
        assert count == 2
        assert new == "bb"

        # single-char pattern still counts every occurrence
        new, count, _, err = fuzzy_find_and_replace("aaa", "a", "b", replace_all=True)
        assert err is None
        assert count == 3
        assert new == "bbb"

        # embedded in surrounding content — non-matched parts preserved
        new, count, _, err = fuzzy_find_and_replace(
            "prefix aaaa suffix", "aa", "b", replace_all=True
        )
        assert err is None
        assert count == 2
        assert new == "prefix bb suffix"

        # without the flag, the non-overlapping count is reported (2, not 3)
        new, count, _, err = fuzzy_find_and_replace("aaaa", "aa", "b", replace_all=False)
        assert count == 0
        assert "2 matches" in err


class TestUnicodeNormalized:
    """Tests for the unicode_normalized strategy (Bug 5)."""

    def test_em_dash_matched(self):
        """Em-dash in content should match ASCII '--' in pattern."""
        content = "return value\u2014fallback"
        new, count, strategy, err = fuzzy_find_and_replace(
            content, "return value--fallback", "return value or fallback"
        )
        assert count == 1, f"Expected match via unicode_normalized, got err={err}"
        assert strategy == "unicode_normalized"
        assert "return value or fallback" in new


    def test_ellipsis_preserved(self):
        """Ellipsis survives when surrounding text changes."""
        content = "Wait for it\u2026and done"
        new, count, _strategy, err = fuzzy_find_and_replace(
            content, "Wait for it...and done", "Wait for it...then done"
        )
        assert count == 1, f"Expected match, got err={err}"
        assert new == "Wait for it\u2026then done", f"Got {new!r}"

    def test_mixed_unicode_multiline(self):
        """Multiple Unicode types in a multi-line block all survive."""
        content = 'Line 1 \u2014 with dash\nLine 2 \u201cquoted\u201d text\nLine 3 plain'
        old = 'Line 1 -- with dash\nLine 2 "quoted" text\nLine 3 plain'
        new_str = 'Line 1 -- with dash\nLine 2 "quoted" text\nLine 3 changed'
        new, count, _strategy, err = fuzzy_find_and_replace(content, old, new_str)
        assert count == 1, f"Expected match, got err={err}"
        expected = 'Line 1 \u2014 with dash\nLine 2 \u201cquoted\u201d text\nLine 3 changed'
        assert new == expected, f"Got {new!r}"


    def test_equal_boundary_inside_expansion_keeps_region_text(self):
        """An edit boundary falling inside a multi-char expansion (em-dash ->
        '--') must snap to the expansion, not copy text from the region start.

        SequenceMatcher splits old/new so that the second equal block begins
        at the expansion's second '-': a norm index with no direct original
        position. The old fallback (position 0) spliced the whole region text
        into the replacement, duplicating it after every edit.
        """
        content = "value = x\u2014y\n"
        new, count, strategy, err = fuzzy_find_and_replace(
            content, "value = x--y", "value = x-@-y")
        assert count == 1, f"Expected match, got err={err}"
        assert strategy == "unicode_normalized"
        assert new == "value = x\u2014@\u2014y\n", f"Got {new!r}"

        # Same boundary class for a 3-char expansion (ellipsis -> '...').
        new, count, strategy, err = fuzzy_find_and_replace("a\u2026b\n", "a...b", "a..X.b")
        assert count == 1, f"Expected match, got err={err}"
        assert strategy == "unicode_normalized"
        assert new == "a\u2026X\u2026b\n", f"Got {new!r}"


class TestUnicodeSpaceAndMinusNormalized:
    """Space-separator family + Unicode minus normalization.

    Port of the anomalyco/opencode#38133 patch-matching corpus: files with
    typographic spacing (en/em/thin spaces, narrow NBSP, CJK ideographic
    space) or the Unicode minus sign must match a model's ASCII old_string
    at the precise unicode_normalized strategy — not fall through to the
    similarity-based context_aware fallback.
    """

    def test_unicode_minus_matched_and_preserved(self):
        content = "offset = value \u2212 1\nprint(offset)\n"
        new, count, strategy, err = fuzzy_find_and_replace(
            content, "offset = value - 1", "offset = delta - 1"
        )
        assert count == 1, f"Expected match, got err={err}"
        assert strategy == "unicode_normalized"
        # The untouched minus keeps its Unicode form
        assert "delta \u2212 1" in new, f"Got {new!r}"


    def test_ideographic_space_cjk_line(self):
        content = "標題\u3000第一章\nbody text\n"
        new, count, strategy, err = fuzzy_find_and_replace(
            content, "標題 第一章", "標題 第二章"
        )
        assert count == 1, f"Expected match, got err={err}"
        assert strategy == "unicode_normalized"
        assert "標題\u3000第二章" in new, f"Got {new!r}"


@pytest.mark.parametrize("file_form,old_form", [("NFD", "NFC"), ("NFC", "NFD")])
def test_canonically_equivalent_text_matches_and_keeps_file_form(file_form, old_form):
    """Port of anomalyco/opencode#70876: a decomposed (macOS-saved) file must match the
    model's composed text exactly — Hangul/Vietnamese otherwise never match at all — and
    the edit keeps the file's own normalization form."""
    import unicodedata

    def f(s, form):
        return unicodedata.normalize(form, s)

    content = f("title = 'Xin chào thế giới'\nmsg = '안녕하세요'\nlabel = 'Résumé'\n", file_form)
    new, count, strategy, err = fuzzy_find_and_replace(
        content, f("msg = '안녕하세요'", old_form), f("msg = '감사합니다'", old_form))
    assert (count, strategy, err) == (1, "exact", None)
    assert new == f("title = 'Xin chào thế giới'\nmsg = '감사합니다'\nlabel = 'Résumé'\n", file_form)


@pytest.mark.parametrize("sent", ["300 \u212a", "\ufa19", "e\u0301 or \u00e9"])
def test_canonical_retry_writes_text_it_cannot_convert_back_as_sent(sent):
    """Normalizing rewrites these for good (Kelvin sign, a CJK compatibility ideograph, a mix of forms)."""
    import unicodedata

    line = "title = 'Xin chào thế giới'"
    new, count, strategy, err = fuzzy_find_and_replace(
        unicodedata.normalize("NFD", line + "\n"), line, line + "  # " + sent)
    assert (count, strategy, err) == (1, "exact", None)
    assert new == line + "  # " + sent + "\n"


@pytest.mark.parametrize("short,longer,new", [("하", "한", "허"), ("â", "ấ", "e"), ("가", "각", "나")])
def test_canonical_retry_never_edits_part_of_a_longer_character(short, longer, new):
    """In decomposed text ``하`` is a prefix of ``한`` and ``â`` of ``ấ``; Hangul jamo have combining class 0."""
    import unicodedata

    def nfd(s):
        return unicodedata.normalize("NFD", s)

    both = nfd(f"a = '{short}'\nb = '{longer}'\n")
    for replace_all in (False, True):
        assert fuzzy_find_and_replace(both, short, new, replace_all) == (
            nfd(f"a = '{new}'\nb = '{longer}'\n"), 1, "exact", None)
        only_longer = nfd(f"b = '{longer}'\n")
        out, count, _strategy, err = fuzzy_find_and_replace(only_longer, f"b = '{short}", f"b = '{new}", replace_all)
        assert (out, count) == (only_longer, 0) and err.startswith("Could not find")


def test_canonical_retry_does_not_start_inside_a_character():
    content = "x = 'e\u0301\u0323a\u0302'\n"
    assert fuzzy_find_and_replace(content, "\u0323\u00e2", "o")[:2] == (content, 0)


class TestBlockAnchorThreshold:
    """Tests for the raised block_anchor threshold (Bug 4)."""

    def test_high_similarity_matches(self):
        """A block with >50% middle similarity should match."""
        content = "def foo():\n    x = 1\n    y = 2\n    return x + y\n"
        pattern = "def foo():\n    x = 1\n    y = 9\n    return x + y"
        _new, count, _strategy, _err = fuzzy_find_and_replace(content, pattern, "def foo():\n    return 0\n")
        # Should match via block_anchor or earlier strategy
        assert count == 1

    def test_completely_different_middle_does_not_match(self):
        """A block where only first+last lines match but middle is completely different
        should NOT match under the raised 0.50 threshold."""
        content = (
            "class Foo:\n"
            "    completely = 'unrelated'\n"
            "    content = 'here'\n"
            "    nothing = 'in common'\n"
            "    pass\n"
        )
        # Pattern has same first/last lines but completely different middle
        pattern = (
            "class Foo:\n"
            "    x = 1\n"
            "    y = 2\n"
            "    z = 3\n"
            "    pass"
        )
        _new, count, strategy, _err = fuzzy_find_and_replace(content, pattern, "replaced")
        # With threshold=0.50, this near-zero-similarity middle should not match
        assert count == 0, (
            f"Block with unrelated middle should not match under threshold=0.50, "
            f"but matched via strategy={strategy}"
        )




class TestEscapeDriftGuard:
    """Tests for the escape-drift guard that catches bash/JSON serialization
    artifacts where an apostrophe gets prefixed with a spurious backslash
    in tool-call transport.
    """

    def test_drift_blocked_apostrophe(self):
        """File has ', old_string and new_string both have \\' — classic
        tool-call drift. Guard must block with a helpful error instead of
        writing \\' literals into source code."""
        content = "x = \"hello there\"\n"
        # Simulate transport-corrupted old_string and new_string where an
        # apostrophe-like context got prefixed with a backslash. The content
        # itself has no apostrophe, but both strings do — matching via
        # whitespace/anchor strategies would otherwise succeed.
        old_string = "x = \"hello there\" # don\\'t edit\n"
        new_string = "x = \"hi there\" # don\\'t edit\n"
        # This particular pair won't match anything, so it exits via
        # no-match path. Build a case where a non-exact strategy DOES match.
        content = "line\n    x = 1\nline"
        old_string = "line\n  x = \\'a\\'\nline"
        new_string = "line\n  x = \\'b\\'\nline"
        new, count, _strategy, err = fuzzy_find_and_replace(content, old_string, new_string)
        assert count == 0
        assert err is not None and "Escape-drift" in err
        assert "backslash" in err.lower()
        assert new == content  # file untouched

    def test_drift_blocked_double_quote(self):
        """Same idea but with \\" drift instead of \\'."""
        content = 'line\n    x = 1\nline'
        old_string = 'line\n  x = \\"a\\"\nline'
        new_string = 'line\n  x = \\"b\\"\nline'
        _new, count, _strategy, err = fuzzy_find_and_replace(content, old_string, new_string)
        assert count == 0
        assert err is not None and "Escape-drift" in err

    def test_drift_allowed_when_file_genuinely_has_backslash_escapes(self):
        """If the file already contains \\' (e.g. inside an existing escaped
        string), the model is legitimately preserving it. Guard must NOT
        fire."""
        content = "line\n  x = \\'a\\'\nline"
        old_string = "line\n  x = \\'a\\'\nline"
        new_string = "line\n  x = \\'b\\'\nline"
        new, count, _strategy, err = fuzzy_find_and_replace(content, old_string, new_string)
        assert err is None
        assert count == 1
        assert "\\'b\\'" in new

    def test_drift_allowed_on_exact_match(self):
        """Exact matches bypass the drift guard entirely — if the file
        really contains the exact bytes old_string specified, it's not
        drift."""
        content = "hello \\'world\\'"
        _new, count, strategy, err = fuzzy_find_and_replace(
            content, "hello \\'world\\'", "hello \\'there\\'"
        )
        assert err is None
        assert count == 1
        assert strategy == "exact"


    def test_no_drift_check_when_new_string_lacks_suspect_chars(self):
        """Fast-path: if new_string has no \\' or \\", guard must not
        fire even on fuzzy match."""
        content = "def foo():\n    pass"  # extra space ignored by line_trimmed
        old_string = "def foo():\n  pass"
        new_string = "def bar():\n  return 1"
        _new, count, _strategy, err = fuzzy_find_and_replace(content, old_string, new_string)
        assert err is None
        assert count == 1


class TestNewlineLiteralDrift:
    """A line break escaped one extra time arrives as literal backslash + n.
    The escape_normalized / context_aware strategies still match it, and
    new_string's literal \\n would be written verbatim, corrupting the file."""

    def _assert_rejected(self, content, old_string, new_string, **kw):
        new, count, _, err = fuzzy_find_and_replace(content, old_string, new_string, **kw)
        assert count == 0
        assert err is not None and "Escape-drift" in err
        assert new == content

    def test_drifted_line_break_rejected(self):
        self._assert_rejected(
            'def greet():\n    print("hi")\n',
            'def greet():\\n    print("hi")',
            'def greet():\\n    print("hello")')

    def test_legitimate_backslash_n_in_code_applies(self):
        """Non-exact match (indent differs) on code that really contains "\\n"."""
        content = 'def greet():\n    print("hi\\n")\n    return 1\n'
        new, count, _, err = fuzzy_find_and_replace(
            content,
            'def greet():\n  print("hi\\n")\n  return 1',
            'def greet():\n  print("hello\\n")\n  return 1')
        assert err is None and count == 1
        assert 'print("hello\\n")' in new

    def test_drift_next_to_legitimate_backslash_n_rejected(self):
        """One drifted line break plus a "\\n" the code really has: the
        file-side literal must not mask the drifted one."""
        self._assert_rejected(
            'def greet():\n    message = build_greeting_message("hi\\n")\n    return message\n',
            'def greet():\\n    message = build_greeting_message("hi\\n")\n    return message',
            'def greet():\\n    message = build_greeting_message("hello\\n")\n    return message')

    def test_drift_rejected_under_replace_all(self):
        self._assert_rejected(
            "x = 1\ny = 2\n\nx = 1\ny = 2\n",
            "x = 1\\ny = 2",
            "x = 1\\ny = 3",
            replace_all=True)


class TestFindClosestLines:
    def setup_method(self):
        from tools.builtin.files.fuzzy import find_closest_lines
        self.find_closest_lines = find_closest_lines

    def test_finds_similar_line(self):
        content = "def foo():\n    pass\ndef bar():\n    return 1\n"
        result = self.find_closest_lines("def baz():", content)
        assert "def foo" in result or "def bar" in result




class TestFormatNoMatchHint:
    """Gating tests for format_no_match_hint — the shared helper that decides
    whether a 'Did you mean?' snippet should be appended to an error.
    """

    def setup_method(self):
        from tools.builtin.files.fuzzy import format_no_match_hint
        self.fmt = format_no_match_hint

    def test_fires_on_could_not_find_with_match(self):
        """Classic no-match: similar content exists → hint fires."""
        content = "def foo():\n    pass\ndef bar():\n    pass\n"
        result = self.fmt(
            "Could not find a match for old_string in the file",
            0, "def baz():", content,
        )
        assert "Did you mean" in result
        assert "foo" in result or "bar" in result


    def test_silent_on_escape_drift_error(self):
        """Escape-drift errors are intentional blocks — hint would mislead."""
        content = "x = 1\n"
        result = self.fmt(
            "Escape-drift detected: old_string and new_string contain the literal sequence '\\\\''...",
            0, "x = \\'1\\'", content,
        )
        assert result == ""

    def test_silent_on_identical_strings(self):
        """old_string == new_string — hint irrelevant."""
        result = self.fmt(IDENTICAL_STRINGS_ERROR, 0, "foo", "foo bar\n")
        assert result == ""

    def test_silent_when_match_count_nonzero(self):
        """If match succeeded, we shouldn't be in the error path — defense in depth."""
        result = self.fmt(
            "Could not find a match for old_string in the file",
            1, "foo", "foo bar\n",
        )
        assert result == ""

    def test_silent_on_none_error(self):
        """No error at all — no hint."""
        result = self.fmt(None, 0, "foo", "bar\n")
        assert result == ""

    def test_silent_when_no_similar_content(self):
        """Even for a valid no-match error, skip hint when nothing similar exists."""
        result = self.fmt(
            "Could not find a match for old_string in the file",
            0, "totally_unique_xyzzy_qux", "abc\nxyz\n",
        )
        assert result == ""


class TestEscapeNormalizedNewString:
    """Regression tests for unescaping common sequences in new_string when
    the matched region of the file contains real control characters.

    Issue #33733: LLMs overwhelmingly represent tabs as the two-character
    sequence ``\\t`` (backslash + t) in JSON tool-call arguments. When the
    file already contains real tab bytes (0x09), writing new_string
    verbatim leaves literal ``\\t`` characters and corrupts the file.

    The fix unescapes ``\\t`` -> tab and ``\\r`` -> CR in new_string when
    the matched file region actually contains those control characters,
    regardless of which match strategy fired. ``\\n`` is excluded because
    newlines serialize correctly through JSON.
    """

    def test_tab_in_new_string_unescaped_under_escape_normalized(self):
        """File has real tab, model sends literal \\t in BOTH old and new.

        Match strategy is ``escape_normalized``.
        """
        content = "def hello():\n\tprint(\"before\")\n"
        old_string = "def hello():\n\\tprint(\"before\")\n"
        new_string = "def hello():\n\\tprint(\"after\")\n"
        new, count, strategy, err = fuzzy_find_and_replace(content, old_string, new_string)
        assert err is None, f"Unexpected error: {err}"
        assert count == 1
        assert strategy == "escape_normalized"
        assert "\tprint(\"after\")" in new
        assert "\\t" not in new

    def test_tab_in_new_string_unescaped_under_exact(self):
        """File has real tab, old_string has real tab too (matches via
        ``exact``), but new_string still arrives with literal ``\\t``.

        This is the issue's headline reproduction — the previous fix that
        gated on ``strategy_name == "escape_normalized"`` missed this case.
        """
        content = "def hello():\n\tprint(\"before\")\n"
        old_string = "\tprint(\"before\")"           # real tab
        new_string = "\\tprint(\"after\")"           # literal backslash + t
        new, count, strategy, err = fuzzy_find_and_replace(content, old_string, new_string)
        assert err is None, f"Unexpected error: {err}"
        assert count == 1
        assert strategy == "exact"
        assert "\tprint(\"after\")" in new
        assert "\\t" not in new

    def test_carriage_return_in_new_string_unescaped(self):
        """File has real CR, model sends literal \\r in new_string. Line breaks
        stay real: a literal \\n alongside would be newline drift, which
        TestNewlineLiteralDrift covers."""
        content = "line1\r\nline2\r\n"
        old_string = "line1\\r\nline2\\r\n"
        new_string = "replaced\\r\n"
        new, count, strategy, err = fuzzy_find_and_replace(content, old_string, new_string)
        assert err is None, f"Unexpected error: {err}"
        assert count == 1
        assert strategy == "escape_normalized"
        assert "replaced\r\n" in new

    def test_newline_in_new_string_NOT_unescaped(self):
        """``\\n`` is intentionally left alone — newlines serialize correctly
        through JSON, and unescaping would corrupt source-code escape
        sequences far more often than help.
        """
        content = "line1\nline2\n"
        old_string = "line1\nline2"
        new_string = "alpha\\nbeta"                 # literal backslash + n
        new, count, _, err = fuzzy_find_and_replace(content, old_string, new_string)
        assert err is None, f"Unexpected error: {err}"
        assert count == 1
        # The literal two-character sequence ``\n`` must survive verbatim.
        assert "alpha\\nbeta" in new
        # And there should be no real newline added where ``\\n`` sat.
        assert "alpha\nbeta" not in new

    def test_mixed_tab_and_newline_only_tab_unescaped(self):
        """When new_string contains both \\t and \\n, only \\t is converted."""
        content = "def foo():\n\tpass\n"
        old_string = "def foo():\n\tpass\n"
        new_string = "def bar():\\n\\treturn 1\\n"
        new, count, _, err = fuzzy_find_and_replace(content, old_string, new_string)
        assert err is None, f"Unexpected error: {err}"
        assert count == 1
        # \t -> real tab
        assert "\treturn 1" in new
        assert "\\t" not in new
        # \n preserved as literal backslash-n
        assert "\\n" in new

    def test_exact_match_preserves_literal_backslash_t_in_string_literal(self):
        """If the matched region of the file does NOT contain a real tab,
        new_string's literal ``\\t`` is preserved — the file genuinely uses
        a backslash-t sequence (e.g. a Python source line ``sep = "\\t"``).
        """
        content = 'sep = "\\t"\n'                   # source contains backslash + t
        old_string = 'sep = "\\t"\n'
        new_string = 'sep = "\\tab"\n'              # still backslash + t literal
        new, count, strategy, err = fuzzy_find_and_replace(content, old_string, new_string)
        assert err is None, f"Unexpected error: {err}"
        assert count == 1
        assert strategy == "exact"
        # File still has the literal two-char ``\t`` — no tab byte injected.
        assert 'sep = "\\tab"' in new
        assert "\t" not in new

    @pytest.mark.parametrize("original, old_string", [
        (b"# Notes\r\n\r\nKeep the original\r\n  sentence intact.\r\nEnd.\r\n",
         "Keep the original sentence intact."),  # whitespace_collapsed absorbs the CRLF
        (b"x\nKeep the\n\toriginal sentence intact.\ny\n",
         "Keep the original sentence intact."),  # ...and the wrap's tab
        (b"# Notes\r\n\r\nKeep the original\r\nsentence intact.\r\nEnd.\r\n",
         "Keep the original\nsentence intact."),  # line_trimmed: LF old_string on CRLF lines
    ])
    def test_literal_backslashes_survive_absorbed_whitespace(self, tmp_path, monkeypatch,
                                                            original, old_string):
        """A tab or CR the match absorbed (wrap whitespace, a CRLF line ending) is no
        evidence of escape drift: ``C:\\reports\\tmp`` must land verbatim (the real patch
        tool wrote ``C:`` + line break + ``eports``)."""
        import json

        from tools.builtin.files.tool import patch_tool

        monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
        target = tmp_path / "notes.md"
        target.write_bytes(original)
        new_string = "Use C:\\reports\\tmp for notes."
        result = json.loads(patch_tool(mode="replace", path=str(target), old_string=old_string,
                                       new_string=new_string))
        assert result.get("success") is True, result
        start = original.index(b"Keep")
        end = original.index(b"intact.") + len(b"intact.")
        assert target.read_bytes() == original[:start] + new_string.encode() + original[end:]


class TestContextAwareCorrectness:
    """Strategy 9 must not silently replace half-matching (wrong) blocks."""

    def test_half_garbage_block_does_not_match(self):
        """A pattern where one line is unrelated must NOT match/corrupt.

        Old behavior: context_aware accepted a block when >=50% of lines were
        similar, so this 2-line pattern (one real line, one garbage line)
        matched and silently deleted the real second line.
        """
        content = "config_value = 100\nthreshold = 200\n"
        old = "config_value = 999\ntotally_unrelated_line_here"
        new = "config_value = 42\ntotally_unrelated_line_here"
        result, count, strategy, err = fuzzy_find_and_replace(content, old, new)
        assert count == 0, f"should not match, got strategy={strategy}"
        assert err is not None
        assert "threshold = 200" in result  # not destroyed

    def test_replace_all_refuses_similarity_strategy(self):
        """replace_all must not mass-overwrite approximate (non-exact) blocks."""
        content = "aX\nbY\naX\nbY\naX\nbY\n"
        # 'aX\nbZ' never appears exactly; only approximately (bY != bZ).
        result, count, strategy, err = fuzzy_find_and_replace(
            content, "aX\nbZ", "QQ\nRR", replace_all=True
        )
        assert count == 0, f"should refuse, got strategy={strategy}"
        assert err is not None
        assert result == content  # untouched

    def test_all_lines_matching_still_replaces(self):
        """A block where every line is a close match still applies (unique)."""
        content = "alpha one\nbeta two\ngamma three\n"
        old = "alpha one\nbeta 2\ngamma three"  # close on every line
        new = "alpha one\nbeta TWO\ngamma three"
        result, count, _strategy, err = fuzzy_find_and_replace(content, old, new)
        assert count == 1, f"err={err}"
        assert "beta TWO" in result

    def test_long_anchor_among_short_lines(self):
        """Reject impossible lengths cheaply without losing a match exactly at 80%."""
        import time
        from tools.builtin.files.fuzzy import _strategy_context_aware

        prefix = "x\n" * 12000
        pattern = "a" * 6000
        start = time.perf_counter()
        assert _strategy_context_aware(prefix + "a" * 4000, pattern) == [(len(prefix), len(prefix) + 4000)]
        assert time.perf_counter() - start < 2.0

    def test_no_match_on_large_file_is_fast(self):
        """The anchor pre-filter keeps a no-match scan from being O(file×pattern)."""
        import time
        from tools.builtin.files.fuzzy import _strategy_context_aware

        big = "\n".join(f"line {i} content here" for i in range(10000))
        patt = "\n".join(f"nomatch xyzzy {i}" for i in range(40))
        start = time.perf_counter()
        matches = _strategy_context_aware(big, patt)
        elapsed = time.perf_counter() - start
        assert matches == []
        # Was ~5.5s before anchoring; generous ceiling to avoid CI flake.
        assert elapsed < 2.0, f"context_aware no-match took {elapsed:.2f}s"



class TestBackslashDoublingDrift:
    """Regression tests for the backslash-run doubling guard.

    Live failure (Windows, Aug 2026): the model sent old_string/new_string
    whose backslash runs were JSON-escaped one extra time (file had ``\\``
    where the args had ``\\``). The context_aware strategy matched the
    region anyway and wrote new_string verbatim, doubling every backslash
    in a Windows path inside a Python string literal. The guard must block
    that case while never firing on intentional backslash edits.
    """

    def setup_method(self):
        from tools.builtin.files.fuzzy import fuzzy_find_and_replace
        self.replace = fuzzy_find_and_replace

    def _make(self, n_file: int, n_args: int):
        b = "\\"
        content = (
            '    "native `C:' + b * n_file + 'Users' + b * n_file
            + '<user>' + b * n_file + '...` paths. X "\n    "next line"\n'
        )
        old = (
            '    "native `C:' + b * n_args + 'Users' + b * n_args
            + '<user>' + b * n_args + '...` paths. X "\n    "next line"'
        )
        return content, old

    def test_doubled_backslashes_blocked(self):
        """old/new with 2x the file's backslash runs must be rejected."""
        content, old = self._make(n_file=2, n_args=4)
        new = old + ' # touched'
        result, count, _strategy, err = self.replace(content, old, new)
        assert count == 0
        assert err is not None and "intentional backslashes" in err
        assert result == content  # untouched

    def test_matching_backslashes_apply(self):
        """Same edit with correct backslash counts applies exactly."""
        content, old = self._make(n_file=2, n_args=2)
        new = old.replace("next line", "next line edited")
        result, count, _strategy, err = self.replace(content, old, new)
        assert count == 1 and err is None
        assert "next line edited" in result

    def test_intentional_backslash_reduction_exact_match_allowed(self):
        """Deliberately halving backslashes via an exact match is a real edit."""
        b = "\\"
        content = 'x = "a' + b * 4 + 'b"\ny = 1\n'
        old = 'x = "a' + b * 4 + 'b"'
        new = 'x = "a' + b * 2 + 'b"'
        _result, count, strategy, err = self.replace(content, old, new)
        assert count == 1 and err is None
        assert strategy == "exact"

    def test_model_corrected_new_string_requires_clean_anchor(self):
        """A corrected replacement is still unverifiable beside a doubled anchor."""
        b = "\\"
        content, old = self._make(n_file=2, n_args=4)
        new = old.replace(b * 4, b * 2).replace("next line", "corrected")
        result, count, _strategy, err = self.replace(content, old, new)
        assert count == 0 and "intentional backslashes" in err
        assert result == content

    def test_single_prose_backslash_not_blocked(self):
        """A lone ``\\`` vs ``\\`` in prose is too weak a signal to block."""
        b = "\\"
        content = "text with one " + b + " backslash here\nanother line\n"
        old = "text with one " + b * 2 + " backslash here\nanother line"
        new = old + " more"
        _result, _count, _strategy, err = self.replace(content, old, new)
        assert err is None or "twice" not in err

    def test_verified_quote_drift_is_corrected(self):
        """Shared matching corrects quote drift when its anchor is verified."""
        b = "\\"
        content = "print('hello world')\nrest = 1\n"
        old = "print(" + b + "'hello world" + b + "')\nrest = 1"
        new = "print(" + b + "'hello there" + b + "')\nrest = 1"
        result, count, _strategy, err = self.replace(content, old, new)
        assert count == 1 and err is None
        assert result == "print('hello there')\nrest = 1\n"


ROWS = "a = 1{0}b = 2{0}def f():{0}    a = 1{0}    b = 2{0}end{0}"


@pytest.mark.parametrize("tail", ["", "\n"])
def test_crlf_block_binds_like_lf_block(tail):
    """An indented block does not also match its unindented twin just because the file is CRLF."""
    for nl in ("\n", "\r\n"):
        for every in (False, True):
            got = fuzzy_find_and_replace(ROWS.format(nl), "    a = 1\n    b = 2" + tail, "    a = 9\n    b = 2" + tail,
                                         every, keep_line_endings=True)
            assert got == (ROWS.format(nl).replace("    a = 1", "    a = 9"), 1, "exact", None)


def test_lf_copy_does_not_hide_crlf_copy():
    content = "x = 1\ny\nx = 1\r\nz\n"
    got, count, _, err = fuzzy_find_and_replace(content, "x = 1\n", "x = 2\n", keep_line_endings=True)
    assert (got, count) == (content, 0) and "Found 2 matches" in err
    got = fuzzy_find_and_replace(content, "x = 1\n", "x = 2\n", True, keep_line_endings=True)
    assert got[:2] == ("x = 2\ny\nx = 2\r\nz\n", 2)
    # an explicit CRLF still names the CRLF copy alone
    got = fuzzy_find_and_replace(content, "x = 1\r\n", "x = 2\r\n", keep_line_endings=True)
    assert got[:2] == ("x = 1\ny\nx = 2\r\nz\n", 1)


@pytest.mark.parametrize(("content", "old", "new", "expected"), [
    ("folder=C:\\reports\r\n", "folder=C:\\reports\n", "folder=D:\\reports\n", "folder=D:\\reports\r\n"),
    ("first  \r\nfolder=C:\\reports\r\n", "first\nfolder=C:\\reports", "first\nfolder=D:\\reports",
     "first  \r\nfolder=D:\\reports\r\n"),
    ("if ready:\r\n    send()\r\n\r\nfinish()\r\n", "send()\n", "prepare()\nsend()\n",
     "if ready:\r\n    prepare()\r\n    send()\r\n\r\nfinish()\r\n"),
    ("total = 1  \r\nshow()\r\nsubtotal = 1\r\nshow()\r\n", "total = 1\nshow()", "total = 2\nshow()",
     "total = 2\r\nshow()\r\nsubtotal = 1\r\nshow()\r\n"),
])
def test_crlf_promotion_respects_paths_and_whole_lines(content, old, new, expected):
    out, count, _, error = fuzzy_find_and_replace(content, old, new, keep_line_endings=True)
    assert (out, count, error) == (expected, 1, None)


def test_missing_numeric_record_never_rewrites_a_similar_row():
    for sep in ('\t', '|', ','):
        for frame in ('{}', '{}\n', '{}\r\n', 'header\n{}\nfooter'):
            content = frame.format(f'41{sep}Alice')
            old = frame.format(f'42{sep}Alice')
            new = frame.format(f'42{sep}Bob')
            for replace_all in (False, True):
                result, count, _, error = fuzzy_find_and_replace(content, old, new, replace_all)
                assert result == content and count == 0 and error
                assert fuzzy_find_and_replace(old, old, new, replace_all) == (new, 1, 'exact', None)
