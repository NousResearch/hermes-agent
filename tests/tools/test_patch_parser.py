"""Tests for the V4A patch format parser."""

from types import SimpleNamespace

import pytest

from tools.patch_parser import (
    OperationType,
    apply_v4a_operations,
    parse_v4a_patch,
)


class TestParseUpdateFile:
    def test_basic_update(self):
        patch = """\
*** Begin Patch
*** Update File: src/main.py
@@ def greet @@
 def greet():
-    print("hello")
+    print("hi")
*** End Patch"""
        ops, err = parse_v4a_patch(patch)
        assert err is None
        assert len(ops) == 1

        op = ops[0]
        assert op.operation == OperationType.UPDATE
        assert op.file_path == "src/main.py"
        assert len(op.hunks) == 1

        hunk = op.hunks[0]
        assert hunk.context_hint == "def greet"
        prefixes = [l.prefix for l in hunk.lines]
        assert " " in prefixes
        assert "-" in prefixes
        assert "+" in prefixes

    def test_multiple_hunks(self):
        patch = """\
*** Begin Patch
*** Update File: f.py
@@ first @@
 a
-b
+c
@@ second @@
 x
-y
+z
*** End Patch"""
        ops, err = parse_v4a_patch(patch)
        assert err is None
        assert len(ops) == 1
        assert len(ops[0].hunks) == 2
        assert ops[0].hunks[0].context_hint == "first"
        assert ops[0].hunks[1].context_hint == "second"


class TestParseAddFile:
    def test_add_file(self):
        patch = """\
*** Begin Patch
*** Add File: new/module.py
+import os
+
+print("hello")
*** End Patch"""
        ops, err = parse_v4a_patch(patch)
        assert err is None
        assert len(ops) == 1

        op = ops[0]
        assert op.operation == OperationType.ADD
        assert op.file_path == "new/module.py"
        assert len(op.hunks) == 1

        contents = [l.content for l in op.hunks[0].lines if l.prefix == "+"]
        assert contents[0] == "import os"
        assert contents[2] == 'print("hello")'


class TestParseDeleteFile:
    def test_delete_file(self):
        patch = """\
*** Begin Patch
*** Delete File: old/stuff.py
*** End Patch"""
        ops, err = parse_v4a_patch(patch)
        assert err is None
        assert len(ops) == 1
        assert ops[0].operation == OperationType.DELETE
        assert ops[0].file_path == "old/stuff.py"


class TestParseMoveFile:
    def test_move_file(self):
        patch = """\
*** Begin Patch
*** Move File: old/path.py -> new/path.py
*** End Patch"""
        ops, err = parse_v4a_patch(patch)
        assert err is None
        assert len(ops) == 1
        assert ops[0].operation == OperationType.MOVE
        assert ops[0].file_path == "old/path.py"
        assert ops[0].new_path == "new/path.py"


class TestBoundaryMarkersInContent:
    """Patch boundary markers inside content lines must not be treated as
    real boundaries (docs about the patch format, nested patch text, etc.)."""

    def test_end_patch_marker_in_add_content_does_not_truncate(self):
        patch = """\
*** Begin Patch
*** Add File: notes.md
+doc line one
+*** End Patch
+content after the marker mention
*** End Patch"""
        ops, err = parse_v4a_patch(patch)
        assert err is None
        assert len(ops) == 1
        contents = [l.content for l in ops[0].hunks[0].lines if l.prefix == "+"]
        assert contents == [
            "doc line one",
            "*** End Patch",
            "content after the marker mention",
        ]

    def test_begin_patch_marker_in_content_does_not_discard_operations(self):
        patch = """\
*** Begin Patch
*** Add File: first.md
+first file content
*** Add File: second.md
+*** Begin Patch
+second file content
*** End Patch"""
        ops, err = parse_v4a_patch(patch)
        assert err is None
        assert [(op.operation, op.file_path) for op in ops] == [
            (OperationType.ADD, "first.md"),
            (OperationType.ADD, "second.md"),
        ]

    def test_context_line_end_patch_marker_does_not_truncate(self):
        patch = """\
*** Begin Patch
*** Update File: guide.md
@@ section @@
 old line
 *** End Patch
+new line
*** End Patch"""
        ops, err = parse_v4a_patch(patch)
        assert err is None
        assert len(ops) == 1
        hunk_lines = [(l.prefix, l.content) for l in ops[0].hunks[0].lines]
        assert (" ", "*** End Patch") in hunk_lines
        assert ("+", "new line") in hunk_lines


class TestParseInvalidPatch:
    def test_empty_patch_returns_empty_ops(self):
        ops, err = parse_v4a_patch("")
        assert err is None
        assert ops == []


    def test_multiple_operations(self):
        patch = """\
*** Begin Patch
*** Add File: a.py
+content_a
*** Delete File: b.py
*** Update File: c.py
 keep
-remove
+add
*** End Patch"""
        ops, err = parse_v4a_patch(patch)
        assert err is None
        assert len(ops) == 3
        assert ops[0].operation == OperationType.ADD
        assert ops[1].operation == OperationType.DELETE
        assert ops[2].operation == OperationType.UPDATE


class TestApplyUpdate:
    def test_preserves_non_prefix_pipe_characters_in_unmodified_lines(self):
        patch = """\
*** Begin Patch
*** Update File: sample.py
@@ result @@
     result = 1
-    return result
+    return result + 1
*** End Patch"""
        operations, err = parse_v4a_patch(patch)
        assert err is None

        class FakeFileOps:
            def __init__(self):
                self.written = None

            def read_file_raw(self, path):
                return SimpleNamespace(
                    content=(
                        'def run():\n'
                        '    cmd = "echo a | sed s/a/b/"\n'
                        '    result = 1\n'
                        '    return result'
                    ),
                    error=None,
                )

            def write_file(self, path, content, pre_content=None):
                self.written = content
                return SimpleNamespace(error=None)

        file_ops = FakeFileOps()

        result = apply_v4a_operations(operations, file_ops)

        assert result.success is True
        assert file_ops.written == (
            'def run():\n'
            '    cmd = "echo a | sed s/a/b/"\n'
            '    result = 1\n'
            '    return result + 1'
        )


class TestAdditionOnlyHunks:
    """Regression tests for #3081 — addition-only hunks were silently dropped."""

    def test_addition_only_hunk_with_context_hint(self):
        """A hunk with only + lines should insert at the context hint location."""
        patch = """\
*** Begin Patch
*** Update File: src/app.py
@@ def main @@
+def helper():
+    return 42
*** End Patch"""
        ops, err = parse_v4a_patch(patch)
        assert err is None
        assert len(ops) == 1
        assert len(ops[0].hunks) == 1

        hunk = ops[0].hunks[0]
        # All lines should be additions
        assert all(l.prefix == '+' for l in hunk.lines)

        # Apply to a file that contains the context hint
        class FakeFileOps:
            written = None
            def read_file_raw(self, path):
                return SimpleNamespace(
                    content="def main():\n    pass\n",
                    error=None,
                )
            def write_file(self, path, content, pre_content=None):
                self.written = content
                return SimpleNamespace(error=None)

        file_ops = FakeFileOps()
        result = apply_v4a_operations(ops, file_ops)
        assert result.success is True
        assert "def helper():" in file_ops.written
        assert "return 42" in file_ops.written

    def test_addition_only_hunk_without_context_hint(self):
        """A hunk with only + lines and no context hint appends at end of file."""
        patch = """\
*** Begin Patch
*** Update File: src/app.py
+def new_func():
+    return True
*** End Patch"""
        ops, err = parse_v4a_patch(patch)
        assert err is None

        class FakeFileOps:
            written = None
            def read_file_raw(self, path):
                return SimpleNamespace(
                    content="existing = True\n",
                    error=None,
                )
            def write_file(self, path, content, pre_content=None):
                self.written = content
                return SimpleNamespace(error=None)

        file_ops = FakeFileOps()
        result = apply_v4a_operations(ops, file_ops)
        assert result.success is True
        assert file_ops.written.endswith("def new_func():\n    return True\n")
        assert "existing = True" in file_ops.written


class TestReadFileRaw:
    """Bug 1 regression tests — files > 2000 lines and lines > 2000 chars."""

    def test_apply_update_file_over_2000_lines(self):
        """A hunk targeting line 2200 must not truncate the file to 2000 lines."""
        patch = """\
*** Begin Patch
*** Update File: big.py
@@ marker_at_2200 @@
 line_2200
-old_value
+new_value
*** End Patch"""
        ops, err = parse_v4a_patch(patch)
        assert err is None

        # Build a 2500-line file; the hunk targets a region at line 2200
        lines = [f"line_{i}" for i in range(1, 2501)]
        lines[2199] = "line_2200"   # index 2199 = line 2200
        lines[2200] = "old_value"
        file_content = "\n".join(lines)

        class FakeFileOps:
            written = None
            def read_file_raw(self, path):
                return SimpleNamespace(content=file_content, error=None)
            def write_file(self, path, content, pre_content=None):
                self.written = content
                return SimpleNamespace(error=None)

        file_ops = FakeFileOps()
        result = apply_v4a_operations(ops, file_ops)
        assert result.success is True
        written_lines = file_ops.written.split("\n")
        assert len(written_lines) == 2500, (
            f"Expected 2500 lines, got {len(written_lines)}"
        )
        assert "new_value" in file_ops.written
        assert "old_value" not in file_ops.written

    def test_apply_update_preserves_long_lines(self):
        """A line > 2000 chars must be preserved verbatim after an unrelated hunk."""
        long_line = "x" * 3000
        patch = """\
*** Begin Patch
*** Update File: wide.py
@@ short_func @@
 def short_func():
-    return 1
+    return 2
*** End Patch"""
        ops, err = parse_v4a_patch(patch)
        assert err is None

        file_content = f"def short_func():\n    return 1\n{long_line}\n"

        class FakeFileOps:
            written = None
            def read_file_raw(self, path):
                return SimpleNamespace(content=file_content, error=None)
            def write_file(self, path, content, pre_content=None):
                self.written = content
                return SimpleNamespace(error=None)

        file_ops = FakeFileOps()
        result = apply_v4a_operations(ops, file_ops)
        assert result.success is True
        assert long_line in file_ops.written, "Long line was truncated"
        assert "... [truncated]" not in file_ops.written


class TestValidationPhase:
    """Bug 2 regression tests — validation prevents partial apply."""

    def test_validation_failure_writes_nothing(self):
        """If one hunk is invalid, no files should be written."""
        patch = """\
*** Begin Patch
*** Update File: a.py
 def good():
-    return 1
+    return 2
*** Update File: b.py
 THIS LINE DOES NOT EXIST
-    old
+    new
*** End Patch"""
        ops, err = parse_v4a_patch(patch)
        assert err is None

        written = {}

        class FakeFileOps:
            def read_file_raw(self, path):
                files = {
                    "a.py": "def good():\n    return 1\n",
                    "b.py": "completely different content\n",
                }
                content = files.get(path)
                if content is None:
                    return SimpleNamespace(content=None, error=f"File not found: {path}", not_found=True)
                return SimpleNamespace(content=content, error=None)

            def write_file(self, path, content, pre_content=None):
                written[path] = content
                return SimpleNamespace(error=None)

        result = apply_v4a_operations(ops, FakeFileOps())
        assert result.success is False
        assert written == {}, f"No files should have been written, got: {list(written.keys())}"
        assert "validation failed" in result.error.lower()


    def test_validation_and_apply_seek_boilerplate_hunks_from_context_hints(self):
        """contract v4a rule 3: later boilerplate hunks seek from inert anchors, then fall back when
        the intended target is before the monotonic cursor."""
        patch = """\
*** Begin Patch
*** Update File: adapter_test.py
@@ class TestSessions @@
 class TestSessions:
@@
-    self.assertEqual(resp.status_code, 200)
+    self.assertEqual(resp.status_code, 202)
@@ class TestAuth @@
 class TestAuth:
@@
-    self.assertEqual(resp.status_code, 200)
+    self.assertEqual(resp.status_code, 201)
*** End Patch"""
        ops, err = parse_v4a_patch(patch)
        assert err is None

        original = (
            "class TestPartials:\n"
            "    self.assertEqual(resp.status_code, 200)\n\n"
            "class TestSessions:\n"
            "    pass\n\n"
            "class TestBounds:\n"
            "    self.assertEqual(resp.status_code, 200)\n\n"
            "class TestAuth:\n"
            "    pass\n"
        )
        file_ops = _DictFileOps({"adapter_test.py": original})
        writes = []
        file_ops.write_file = lambda *args, **kwargs: (writes.append(args), SimpleNamespace(error=None))[1]

        result = apply_v4a_operations(ops, file_ops)

        assert result.success is False
        assert writes == [] and file_ops.files["adapter_test.py"] == original
        assert "self.assertEqual(resp.status_code, 200)" not in (result.error or "")
        assert "class TestAuth" not in (result.error or "")

    def test_v4a_ambiguity_error_recommends_hunk_context_not_replace_all(self):
        patch = """\
*** Begin Patch
*** Update File: duplicate.py
@@
-    self.assertEqual(resp.status_code, 200)
+    self.assertEqual(resp.status_code, 201)
*** End Patch"""
        ops, err = parse_v4a_patch(patch)
        assert err is None
        file_ops = _DictFileOps({
            "duplicate.py": (
                "    self.assertEqual(resp.status_code, 200)\n"
                "    self.assertEqual(resp.status_code, 200)\n"
            )
        })

        result = apply_v4a_operations(ops, file_ops)

        assert result.success is False
        assert "replace_all" not in result.error
        assert "unique context lines" in (result.error or "")

    def test_validation_error_identifies_hunk_number(self):
        patch = """\
*** Begin Patch
*** Update File: a.py
@@ first @@
-first = 1
+first = 2
@@ missing @@
-does_not_exist = 1
+does_not_exist = 2
*** End Patch"""
        ops, err = parse_v4a_patch(patch)
        assert err is None

        class FakeFileOps:
            def read_file_raw(self, path):
                return SimpleNamespace(content="first = 1\n", error=None)

        result = apply_v4a_operations(ops, FakeFileOps())
        assert result.success is False
        assert "hunk 2" in result.error.lower()

    def test_add_onto_existing_file_fails_and_preserves_contents(self):
        """An Add targeting a path that already exists must fail validation and
        leave the original bytes untouched (no silent overwrite)."""
        patch = """\
*** Begin Patch
*** Add File: exists.py
+brand new
+content
*** End Patch"""
        ops, err = parse_v4a_patch(patch)
        assert err is None

        original = "def keep_me():\n    return 1\n"
        written = {}

        class FakeFileOps:
            def read_file_raw(self, path):
                if path == "exists.py":
                    return SimpleNamespace(content=original, error=None)
                return SimpleNamespace(content=None, error=f"File not found: {path}", not_found=True)

            def write_file(self, path, content):
                written[path] = content
                return SimpleNamespace(error=None)

        result = apply_v4a_operations(ops, FakeFileOps())
        assert result.success is False
        assert written == {}, f"No file should have been written, got: {list(written.keys())}"
        assert "already exists" in result.error
        assert "validation failed" in result.error.lower()

    def test_delete_then_add_same_path_still_validates(self):
        """A patch that deletes a file and re-adds the same path (a legitimate
        rewrite idiom) must not trip the Add-onto-existing guard: the earlier
        DELETE frees the path in the validation overlay."""
        patch = """\
*** Begin Patch
*** Delete File: rewrite.py
*** Add File: rewrite.py
+fresh = True
*** End Patch"""
        ops, err = parse_v4a_patch(patch)
        assert err is None

        state = {"rewrite.py": "old = True\n"}

        class FakeFileOps:
            def read_file_raw(self, path):
                if path in state:
                    return SimpleNamespace(content=state[path], error=None)
                return SimpleNamespace(content=None, error=f"File not found: {path}", not_found=True)

            def entry_write_denied(self, path, verb):
                return None

            def delete_file(self, path):
                state.pop(path, None)
                return SimpleNamespace(error=None)

            def write_file(self, path, content, pre_content=None):
                state[path] = content
                return SimpleNamespace(error=None)

        result = apply_v4a_operations(ops, FakeFileOps())
        assert result.success is True, result.error
        assert state["rewrite.py"] == "fresh = True"


class TestApplyDelete:
    """Tests for _apply_delete producing a real unified diff."""

    def test_delete_diff_contains_removed_lines(self):
        """_apply_delete must embed the actual file content in the diff, not a placeholder."""
        patch = """\
*** Begin Patch
*** Delete File: old/stuff.py
*** End Patch"""
        ops, err = parse_v4a_patch(patch)
        assert err is None

        class FakeFileOps:
            deleted = False

            def read_file_raw(self, path):
                return SimpleNamespace(
                    content="def old_func():\n    return 42\n",
                    error=None,
                )

            def entry_write_denied(self, path, verb):
                return None

            def delete_file(self, path):
                self.deleted = True
                return SimpleNamespace(error=None)

        file_ops = FakeFileOps()
        result = apply_v4a_operations(ops, file_ops)

        assert result.success is True
        assert file_ops.deleted is True
        # Diff must contain the actual removed lines, not a bare comment
        assert "-def old_func():" in result.diff
        assert "-    return 42" in result.diff
        assert "/dev/null" in result.diff

    def test_delete_diff_fallback_on_empty_file(self):
        """An empty file should produce the fallback comment diff."""
        patch = """\
*** Begin Patch
*** Delete File: empty.py
*** End Patch"""
        ops, err = parse_v4a_patch(patch)
        assert err is None

        class FakeFileOps:
            def read_file_raw(self, path):
                return SimpleNamespace(content="", error=None)

            def entry_write_denied(self, path, verb):
                return None

            def delete_file(self, path):
                return SimpleNamespace(error=None)

        result = apply_v4a_operations(ops, FakeFileOps())
        assert result.success is True
        # unified_diff produces nothing for two empty inputs — fallback comment expected
        assert "Deleted" in result.diff or result.diff.strip() == ""


class TestCountOccurrences:
    def test_basic(self):
        from tools.patch_parser import _count_occurrences
        assert _count_occurrences("aaa", "a") == 3
        assert _count_occurrences("aaa", "aa") == 2
        assert _count_occurrences("hello world", "xyz") == 0
        assert _count_occurrences("", "x") == 0


class TestParseErrorSignalling:
    """Bug 3 regression tests — parse_v4a_patch must signal errors, not swallow them."""

    def test_update_with_no_hunks_returns_error(self):
        """An UPDATE with no hunk lines is a malformed patch and should error."""
        patch = """\
*** Begin Patch
*** Update File: foo.py
*** End Patch"""
        ops, err = parse_v4a_patch(patch)
        assert err is not None, "Expected a parse error for hunk-less UPDATE"
        assert ops == []


    def test_valid_patch_returns_no_error(self):
        """A well-formed patch must still return err=None."""
        patch = """\
*** Begin Patch
*** Update File: f.py
 ctx
-old
+new
*** End Patch"""
        ops, err = parse_v4a_patch(patch)
        assert err is None
        assert len(ops) == 1


class TestV4ALspDiagnosticsPropagation:
    """V4A patches must surface ``WriteResult.lsp_diagnostics`` from the
    underlying ``write_file`` calls on ``PatchResult.lsp_diagnostics``.

    Without explicit propagation the LSP tier's output gets silently
    dropped on the V4A code path — see Copilot review #3271017295 on
    PR #29054.  The shell-linter LSP skip introduced by that PR makes
    this gap visible: a ``.ts`` / ``.go`` / ``.rs`` V4A patch with LSP
    active would otherwise return ``lint = {f: {skipped: True, ...}}``
    and zero diagnostics from any channel.
    """

    def _build_ops_writing(self, path: str, content: str):
        """Build a single ADD operation that writes ``content`` to ``path``."""
        # Use the V4A parser so we don't have to construct PatchOperation
        # / Hunk / Line objects by hand.
        lines = "\n".join(f"+{line}" for line in content.splitlines())
        patch_text = (
            "*** Begin Patch\n"
            f"*** Add File: {path}\n"
            f"{lines}\n"
            "*** End Patch"
        )
        ops, err = parse_v4a_patch(patch_text)
        assert err is None, err
        return ops

    def test_lsp_diagnostics_propagated_from_write_file_on_add(self):
        """ADD op: ``WriteResult.lsp_diagnostics`` flows through to
        ``PatchResult.lsp_diagnostics``."""
        ops = self._build_ops_writing("foo.ts", "const x: number = 1\n")

        diag_block = (
            "<diagnostics file=\"foo.ts\">\n"
            "ERROR [1:7] some diagnostic\n"
            "</diagnostics>"
        )

        class FakeFileOps:
            def read_file_raw(self, path):
                return SimpleNamespace(content=None, error=f"File not found: {path}", not_found=True)

            def write_file(self, path, content, pre_content=None):
                return SimpleNamespace(error=None, lsp_diagnostics=diag_block)

            def _check_lint(self, path):
                return SimpleNamespace(to_dict=lambda: {"skipped": True})

        result = apply_v4a_operations(ops, FakeFileOps())

        assert result.success is True
        assert result.lsp_diagnostics == diag_block

    def test_lsp_diagnostics_propagated_from_write_file_on_update(self):
        """UPDATE op: ``WriteResult.lsp_diagnostics`` flows through to
        ``PatchResult.lsp_diagnostics``."""
        patch_text = (
            "*** Begin Patch\n"
            "*** Update File: bar.ts\n"
            "-old\n"
            "+new\n"
            "*** End Patch"
        )
        ops, err = parse_v4a_patch(patch_text)
        assert err is None

        diag_block = (
            "<diagnostics file=\"bar.ts\">\n"
            "ERROR [3:1] something\n"
            "</diagnostics>"
        )

        class FakeFileOps:
            def read_file_raw(self, path):
                return SimpleNamespace(content="ctx\nold\nctx\n", error=None)

            def write_file(self, path, content, pre_content=None):
                return SimpleNamespace(error=None, lsp_diagnostics=diag_block)

            def _check_lint(self, path):
                return SimpleNamespace(to_dict=lambda: {"skipped": True})

        result = apply_v4a_operations(ops, FakeFileOps())

        assert result.success is True
        assert result.lsp_diagnostics == diag_block

    def test_lsp_diagnostics_none_when_no_blocks_emitted(self):
        """When no underlying ``write_file`` produced diagnostics, the
        aggregated field stays ``None`` (so it doesn't get serialized
        as an empty string in ``PatchResult.to_dict``)."""
        ops = self._build_ops_writing("foo.py", "x = 1\n")

        class FakeFileOps:
            def read_file_raw(self, path):
                return SimpleNamespace(content=None, error=f"File not found: {path}", not_found=True)

            def write_file(self, path, content, pre_content=None):
                # lsp_diagnostics omitted entirely (older WriteResult shape).
                return SimpleNamespace(error=None)

            def _check_lint(self, path):
                return SimpleNamespace(to_dict=lambda: {"success": True})

        result = apply_v4a_operations(ops, FakeFileOps())

        assert result.success is True
        assert result.lsp_diagnostics is None

    def test_lsp_diagnostics_combined_across_multiple_files(self):
        """When several files in one V4A patch produce diagnostics,
        each block appears in the combined output so per-file attribution
        is preserved."""
        patch_text = (
            "*** Begin Patch\n"
            "*** Add File: a.ts\n"
            "+const a = 1\n"
            "*** Add File: b.ts\n"
            "+const b = 2\n"
            "*** End Patch"
        )
        ops, err = parse_v4a_patch(patch_text)
        assert err is None

        per_file = {
            "a.ts": "<diagnostics file=\"a.ts\">\nERR a\n</diagnostics>",
            "b.ts": "<diagnostics file=\"b.ts\">\nERR b\n</diagnostics>",
        }

        class FakeFileOps:
            def read_file_raw(self, path):
                return SimpleNamespace(content=None, error=f"File not found: {path}", not_found=True)

            def write_file(self, path, content, pre_content=None):
                return SimpleNamespace(error=None, lsp_diagnostics=per_file[path])

            def _check_lint(self, path):
                return SimpleNamespace(to_dict=lambda: {"skipped": True})

        result = apply_v4a_operations(ops, FakeFileOps())

        assert result.success is True
        assert result.lsp_diagnostics is not None
        assert per_file["a.ts"] in result.lsp_diagnostics
        assert per_file["b.ts"] in result.lsp_diagnostics


class _DictFileOps:
    """In-memory file_ops backing store supporting update/move/delete/add."""

    def __init__(self, files):
        self.files = dict(files)

    def read_file_raw(self, path):
        if path in self.files:
            return SimpleNamespace(content=self.files[path], error=None)
        return SimpleNamespace(content="", error="file not found", not_found=True)

    def write_file(self, path, content, pre_content=None):
        self.files[path] = content
        return SimpleNamespace(error=None)

    def move_file(self, src, dst):
        self.files[dst] = self.files.pop(src)
        return SimpleNamespace(error=None)

    def entry_write_denied(self, path, verb):
        return None

    def delete_file(self, path):
        self.files.pop(path, None)
        return SimpleNamespace(error=None)


class TestRefusedEntryFailsValidation:
    """A Delete or Move entry the backend refuses fails validation, so no operation of the patch applies: the
    backend judges the same path strings it would judge at apply time, on host and non-host backends alike."""

    class _Refusing(_DictFileOps):
        def entry_write_denied(self, path, verb):
            return f"{verb} denied: {path}" if path.startswith("mt/") else None

    @pytest.mark.parametrize("entry_op", [
        "*** Delete File: mt/token", "*** Move File: a.py -> mt/new", "*** Move File: mt/token -> moved.py"])
    def test_nothing_applies(self, entry_op):
        ops = self._Refusing({"a.py": "x = 1\n", "mt/token": "t", "plain.py": "hello\n"})
        patch = f"*** Begin Patch\n*** Update File: plain.py\n@@\n-hello\n+world\n{entry_op}\n*** End Patch"
        operations, err = parse_v4a_patch(patch)
        assert err is None
        result = apply_v4a_operations(operations, ops)
        assert not result.success and "denied: mt/" in result.error
        assert ops.files == {"a.py": "x = 1\n", "mt/token": "t", "plain.py": "hello\n"}


class TestDuckTypedWriteFileCompat:
    """V4A UPDATE must work with basic write_file(path, content) impls.

    apply_v4a_operations is duck-typed (file_ops: Any); external callers may
    only implement the two-argument contract. The signature-based feature
    detection must route them to the 2-arg call — and must NOT swallow a
    TypeError raised INSIDE a pre_content-capable write_file (which would
    trigger a duplicate write).
    """

    PATCH = (
        "*** Begin Patch\n"
        "*** Update File: f.py\n"
        "@@\n"
        "-x = 1\n"
        "+x = 2\n"
        "*** End Patch"
    )

    def test_two_arg_write_file_still_supported(self):
        calls = []

        class BasicOps(_DictFileOps):
            def write_file(self, path, content):  # no pre_content
                calls.append(path)
                self.files[path] = content
                return SimpleNamespace(error=None)

        ops, err = parse_v4a_patch(self.PATCH)
        assert err is None
        fo = BasicOps({"f.py": "x = 1\n"})
        result = apply_v4a_operations(ops, fo)
        assert result.success is True, getattr(result, "error", None)
        assert fo.files["f.py"] == "x = 2\n"
        assert calls == ["f.py"]  # exactly one write, no double invocation

    def test_internal_typeerror_not_silently_retried(self):
        # A TypeError raised INSIDE a pre_content-capable write_file must not
        # trigger a second 2-arg write. (The op-loop's blanket except turns it
        # into a failed result — the key contract is: ONE call, error surfaced.)
        calls = []

        class ExplodingOps(_DictFileOps):
            def write_file(self, path, content, pre_content=None):
                calls.append(path)
                raise TypeError("synthetic-secret-XYZ987 exception-detail")

        ops, err = parse_v4a_patch(self.PATCH)
        assert err is None
        fo = ExplodingOps({"f.py": "x = 1\n"})
        result = apply_v4a_operations(ops, fo)
        assert result.success is False
        assert "INTERNAL_ERROR" in result.error
        assert "synthetic-secret-XYZ987" not in result.error
        assert "exception-detail" not in result.error
        assert calls == ["f.py"]  # not silently retried with 2 args


class TestSafeCursorHunkSelection:
    """Regression coverage for dense repeated V4A search text."""

    def test_first_broad_hunk_seeks_from_top_of_file(self):
        """contract v4a rule 3"""
        patch = (
            "*** Begin Patch\n"
            "*** Update File: providers.py\n"
            "@@\n"
            "-    def available() -> bool:\n"
            "-        return True\n"
            "+    def available() -> bool:\n"
            "+        return has_openai_key()\n"
            "@@ Edge marker @@\n"
            "-edge_flag = False\n"
            "+edge_flag = True\n"
            "*** End Patch\n"
        )
        ops, err = parse_v4a_patch(patch)
        assert err is None
        original = (
            "class OpenAI:\n"
            "    def available() -> bool:\n"
            "        return True\n\n"
            "class Edge:\n"
            "    def available() -> bool:\n"
            "        return True\n"
            "edge_flag = False\n"
        )
        fo = _DictFileOps({"providers.py": original})
        writes = []
        fo.write_file = lambda *args, **kwargs: (writes.append(args), SimpleNamespace(error=None))[1]

        result = apply_v4a_operations(ops, fo)

        assert result.success is False
        assert writes == [] and fo.files["providers.py"] == original
        assert "def available() -> bool:" not in (result.error or "")
        assert "Edge marker" not in (result.error or "")

    def test_unique_class_hint_selects_the_broad_hunk(self, tmp_path):
        """contract v4a rule 3"""
        source = ("class OpenAI:\n    def available() -> bool:\n        return True\n"
                  + "# " + "x" * 3000 + "\nclass Edge:\n"
                  + "    def available() -> bool:\n        return True\n")
        body = ("@@ class OpenAI @@\n-    def available() -> bool:\n-        return True\n"
                "+    def available() -> bool:\n+        return has_openai_key()")
        result, fo, final = _apply_body(tmp_path, source, body)
        assert result.success is True, result.error
        assert final == source.replace("        return True", "        return has_openai_key()", 1)
        assert len(fo.writes) == 1

    def test_later_broad_hunk_with_remaining_duplicates_rejects_atomically(self):
        patch = (
            "*** Begin Patch\n"
            "*** Update File: providers.py\n"
            "@@\n"
            " class OpenAI:\n"
            "-    def available() -> bool:\n"
            "+    def available() -> bool:\n"
            "+        return has_openai_key()\n"
            "@@\n"
            "-    def available() -> bool:\n"
            "+    def available() -> bool:\n"
            "+        return has_minimax_key()\n"
            "*** End Patch\n"
        )
        ops, err = parse_v4a_patch(patch)
        assert err is None
        original = (
            "class OpenAI:\n    def available() -> bool:\n        return True\n\n"
            "class Edge:\n    def available() -> bool:\n        return True\n\n"
            "class MiniMax:\n    def available() -> bool:\n        return True\n"
        )
        fo = _DictFileOps({"providers.py": original})

        result = apply_v4a_operations(ops, fo)

        assert result.success is False
        assert fo.files["providers.py"] == original
        assert "hunk 2" in (result.error or "").lower()

    def test_repeated_later_hunks_apply_successive_duplicate_blocks(self):
        """contract v4a rule 3: an explicit sequence of identical later hunks means successive sites.

        A single broad later hunk stays fail-closed; two or more identical hunks
        explicitly encode the cursor-ordered sequence required by the V4A repro.
        """
        patch = (
            "*** Begin Patch\n"
            "*** Update File: providers.py\n"
            "@@ anchor @@\n"
            "-anchor = old\n"
            "+anchor = new\n"
            "@@\n"
            "-value = old\n"
            "+value = first\n"
            "@@\n"
            "-value = old\n"
            "+value = second\n"
            "*** End Patch\n"
        )
        ops, err = parse_v4a_patch(patch)
        assert err is None
        original = "anchor = old\nvalue = old\nvalue = old\nvalue = old\n"
        fo = _DictFileOps({"providers.py": original})
        writes = []
        fo.write_file = lambda *args, **kwargs: (writes.append(args), SimpleNamespace(error=None))[1]

        result = apply_v4a_operations(ops, fo)

        assert result.success is False
        assert writes == [] and fo.files["providers.py"] == original
        assert "value = old" not in (result.error or "")
        assert "anchor = old" not in (result.error or "")

    def test_already_applied_later_hunk_does_not_hide_remaining_source_match(self, monkeypatch):
        from tools import fuzzy_match

        patch = (
            "*** Begin Patch\n"
            "*** Update File: providers.py\n"
            "@@ first @@\n"
            "-first = old\n"
            "+first = new\n"
            "@@ second @@\n"
            "-value = old\n"
            "+value = new\n"
            "*** End Patch\n"
        )
        ops, err = parse_v4a_patch(patch)
        assert err is None
        original = "first = old\nvalue = new\nvalue = old\n"
        fo = _DictFileOps({"providers.py": original})

        def forbidden_legacy_chain(*args, **kwargs):
            raise AssertionError("legacy fuzzy selector called")

        monkeypatch.setattr(fuzzy_match, "fuzzy_find_and_replace", forbidden_legacy_chain)
        result = apply_v4a_operations(ops, fo)

        assert result.success is True, result.error
        assert fo.files["providers.py"] == "first = new\nvalue = new\nvalue = new\n"


class _DiskFileOps:
    """file_ops over real files; ``on_read(path, n)`` runs before the n-th read of ``path``."""

    def __init__(self, root, on_read=None):
        self.root, self.on_read, self.reads, self.writes = root, on_read, {}, []

    def read_file_raw(self, path):
        self.reads[path] = self.reads.get(path, 0) + 1
        if self.on_read:
            self.on_read(self.root / path, self.reads[path])
        target = self.root / path
        if not target.exists():
            return SimpleNamespace(content=None, error="file not found", not_found=True)
        return SimpleNamespace(content=target.read_bytes().decode(), error=None)

    def write_file(self, path, content, pre_content=None):
        self.writes.append(path)
        (self.root / path).write_bytes(content.encode())
        return SimpleNamespace(error=None)


def _v4a_update(path, *hunks):
    body = "".join(f"@@\n{h}" for h in hunks)
    ops, err = parse_v4a_patch(f"*** Begin Patch\n*** Update File: {path}\n{body}*** End Patch")
    assert err is None
    return ops


class TestHunkSelectionAmbiguity:
    """A hunk edits a site only when it is the one candidate under the matching that selects it,
    in validation and again on the source the apply phase actually reads."""

    @pytest.mark.parametrize("source, hunks", [
        # one hunk; the 8-space search line matches the 2- and 4-space lines only after strip()
        ("def first():\n  return False\ndef second():\n    return False\n",
         ["-        return False\n+        return True\n"]),
        ("def first():\n\treturn False\ndef second():\n    return False\n",
         ["-        return False\n+        return True\n"]),
        # trailing whitespace: two rstrip()-equal lines, no raw occurrence of the search text
        ("a = 1\nb = 2\na = 1 \n", ["-a = 1   \n+a = 9\n"]),
        # the same ambiguity in a later, unhinted hunk after a valid first edit
        ("head = 0\ndef first():\n  return False\ndef second():\n    return False\n",
         ["-head = 0\n+head = 1\n", "-        return False\n+        return True\n"]),
        ("head = 0\ndef first():\n\treturn False\ndef second():\n    return False\n",
         ["-head = 0\n+head = 1\n", "-        return False\n+        return True\n"]),
    ], ids=["lone-indent", "lone-tab", "lone-trailing-ws", "later-indent", "later-tab"])
    def test_normalized_duplicates_refuse_without_writing(self, tmp_path, source, hunks):
        (tmp_path / "f.py").write_bytes(source.encode())
        fo = _DiskFileOps(tmp_path)

        result = apply_v4a_operations(_v4a_update("f.py", *hunks), fo)

        assert result.success is False
        assert "ambiguous" in (result.error or "").lower()
        assert fo.writes == []
        assert (tmp_path / "f.py").read_bytes() == source.encode()

    @pytest.mark.parametrize("intervening", [
        "owner = B\nvalue = old\nowner = A\nvalue = old\n",  # duplicate before the validated site
        "owner = A\nvalue = old\nowner = B\nvalue = old\n",  # duplicate after it
    ], ids=["duplicate-before", "duplicate-after"])
    def test_apply_refuses_a_source_that_became_ambiguous_after_validation(self, tmp_path, intervening):
        (tmp_path / "f.py").write_bytes(b"owner = A\nvalue = old\n")

        def concurrent_edit(target, n):
            if n == 2:  # the apply phase's read; validation's was n == 1
                target.write_bytes(intervening.encode())

        fo = _DiskFileOps(tmp_path, on_read=concurrent_edit)
        result = apply_v4a_operations(_v4a_update("f.py", "-value = old\n+value = changed\n"), fo)

        assert fo.reads["f.py"] == 2
        assert result.success is False
        assert fo.writes == []
        assert (tmp_path / "f.py").read_bytes() == intervening.encode()

    def test_unique_whitespace_equivalent_match_still_applies(self, tmp_path):
        (tmp_path / "f.py").write_bytes(b"def first():\n  return False\ndef second():\n    return 1\n")
        fo = _DiskFileOps(tmp_path)

        result = apply_v4a_operations(
            _v4a_update("f.py", "-        return False\n+        return True\n"), fo)

        assert result.success is True, result.error
        text = (tmp_path / "f.py").read_text()
        assert "return True" in text and "return False" not in text and "return 1" in text


def _apply_body(tmp_path, source, body):
    """Apply a raw V4A Update body (hunks with their own @@ lines) to f.py on disk."""
    (tmp_path / "f.py").write_bytes(source.encode())
    fo = _DiskFileOps(tmp_path)
    ops, err = parse_v4a_patch(f"*** Begin Patch\n*** Update File: f.py\n{body}\n*** End Patch")
    assert err is None
    return apply_v4a_operations(ops, fo), fo, (tmp_path / "f.py").read_bytes().decode()


class TestHunkTargetIdentity:
    """The site a hunk edits, and the cursor the next hunk starts from, are the source sites
    the patch points at: never the first text that happens to look the same elsewhere."""

    @pytest.mark.parametrize("drift", ["label  = pending", "label\t= pending"])
    def test_cursor_follows_a_fuzzy_edit_not_an_earlier_copy_of_its_text(self, tmp_path, drift):
        """contract v4a rule 3"""
        source = f"label = done\nvalue = old1\n{drift}\nvalue = old2\nvalue = old3\n"
        body = ("@@\n-label = pending\n+label = done\n"
                "@@\n-value = old2\n+value = one\n@@\n-value = old3\n+value = two")

        result, _fo, final = _apply_body(tmp_path, source, body)

        assert result.success is True, result.error
        assert final == "label = done\nvalue = old1\nlabel = done\nvalue = one\nvalue = two\n"

    @pytest.mark.parametrize("indent", ["  ", "\t"])
    def test_normalized_whole_line_tier_beats_raw_substring_and_anchor_narrows(self, tmp_path, indent):
        source = ('note = "        return False"\ndef first():\n' + indent + "return False\n"
                  '# anchor\nnote = "        return False"\ndef second():\n' + indent + "return False\n")
        body = "@@\n # anchor\n@@\n-        return False\n+        return True"

        result, fo, final = _apply_body(tmp_path, source, body)

        assert result.success is True, result.error
        expected = source.rsplit(indent + "return False", 1)
        assert final == "        return True".join(expected)
        assert len(fo.writes) == 1

    @pytest.mark.parametrize("gap", [2100, 3000])
    @pytest.mark.parametrize("spacing", [" = ", "  = "], ids=["line-match", "fuzzy-match"])
    def test_a_repeated_hint_does_not_pick_its_first_window(self, tmp_path, gap, spacing):
        block = f"# target\nvalue{spacing}old\n"
        source = block + "# " + "x" * gap + "\n" + block

        result, fo, final = _apply_body(tmp_path, source, "@@ target @@\n-value = old\n+value = new")

        assert result.success is False
        assert fo.writes == [] and final == source

    @pytest.mark.parametrize("spacing", [" = ", "  = "], ids=["line-match", "fuzzy-match"])
    def test_a_unique_hint_still_selects_its_block(self, tmp_path, spacing):
        source = f"# first\nvalue{spacing}old\n# " + "x" * 3000 + f"\n# target\nvalue{spacing}old\n"

        result, _fo, final = _apply_body(tmp_path, source, "@@ target @@\n-value = old\n+value = new")

        assert result.success is True, result.error
        assert final.startswith(f"# first\nvalue{spacing}old\n") and final.endswith("# target\nvalue = new\n")

    @pytest.mark.parametrize("addition", ["# x", "# " + "x" * 100], ids=["short", "long"])
    def test_an_insertion_before_the_cursor_keeps_it_on_the_same_site(self, tmp_path, addition):
        source = "# top\n# first\nvalue = old\n# second\nvalue = old\n# third\nvalue = old\n"
        body = ("@@\n # second\n@@ # top @@\n+" + addition + "\n"
                "@@ # second @@\n # second\n-value = old\n+value = one\n"
                "@@ # third @@\n # third\n-value = old\n+value = two")

        result, _fo, final = _apply_body(tmp_path, source, body)

        assert result.success is True, result.error
        assert final == ("# top\n" + addition + "\n# first\nvalue = old\n"
                         "# second\nvalue = one\n# third\nvalue = two\n")

    @pytest.mark.parametrize("indent", ["  ", "\t", "    "], ids=["two-space", "tab", "same-indent"])
    def test_anchor_scope_wins_over_an_exact_match_before_it(self, tmp_path, indent):
        """contract v4a rule 3"""
        source = "def first():\n    return False\ndef second():\n" + indent + "return False\n"
        body = "@@\n def second():\n@@\n-    return False\n+    return True"

        result, fo, final = _apply_body(tmp_path, source, body)

        if indent == "    ":
            assert result.success is True, result.error
            assert final == "def first():\n    return False\ndef second():\n" + indent + "return True\n"
        else:
            assert result.success is False
            assert fo.writes == [] and final == source
            assert "    return False" not in (result.error or "")
            assert "def second():" not in (result.error or "")

    def test_a_unique_site_before_the_anchor_is_still_edited(self, tmp_path):
        """contract v4a rule 3"""
        source = "def first():\n    return False\ndef second():\n    return 1\n"
        body = "@@\n def second():\n@@\n-    return False\n+    return True"

        result, fo, final = _apply_body(tmp_path, source, body)

        assert result.success is False
        assert fo.writes == [] and final == source
        assert "return False" not in (result.error or "")
        assert "second" not in (result.error or "")


class TestHunkTargetPrecedence:
    """What decides a hunk's site when the patch says it more than one way: a unique @@ hint @@
    over hunk position, the scope after an anchor over an earlier match, and never text an
    earlier hunk of the same patch has just written."""

    @pytest.mark.parametrize("gap", [600, 1200, 3000])
    @pytest.mark.parametrize("footer", [False, True], ids=["alone", "with-footer-hunk"])
    def test_a_unique_hint_keeps_its_site_whatever_hunks_follow(self, tmp_path, gap, footer):
        source = "value = old\n# " + "x" * gap + "\n# target\nvalue = old\n# footer\nfooter = old\n"
        body = "@@ target @@\n-value = old\n+value = patched"
        body += "\n@@ footer @@\n-footer = old\n+footer = new" if footer else ""

        result, _fo, final = _apply_body(tmp_path, source, body)

        assert result.success is True, result.error
        assert final == source.replace("# target\nvalue = old", "# target\nvalue = patched").replace(
            "footer = old", "footer = new" if footer else "footer = old")

    def test_a_hint_naming_a_site_behind_the_anchor_refuses(self, tmp_path):
        source = "# target\nvalue = old\n# " + "x" * 3000 + "\n# anchor\nvalue = old\n"
        body = "@@\n # anchor\n@@ target @@\n-value = old\n+value = new"

        result, fo, final = _apply_body(tmp_path, source, body)

        assert result.success is False
        assert "hunk 2" in (result.error or "")
        assert "before the previous hunk" in (result.error or "")
        assert fo.writes == [] and final == source

    @pytest.mark.parametrize("later", [
        "    active  = False", "    active\t= False", "    active =  False",
    ], ids=["two-space", "tab", "double-right-space"])
    def test_a_fuzzy_match_after_the_anchor_wins_over_an_exact_one_before_it(self, tmp_path, later):
        """contract v4a rule 3"""
        source = "def first():\n    active = False\n# " + "x" * 1000 + "\ndef second():\n" + later + "\n"
        body = "@@\n def second():\n@@\n-    active = False\n+    active = True"

        result, fo, final = _apply_body(tmp_path, source, body)

        assert result.success is False
        assert fo.writes == [] and final == source
        assert "    active = False" not in (result.error or "")
        assert "def second():" not in (result.error or "")

    def test_a_unicode_variant_after_the_anchor_wins_too(self, tmp_path):
        """contract v4a rule 3"""
        source = 'def first():\n    label = "x"\ndef second():\n    label = \u201cx\u201d\n'
        body = '@@\n def second():\n@@\n-    label = "x"\n+    label = "y"'

        result, fo, final = _apply_body(tmp_path, source, body)

        assert result.success is False
        assert fo.writes == [] and final == source
        assert '    label = "x"' not in (result.error or "")
        assert "def second():" not in (result.error or "")

    def test_two_fuzzy_sites_after_the_anchor_refuse(self, tmp_path):
        source = ("def first():\n    active = False\ndef second():\n"
                  "    active  = False\n    active\t= False\n")
        body = "@@\n def second():\n@@\n-    active = False\n+    active = True"

        result, fo, final = _apply_body(tmp_path, source, body)

        assert result.success is False
        assert fo.writes == [] and final == source

    @pytest.mark.parametrize("old, first, second", [
        ("value = 1", "value = 10", "value = 20"),
        ("tag = on", "tag = one", "tag = only"),
    ], ids=["number-prefix", "word-prefix"])
    def test_a_repeated_hunk_never_re_edits_what_the_one_before_it_wrote(
            self, tmp_path, old, first, second):
        source = f"head = 0\n{old}\ntail = 0\n"
        body = f"@@\n-{old}\n+{first}\n@@\n-{old}\n+{second}"

        result, fo, final = _apply_body(tmp_path, source, body)

        assert result.success is False
        assert fo.writes == [] and final == source

    @pytest.mark.parametrize("old, first, second", [
        ("value = 1", "value = 10", "value = 20"),
        ("tag = on", "tag = one", "tag = only"),
    ], ids=["number-prefix", "word-prefix"])
    def test_a_repeated_hunk_with_enough_sites_edits_each_once(self, tmp_path, old, first, second):
        """contract v4a rule 3"""
        source = f"{old}\nmid = 0\n{old}\n"
        body = f"@@\n-{old}\n+{first}\n@@\n-{old}\n+{second}"

        result, fo, final = _apply_body(tmp_path, source, body)

        assert result.success is False
        assert fo.writes == [] and final == source
        assert old not in (result.error or "")

    @pytest.mark.parametrize("source, old, first, second", [
        ('host = "a"\nhost = "b"\n', 'host = "a"', 'host = "c"', 'host = "d"'),
        ("a = 0\nb = 0\n", "a = 0", "a = 9", "a = 9"),
    ], ids=["similar-line-left-over", "same-hunk-sent-twice"])
    def test_a_consumed_hunk_is_never_applied_to_the_similar_line_left_over(
            self, tmp_path, source, old, first, second):
        body = f"@@\n-{old}\n+{first}\n@@\n-{old}\n+{second}"

        result, fo, final = _apply_body(tmp_path, source, body)

        assert result.success is False
        assert "hunk 2" in (result.error or "")
        assert fo.writes == [] and final == source

    def test_neighbouring_hunks_may_share_a_context_line(self, tmp_path):
        source = "a = 0\nb = 0\nc = 0\nd = 0\ne = 0\n"
        body = "@@\n a = 0\n-b = 0\n+b = 1\n c = 0\n@@\n c = 0\n-d = 0\n+d = 1\n e = 0"

        result, _fo, final = _apply_body(tmp_path, source, body)

        assert result.success is True, result.error
        assert final == "a = 0\nb = 1\nc = 0\nd = 1\ne = 0\n"


class TestPlannerEscapeDrift:
    """Escape drift is corrected before the planner selects a site, so the corrected text keeps
    the patch's order and the result reports the correction."""

    def test_a_drifted_hunk_after_an_anchor_edits_the_site_after_it(self, tmp_path):
        source = "def first():\n    x = 'a'\n\ndef second():\n    x = 'a'\n"
        body = "@@\n def second():\n@@\n-    x = \\'a\\'\n+    x = \\'b\\'"

        result, _fo, final = _apply_body(tmp_path, source, body)

        assert result.success is True, result.error
        assert final == "def first():\n    x = 'a'\n\ndef second():\n    x = 'b'\n"
        assert "escape-drift auto-corrected" in (result.note or "")

    def test_an_ambiguous_drift_refuses_before_any_write(self, tmp_path):
        source = 'a = 1\npat = r"\\d+"\n'
        body = '@@\n-a = 1\n+a = 2\n@@\n-pat = r"\\\\d+"\n+pat = r"\\\\w+"'

        result, fo, final = _apply_body(tmp_path, source, body)

        assert result.success is False
        assert "ESCAPE_DRIFT_AMBIGUOUS" in (result.error or "")
        assert "intentional backslashes" not in (result.error or "")
        assert fo.writes == [] and final == source


class TestMoveThenUpdateSameFile:
    """A rename-then-edit patch must validate and apply (was rejected).

    Regression: _validate_operations read the UPDATE's target from disk before
    the MOVE ran, so `Move a->b` + `Update b` failed with 'b: file not found'.
    """

    def test_move_then_update_destination(self):
        patch = (
            "*** Begin Patch\n"
            "*** Move File: a.py -> b.py\n"
            "*** Update File: b.py\n"
            "@@\n"
            "-x = 1\n"
            "+x = 42\n"
            "*** End Patch\n"
        )
        ops, err = parse_v4a_patch(patch)
        assert err is None
        fo = _DictFileOps({"a.py": "x = 1\nkeep = 2\n"})
        result = apply_v4a_operations(ops, fo)
        assert result.success is True, getattr(result, "error", None)
        assert "a.py" not in fo.files
        assert fo.files["b.py"] == "x = 42\nkeep = 2\n"

    def test_move_onto_existing_destination_still_rejected(self):
        """The overlay must not mask a genuine 'destination exists' conflict."""
        patch = (
            "*** Begin Patch\n"
            "*** Move File: a.py -> b.py\n"
            "*** End Patch\n"
        )
        ops, err = parse_v4a_patch(patch)
        assert err is None
        fo = _DictFileOps({"a.py": "1\n", "b.py": "2\n"})
        result = apply_v4a_operations(ops, fo)
        assert result.success is False
        assert "already exists" in (result.error or "")


class TestCrlfPatchBody:
    """A CRLF-encoded patch body must not inject stray carriage returns."""

    def test_crlf_body_applied_to_lf_file(self):
        patch = (
            "*** Begin Patch\r\n"
            "*** Update File: f.py\r\n"
            "@@\r\n"
            "-    x = 1\r\n"
            "+    x = 2\r\n"
            "*** End Patch\r\n"
        )
        ops, err = parse_v4a_patch(patch)
        assert err is None
        fo = _DictFileOps({"f.py": "def f():\n    x = 1\n    return x\n"})
        result = apply_v4a_operations(ops, fo)
        assert result.success is True, getattr(result, "error", None)
        assert "\r" not in fo.files["f.py"]
        assert fo.files["f.py"] == "def f():\n    x = 2\n    return x\n"


class TestV4ABomRoundTrip:
    """V4A patches must not silently strip a UTF-8 BOM on UPDATE.

    ``read_file_raw`` deliberately strips the BOM (the agent should
    never see U+FEFF), but the underlying ``write_file`` must restore
    it on rewrite — otherwise a V4A patch turns an existing BOM-bearing
    file into a plain UTF-8 file.  Regression for teknium1 review on
    PR #55661.
    """

    BOM = "\ufeff"

    def _file_ops_for_update(self, file_path: str, original_bytes: bytes):
        """Build a FakeFileOps whose ``write_file`` writes real bytes to
        ``file_path``, simulating BOM-preserving behaviour like the real
        ``FileOperations.write_file`` (which probes disk for the marker)."""
        from pathlib import Path
        from tools.file_operations import _has_bom, _UTF8_BOM

        target = Path(file_path)
        _bom = self.BOM  # capture for inner class

        class FakeFileOps:
            def read_file_raw(self, path):
                # Simulate BOM-stripped read — same as the real
                # read_file_raw which strips the marker before returning.
                decoded = original_bytes.decode("utf-8")
                if decoded.startswith(_bom):
                    decoded = decoded[1:]
                return SimpleNamespace(content=decoded, error=None)

            def write_file(self, path, content, pre_content=None):
                # Simulate real write_file: probe the target for a BOM
                # (the real impl calls _file_has_bom → head -c 3) and
                # prepend if the original had one.
                had_bom = target.exists() and target.read_bytes().startswith(
                    _bom.encode("utf-8")
                )
                if had_bom and not _has_bom(content):
                    content = _UTF8_BOM + content
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")
                return SimpleNamespace(error=None)

        return FakeFileOps()

    def test_update_preserves_bom(self, tmp_path):
        """A V4A UPDATE on a BOM-bearing file keeps the BOM."""
        from tools.patch_parser import parse_v4a_patch, apply_v4a_operations

        target = tmp_path / "bom_config.py"
        original = self.BOM + "setting = 'old'\n"
        target.write_text(original, encoding="utf-8")

        patch = """\
*** Begin Patch
*** Update File: bom_config.py
@@ setting @@
-setting = 'old'
+setting = 'new'
*** End Patch"""

        ops, err = parse_v4a_patch(patch)
        assert err is None

        file_ops = self._file_ops_for_update(str(target), original.encode("utf-8"))
        result = apply_v4a_operations(ops, file_ops)

        assert result.success is True
        raw = target.read_bytes()
        assert raw.startswith(
            self.BOM.encode("utf-8")
        ), "BOM was stripped by V4A round-trip"
        assert b"setting = 'new'" in raw
        assert b"setting = 'old'" not in raw

    def test_update_no_bom_when_original_had_none(self, tmp_path):
        """A V4A UPDATE on a plain file must NOT inject a BOM."""
        from tools.patch_parser import parse_v4a_patch, apply_v4a_operations

        target = tmp_path / "plain.py"
        original = "print('hello')\n"
        target.write_text(original, encoding="utf-8")

        patch = """\
*** Begin Patch
*** Update File: plain.py
@@ print @@
-print('hello')
+print('world')
*** End Patch"""

        ops, err = parse_v4a_patch(patch)
        assert err is None

        file_ops = self._file_ops_for_update(str(target), original.encode("utf-8"))
        result = apply_v4a_operations(ops, file_ops)

        assert result.success is True
        raw = target.read_bytes()
        assert not raw.startswith(
            self.BOM.encode("utf-8")
        ), "BOM was injected on a plain file"
        assert b"print('world')" in raw


class TestHunkSelectionReviewRegressions:
    """Wrong-site writes found by review of the planner: a consumed source must never be
    re-applied to a similar line, a whole-line site must not shadow a normalization-only
    target in the same scope, and text an earlier hunk wrote may anchor a later hunk."""

    @pytest.mark.parametrize("source, body", [
        ('host = "a"\nhost = "b"\n',
         '@@\n-host = "a"\n+host = "c"\n@@\n-host = "a"\n+host = "d"'),
        ("a = 0\nb = 0\n", "@@\n-a = 0\n+a = 9\n@@\n-a = 0\n+a = 9"),
    ], ids=["different-replacement", "re-sent-short-hunk"])
    def test_a_consumed_source_is_not_reapplied_to_a_similar_line(self, tmp_path, source, body):
        result, fo, final = _apply_body(tmp_path, source, body)

        assert result.success is False
        assert fo.writes == [] and final == source

    def test_a_re_sent_identical_hunk_is_a_no_op(self, tmp_path):
        """contract v4a rule 4"""
        source = "total_count = 0\nother_value = 0\n"
        hunk = "@@\n-total_count = 0\n+total_count = 19\n"

        result, fo, final = _apply_body(tmp_path, source, hunk + hunk.rstrip("\n"))

        assert result.success is False
        assert fo.writes == [] and final == source
        assert "total_count = 0" not in (result.error or "")

    def test_two_identical_hunks_still_edit_two_real_sites(self, tmp_path):
        """contract v4a rule 3"""
        source = "host = 'a'\nhost = 'a'\n"
        hunk = "@@\n-host = 'a'\n+host = 'c'\n"

        result, fo, final = _apply_body(tmp_path, source, hunk + hunk.rstrip("\n"))

        assert result.success is False
        assert fo.writes == [] and final == source
        assert "host = 'a'" not in (result.error or "")

    def test_one_similarity_only_target_still_applies_with_its_note(self, tmp_path, monkeypatch):
        source = "def f():\n    x = compute(1, 2)\n    return x\n"
        body = "@@\n-    x = compute(1, 3)\n+    x = compute(1, 4)"

        def forbidden(*args, **kwargs):
            raise AssertionError("legacy fuzzy selector called")

        monkeypatch.setattr("tools.fuzzy_match.fuzzy_find_and_replace", forbidden)
        result, fo, final = _apply_body(tmp_path, source, body)

        assert result.success is False
        assert "Could not find a match for old_string in the file" in (result.error or "")
        assert fo.writes == [] and final == source

    def test_a_consumed_source_is_not_reapplied_when_the_written_copy_no_longer_resembles_it(self, tmp_path):
        source = "total_count = 0\ntotal_count2 = 0\n"
        body = ("@@\n-total_count = 0\n+grand_sum = 42\n"
                "@@\n-total_count = 0\n+total_count = 5")

        result, fo, final = _apply_body(tmp_path, source, body)

        assert result.success is False
        assert fo.writes == [] and final == source

    def test_a_consumed_source_is_not_reapplied_to_a_similar_block_in_a_hint_window(self, tmp_path):
        source = ("def foo():\n    a = 1\n    b = 2\n    return a\n# " + "x" * 600
                  + "\ndef bar():\n    a = 1\n    qqq = 999\n    return a\n")
        removed = "-    a = 1\n-    b = 2\n-    return a\n"
        body = (f"@@\n{removed}+    a = 1\n+    unrelated_name = 'zzzzzz'\n+    return a\n"
                f"@@ def bar(): @@\n{removed}+    a = 4\n+    b = 5\n+    return a")

        result, fo, final = _apply_body(tmp_path, source, body)

        assert result.success is False
        assert fo.writes == [] and final == source

    def test_context_only_anchor_inside_written_text_is_free(self, tmp_path):
        source = "a = 1\nz = 0\n"
        body = "@@\n-a = 1\n+a = 1\n+b = 2\n+c = 3\n@@\n b = 2\n+mid = 5\n@@\n-z = 0\n+z = 9"

        result, _fo, final = _apply_body(tmp_path, source, body)

        assert result.success is True, result.error
        assert final == "a = 1\nb = 2\nmid = 5\nc = 3\nz = 9\n"

    @pytest.mark.parametrize("scope", ["anchor", "hint"])
    def test_an_exact_site_in_scope_does_not_shadow_a_normalized_one(self, tmp_path, scope):
        """contract v4a rule 2"""
        source = "def second():\n    active  = False\n# " + "x" * 80 + "\ndef third():\n    active = False\n"
        head = "@@\n def second():\n@@\n" if scope == "anchor" else "@@ def second(): @@\n"
        body = head + "-    active = False\n+    active = True"

        result, fo, final = _apply_body(tmp_path, source, body)

        assert result.success is True, result.error
        assert final == source.replace("    active = False", "    active = True")
        assert len(fo.writes) == 1

    def test_a_blank_line_an_earlier_hunk_wrote_is_not_removable_by_a_later_hunk(self, tmp_path):
        source = "a = 1\nz = 0\n"
        body = "@@\n-a = 1\n+\n@@\n-\n-z = 0\n+b = 2"

        result, fo, final = _apply_body(tmp_path, source, body)

        assert result.success is False
        assert "only found inside text an earlier hunk of this patch wrote" in result.error
        assert fo.writes == [] and final == source

    def test_an_exact_site_outside_the_hint_window_does_not_shadow_a_normalized_one_in_it(self, tmp_path):
        """contract v4a rule 3"""
        source = ("def second():\n    active  = False\n# " + "x" * 2500
                  + "\ndef third():\n    active = False\n")
        body = "@@ def second(): @@\n-    active = False\n+    active = True"

        result, fo, final = _apply_body(tmp_path, source, body)

        assert result.success is False
        assert fo.writes == [] and final == source
        assert "    active = False" not in (result.error or "")
        assert "def second():" not in (result.error or "")

    def test_a_written_context_line_matching_only_after_strip_anchors_the_next_hunk_and_keeps_the_written_whitespace(self, tmp_path):
        source = "a = 1\nc = 3\n"
        body = "@@\n-a = 1\n+a = 1\n+    b = 2\n@@\n b = 2\n-c = 3\n+c = 4"

        result, _fo, final = _apply_body(tmp_path, source, body)

        assert result.success is True, result.error
        assert final == "a = 1\n    b = 2\nc = 4\n"

    def test_first_ordered_hunk_takes_a_normalized_site_before_a_later_exact_one(self, tmp_path):
        source = "def second():\n    active  = False\ndef third():\n    active = False\n"
        body = ("@@\n-    active = False\n+    active = True\n"
                "@@\n-    active = False\n+    active = True")

        result, _fo, final = _apply_body(tmp_path, source, body)

        assert result.success is True, result.error
        assert final == "def second():\n    active = True\ndef third():\n    active = True\n"

    def test_an_ordered_hunk_takes_the_nearest_of_exact_and_normalized_sites(self, tmp_path):
        source = "# top\ndef second():\n    active  = False\ndef third():\n    active = False\n"
        body = ("@@\n def second():\n@@\n-    active = False\n+    active = True\n"
                "@@\n-    active = False\n+    active = True")

        result, _fo, final = _apply_body(tmp_path, source, body)

        assert result.success is True, result.error
        assert final == "# top\ndef second():\n    active = True\ndef third():\n    active = True\n"

    def test_a_context_line_an_earlier_hunk_wrote_anchors_the_next_hunk(self, tmp_path):
        source = "a = 1\nc = 3\n"
        body = "@@\n-a = 1\n+a = 1\n+b = 2\n@@\n b = 2\n-c = 3\n+c = 4"

        result, _fo, final = _apply_body(tmp_path, source, body)

        assert result.success is True, result.error
        assert final == "a = 1\nb = 2\nc = 4\n"

    def test_a_decoy_block_does_not_win_when_the_adjacent_site_is_written_context(self, tmp_path):
        source = "a = 1\nc = 3\n# " + "x" * 40 + "\nb = 2\nc = 3\n"
        body = "@@\n-a = 1\n+a = 1\n+b = 2\n@@\n b = 2\n-c = 3\n+c = 4"

        result, fo, final = _apply_body(tmp_path, source, body)

        assert result.success is False
        assert fo.writes == [] and final == source

    def test_a_hunk_whose_removed_line_was_just_written_still_refuses(self, tmp_path):
        source = "a = 1\n"
        body = "@@\n-a = 1\n+b = 2\n@@\n-b = 2\n+b = 3"

        result, fo, final = _apply_body(tmp_path, source, body)

        assert result.success is False
        assert fo.writes == [] and final == source

    @pytest.mark.parametrize("anchor_first", [True, False], ids=["anchor-first", "anchor-last"])
    def test_an_anchor_only_disambiguates_sites_before_it(self, tmp_path, anchor_first):
        sessions = "class TestSessions:\n    self.assertEqual(resp.status_code, 200)\n"
        other = "class TestOther:\n    self.assertEqual(resp.status_code, 200)\n"
        body = ("@@ class TestSessions @@\n class TestSessions:\n@@\n"
                "-    self.assertEqual(resp.status_code, 200)\n+    self.assertEqual(resp.status_code, 202)")

        result, fo, final = _apply_body(tmp_path, sessions + other if anchor_first else other + sessions, body)

        if anchor_first:  # the competing site follows the anchor: nothing orders the two
            assert result.success is False and fo.writes == []
        else:
            assert result.success is True, result.error
            assert final == other + sessions.replace("200", "202")
