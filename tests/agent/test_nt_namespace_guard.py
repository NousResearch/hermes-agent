"""Windows NT/device-namespace paths are rejected on the RAW string, before any resolution.

On Windows, merely resolving ``\\??\\UNC\\host\\share`` (or the ``\\\\?\\UNC\\`` /
``GLOBALROOT`` re-entry forms) initiates SMB authentication and leaks the user's
NTLM hash, and the prefixes bypass the Win32 normalization that prefix denylists
rely on. So the guard must fire on the model-supplied string before
``resolve()``/``realpath()``/the task-base join, on every platform.
"""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from agent.file_safety import (
    get_read_block_error,
    get_write_denied_error,
    is_nt_namespace_path,
)

BLOCKED_PATHS = [
    "\\??\\UNC\\attacker.example\\share\\x",        # NT object namespace — the canonical leak form
    "\\??\\C:\\Windows\\System32\\config\\SAM",
    "/??/UNC/attacker.example/share/x",             # forward-slash spelling
    "\\\\.\\PhysicalDrive0",                        # Win32 device namespace
    "\\\\.\\pipe\\evil",
    "//./pipe/evil",
    "\\\\?\\UNC\\attacker.example\\share\\x",        # extended-length UNC (remote host)
    "\\\\?\\unc\\attacker.example\\share\\x",        # case-insensitive
    "\\\\?\\GLOBALROOT\\Device\\HarddiskVolume1\\x",  # NT-namespace re-entry
    "//?/UNC/attacker.example/share/x",
]

ALLOWED_PATHS = [
    "/tmp/test.py",
    "C:\\Users\\me\\notes.txt",
    "~/projects/readme.md",
    "relative/path.txt",
    "\\\\?\\C:\\Users\\me\\notes.txt",   # extended-length LOCAL drive: routine, no remote-auth trigger
    "\\\\server\\share\\file.txt",       # plain UNC share: separate policy question, not this guard
    "//server/share/file.txt",
    "/tmp/??/weird-dir/file",            # '??' mid-path is data, not a namespace marker
]


class TestNtNamespaceGuard(unittest.TestCase):
    def test_predicate_and_both_chokepoint_classifiers(self):
        for p in BLOCKED_PATHS:
            self.assertTrue(is_nt_namespace_path(p), p)
            self.assertIn("NT/device namespace", get_read_block_error(p) or "", p)
            self.assertIn("Write denied", get_write_denied_error(p) or "", p)
        for p in ALLOWED_PATHS:
            self.assertFalse(is_nt_namespace_path(p), p)
            self.assertNotIn("NT/device namespace", get_read_block_error(p) or "", p)
            self.assertNotIn("NT/device namespace", get_write_denied_error(p) or "", p)

    def test_file_tools_reject_raw_string_without_resolving(self):
        """Every file-tool entry — and the sibling paths that touch a file path before
        the tool runs (checkpoint helper, ACP file bridge, @file: references) — refuses
        BEFORE the task-base join / resolve: the resolve is the leak, and on POSIX the
        join would hide the prefix."""
        from pathlib import Path

        from agent import acp_client, context_references, tool_executor
        from tools.builtin.files.tool import patch_tool, read_file_tool, search_tool, write_file_tool

        bad = "\\??\\UNC\\attacker.example\\share\\x"
        real_resolve, real_realpath = Path.resolve, os.path.realpath

        # Refuse only the model-supplied path: the tools legitimately resolve other paths on
        # the way (the per-test HERMES_HOME's registry key), and whether that resolve is still
        # cached depends on which test imported the tools first.
        def resolve(self, *args, **kwargs):
            if "attacker.example" in str(self):
                raise AssertionError("must not resolve")
            return real_resolve(self, *args, **kwargs)

        def realpath(path, *args, **kwargs):
            if "attacker.example" in os.fsdecode(path):
                raise AssertionError("must not realpath")
            return real_realpath(path, *args, **kwargs)

        with patch("agent.file_safety.Path") as fs_path, \
                patch("tools.builtin.files.tool._resolve_path_for_task") as ft_resolve, \
                patch("tools.builtin.files.guards._resolve_path_for_task") as wg_resolve, \
                patch("terminal_backends.workspace_paths._resolve_path_for_task") as ckpt_resolve, \
                patch.object(Path, "resolve", resolve), \
                patch.object(os.path, "realpath", realpath):
            results = [
                read_file_tool(bad),
                write_file_tool(bad, "data"),
                patch_tool(mode="replace", path=bad, old_string="a", new_string="b"),
                search_tool("x", path=bad),
            ]
            checkpoint_agent = SimpleNamespace(_checkpoint_mgr=MagicMock(enabled=True))
            tool_executor._ensure_file_checkpoint(checkpoint_agent, "write_file", {"path": bad}, "default")
            checkpoint_agent._checkpoint_mgr.ensure_checkpoint.assert_not_called()
            for fs_handler in (acp_client._fs_read_text_file, acp_client._fs_write_text_file):
                with self.assertRaisesRegex(PermissionError, "NT/device namespace"):
                    fs_handler({"path": bad, "content": "x"}, "/tmp")
            with self.assertRaisesRegex(ValueError, "NT/device namespace"):
                context_references._resolve_path(Path("/tmp"), bad)
            fs_path.assert_not_called()
            ft_resolve.assert_not_called()
            wg_resolve.assert_not_called()
            ckpt_resolve.assert_not_called()
        for r in results:
            self.assertIn("NT/device namespace", r)


if __name__ == "__main__":
    unittest.main()
