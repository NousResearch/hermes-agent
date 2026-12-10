"""patch V4A provider gate (#95681).

V4A is the OpenAI apply_patch dialect; the dual-mode schema taxed every
non-OpenAI session ~149 tok/call for a format their models weren't
trained on. Base schema = replace-only (path/old/new required); the V4A
`patch` param renders only for OpenAI-family mains. The handler accepts
both shapes from any model and tells them apart by the arguments (#156764).
"""
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import tools.builtin.files.tool as ft
from tools.builtin.files.v4a import patch_shape


def _family(prov, model):
    with patch("agent.auxiliary_client._read_main_provider", return_value=prov), \
         patch("agent.auxiliary_client._read_main_model", return_value=model):
        return ft._is_openai_family_main()


def _override(prov, model):
    with patch("agent.auxiliary_client._read_main_provider", return_value=prov), \
         patch("agent.auxiliary_client._read_main_model", return_value=model):
        return ft._patch_schema_overrides()


class TestPatchV4AGate(unittest.TestCase):
    def test_family_detector(self):
        for prov, model, want in [
            ("openai", "gpt-5.2", True),
            ("openai-codex", "codex-large", True),
            ("azure-openai", "deploy-x", True),
            ("openrouter", "openai/gpt-5.2", True),
            ("nous", "openai/o5-mini", True),
            ("openrouter", "anthropic/claude-sonnet-4", False),
            ("anthropic", "claude-fable-5", False),
            ("nous", "hermes-4-405b", False),
            ("", "", False),
        ]:
            self.assertEqual(_family(prov, model), want, (prov, model))


    def test_openai_family_gets_v4a_layer(self):
        o = _override("openai", "gpt-5.2")
        self.assertIn("patch", o["parameters"]["properties"])
        self.assertNotIn("mode", o["parameters"]["properties"])
        # Either shape is a whole call, so no parameter may be required.
        self.assertNotIn("required", o["parameters"])

    def test_non_openai_gets_no_override(self):
        self.assertEqual(_override("anthropic", "claude-fable-5"), {})

    def test_handler_accepts_both_shapes_regardless(self):
        """Wire compat: replace works without mode; V4A applies even from
        sessions whose schema never advertised it."""
        work = tempfile.mkdtemp(prefix="v4a_t_")
        f1 = os.path.join(work, "a.txt")
        open(f1, "w").write("alpha beta\n")
        r = json.loads(ft.patch_tool(path=f1, old_string="beta", new_string="B"))
        self.assertFalse(r.get("error"), r)
        v4a = (
            "*** Begin Patch\n"
            f"*** Update File: {f1}\n@@\n-alpha B\n+A B\n"
            "*** End Patch"
        )
        r = json.loads(ft.patch_tool(mode="patch", patch=v4a))
        self.assertFalse(r.get("error"), r)
        self.assertEqual(open(f1).read().strip(), "A B")


class TestPatchShapeFromArguments(unittest.TestCase):
    """#156764: the call's arguments pick the edit; ``mode`` is not needed."""

    def setUp(self):
        work = tempfile.mkdtemp(prefix="v4a_shape_")
        self.f1 = os.path.join(work, "a.txt")
        with open(self.f1, "w") as fh:
            fh.write("alpha beta\n")
        self.v4a = f"*** Begin Patch\n*** Update File: {self.f1}\n@@\n-alpha beta\n+A B\n*** End Patch"

    def _read(self):
        with open(self.f1) as fh:
            return fh.read()

    def test_v4a_without_mode_applies(self):
        r = json.loads(ft._handle_patch({"patch": self.v4a}, task_id="shape-v4a"))
        self.assertFalse(r.get("error"), r)
        self.assertEqual(self._read(), "A B\n")

    def test_v4a_with_blank_replace_fields_applies(self):
        """Strict-schema clients send every field; unused ones arrive empty."""
        args = {"patch": self.v4a, "path": "", "old_string": "", "new_string": "", "replace_all": False}
        r = json.loads(ft._handle_patch(args, task_id="shape-blank"))
        self.assertFalse(r.get("error"), r)
        self.assertEqual(self._read(), "A B\n")

    def test_replace_without_mode_applies(self):
        r = json.loads(ft._handle_patch({"path": self.f1, "old_string": "beta", "new_string": "B", "patch": None},
                                        task_id="shape-replace"))
        self.assertFalse(r.get("error"), r)
        self.assertEqual(self._read(), "alpha B\n")

    def test_both_or_neither_shape_is_one_error_naming_both(self):
        for args in ({"path": self.f1, "old_string": "beta", "new_string": "B", "patch": self.v4a},
                     {"replace_all": True}, {"patch": "   "}):
            r = json.loads(ft._handle_patch(args, task_id="shape-bad"))
            self.assertIn("old_string", r["error"], args)
            self.assertIn("Begin Patch", r["error"], args)
        self.assertEqual(self._read(), "alpha beta\n")

    def test_legacy_mode_still_works_and_breaks_a_tie(self):
        r = json.loads(ft._handle_patch({"mode": "replace", "path": self.f1, "old_string": "beta",
                                         "new_string": "B", "patch": self.v4a}, task_id="shape-tie"))
        self.assertFalse(r.get("error"), r)
        self.assertEqual(self._read(), "alpha B\n")

    def test_legacy_v4a_mode_breaks_a_tie(self):
        r = json.loads(ft._handle_patch({"mode": "patch", "path": self.f1, "old_string": "beta",
                                         "new_string": "B", "patch": self.v4a}, task_id="shape-tie-v4a"))
        self.assertFalse(r.get("error"), r)
        self.assertEqual(self._read(), "A B\n")

    def test_non_string_mode_in_a_tie_is_the_shape_error(self):
        for mode in ([], {}, 1):
            args = {"mode": mode, "path": self.f1, "old_string": "beta", "new_string": "B", "patch": self.v4a}
            self.assertIsNone(patch_shape(args), mode)
            r = json.loads(ft._handle_patch(args, task_id="shape-tie-bad-mode"))
            self.assertIn("Begin Patch", r["error"], mode)
        self.assertEqual(self._read(), "alpha beta\n")


if __name__ == "__main__":
    unittest.main()
