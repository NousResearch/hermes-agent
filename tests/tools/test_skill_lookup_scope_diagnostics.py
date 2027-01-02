"""A lookup miss describes discovery scope, not machine-wide installation."""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.skills_tool import locate_skill


class SkillLookupScopeDiagnosticsTests(unittest.TestCase):
    def test_missing_skill_reports_searched_roots_without_claiming_absence(self):
        roots = [(1, Path("profile/skills")), (3, Path("shared/skills"))]
        with patch("tools.skills_tool._collect_skill_candidates", return_value=[]), patch(
            "tools.skills_tool.find_all_skills", return_value=[]
        ):
            error, skill_dir, skill_md = locate_skill("servicestudio-mcp-oml", None, roots)
        assert error is not None
        result = json.loads(error)
        self.assertFalse(result["success"])
        self.assertIsNone(skill_dir)
        self.assertIsNone(skill_md)
        self.assertEqual(result.get("searched_dirs"), [str(root) for _, root in roots])
        self.assertIn("configured skill search paths", result["error"])
        self.assertIn("does not prove", result["hint"])
        self.assertIn("skills.external_dirs", result["hint"])

    def test_no_roots_does_not_claim_skills_are_uninstalled(self):
        error, _, _ = locate_skill("example", None, [])
        assert error is not None
        result = json.loads(error)
        self.assertEqual(result.get("searched_dirs"), [])
        self.assertIn("does not prove", result["hint"])


if __name__ == "__main__":
    unittest.main()