"""Offline regression tests for the bundled Microsoft Office skill."""

import importlib.util
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

RENDERER = (
    Path(__file__).resolve().parents[2]
    / "skills/productivity/microsoft-office/scripts/pptx_render.py"
)


class PowerPointRenderTests(TestCase):
    def setUp(self):
        tmp = self.enterContext(TemporaryDirectory())
        self.out_dir = Path(tmp) / "render"
        spec = importlib.util.spec_from_file_location("office_pptx_render", RENDERER)
        assert spec is not None and spec.loader is not None
        self.renderer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.renderer)
        self.tools = self.enterContext(
            patch.object(self.renderer, "find_tools", return_value=("soffice", "pdftoppm", []))
        )

    def configure_splitter(self, outputs):
        values = iter(outputs)

        def run(argv, **_kwargs):
            if argv[0] == "soffice":
                Path(argv[argv.index("--outdir") + 1], "deck.pdf").touch()
            else:
                for page, content in enumerate(next(values), 1):
                    Path(f"{argv[-1]}-{page}.png").write_bytes(content)
            return CompletedProcess(argv, 0, "", "")

        self.enterContext(patch.object(self.renderer.subprocess, "run", side_effect=run))

    def test_manifest_lists_only_current_run_images(self):
        self.configure_splitter([(b"old",) * 4, (b"new",) * 2])
        old = self.renderer.render("old.pptx", str(self.out_dir), "slide", 100)
        self.assertEqual(len(old["files"]), 4)
        unrelated = self.out_dir / "slidesheet-1.png"
        unrelated.write_bytes(b"unrelated")

        new = self.renderer.render("new.pptx", str(self.out_dir), "slide", 100)

        self.assertEqual(new, {"rendered": True, "files": old["files"][:2]})
        self.assertEqual([Path(path).read_bytes() for path in new["files"]], [b"new"] * 2)
        self.assertEqual([Path(path).read_bytes() for path in old["files"][2:]], [b"old"] * 2)
        self.assertEqual(unrelated.read_bytes(), b"unrelated")

    def test_render_into_directory_with_glob_metacharacters(self):
        self.out_dir = self.out_dir / "report [v2]"
        self.configure_splitter([(b"current",)])

        result = self.renderer.render("deck.pptx", str(self.out_dir), "slide", 100)

        expected = self.out_dir / "slide-1.png"
        self.assertEqual(result, {"rendered": True, "files": [str(expected)]})
        self.assertEqual(expected.read_bytes(), b"current")

    def test_successful_splitter_with_no_images_is_an_error(self):
        self.configure_splitter([()])
        self.out_dir.mkdir()
        (self.out_dir / "slide-1.png").write_bytes(b"old")
        with self.assertRaisesRegex(SystemExit, "produced no slide images"):
            self.renderer.render("empty.pptx", str(self.out_dir), "slide", 100)

    def test_missing_tools_reported_without_creating_output(self):
        self.tools.return_value = None, "pdftoppm", ["soffice"]
        result = self.renderer.render("deck.pptx", str(self.out_dir), "slide", 100)
        self.assertFalse(result["rendered"])
        self.assertEqual(result["missing"], ["soffice"])
        self.assertIn("pptx_read.py --outline", result["guidance"])
        self.assertFalse(self.out_dir.exists())
