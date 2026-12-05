"""Regression tests for Windows runtime dir persistence and unstamped store resolution."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hermes_cli.source_stamp import write_source_stamp
from hermes_cli.update_lock import read_live_update
from pm.environments import store_root


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=repo,
        text=True,
        capture_output=True,
        check=True,
        env={"HOME": str(repo.parent), "PATH": os.environ["PATH"]},
    )
    return result.stdout.strip()


class TestRuntimeResilience(unittest.TestCase):
    def setUp(self) -> None:
        self.original_env = os.environ.get("HERMES_RUNTIME_DIR")

    def tearDown(self) -> None:
        if self.original_env is not None:
            os.environ["HERMES_RUNTIME_DIR"] = self.original_env
        elif "HERMES_RUNTIME_DIR" in os.environ:
            del os.environ["HERMES_RUNTIME_DIR"]

    def test_unicode_path_roundtrip(self) -> None:
        """Non-ASCII user profile paths survive UTF-8 encoding and Path resolution."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            unicode_root = Path(tmp_dir) / "Kullanıcı_Örnek_Çağdaş" / "hermes-agent"
            unicode_root.mkdir(parents=True, exist_ok=True)
            self.assertTrue(unicode_root.is_dir())
            self.assertEqual(str(unicode_root).encode("utf-8").decode("utf-8"), str(unicode_root))

    def test_hermes_runtime_dir_honored(self) -> None:
        """HERMES_RUNTIME_DIR is honored when honor_runtime_override=True."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            fake_store = (Path(tmp_dir) / "runtime").resolve()
            fake_store.mkdir()
            os.environ["HERMES_RUNTIME_DIR"] = str(fake_store)
            self.assertEqual(store_root(Path(tmp_dir), honor_runtime_override=True), fake_store)

    def test_write_source_stamp_preserves_runtime_dir(self) -> None:
        """Rewriting install-stamp.json via write_source_stamp preserves existing runtimeDir."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            base = Path(tmp_dir)
            repo = base / "repo"
            repo.mkdir()
            _git(repo, "init", "-q")
            _git(repo, "config", "user.name", "Hermes Test")
            _git(repo, "config", "user.email", "hermes@example.invalid")
            (repo / "tracked").write_text("release\n", encoding="utf-8")
            _git(repo, "add", "tracked")
            _git(repo, "commit", "-qm", "release")
            _git(repo, "tag", "v0.21.4")

            custom_runtime = (base / "custom_runtime").resolve()
            custom_runtime.mkdir()
            (repo / "install-stamp.json").write_text(
                json.dumps({"commit": "abc1234", "runtimeDir": str(custom_runtime)}),
                encoding="utf-8",
            )

            written = write_source_stamp(repo)
            self.assertIsNotNone(written)
            self.assertEqual(written.get("runtimeDir"), str(custom_runtime))
            stored = json.loads((repo / "install-stamp.json").read_text(encoding="utf-8-sig"))
            self.assertEqual(stored.get("runtimeDir"), str(custom_runtime))

    def test_unstamped_store_falls_back_to_committed_venv_pyvenv_cfg(self) -> None:
        """Without HERMES_RUNTIME_DIR or runtimeDir, store_root inspects committed venv pyvenv.cfg."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            base = Path(tmp_dir).resolve()
            repo = base / "repo"
            repo.mkdir()
            custom_store = base / "custom_store"
            python_home = custom_store / "python-3.14.9"
            python_home.mkdir(parents=True)
            (custom_store / "facts.json").write_text("{}", encoding="utf-8")

            venv = base / "committed_venv"
            venv.mkdir()
            (venv / "pyvenv.cfg").write_text(f"home = {python_home}\n", encoding="utf-8")

            # Even when HERMES_RUNTIME_DIR points elsewhere, honor_runtime_override=False ignores it
            os.environ["HERMES_RUNTIME_DIR"] = str(base / "other_override")
            with patch("pm.environments.committed_venv", return_value=venv):
                resolved = store_root(repo, honor_runtime_override=False)
            self.assertEqual(resolved, custom_store)

    def test_dead_update_marker_reclaimed_on_read(self) -> None:
        """Dead .hermes-update-in-progress markers are reclaimed by read_live_update."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            marker = Path(tmp_dir) / ".hermes-update-in-progress"
            marker.write_text("999999\n1700000000.0\nct:1700000000.0\n", encoding="utf-8")
            self.assertTrue(marker.is_file())
            live = read_live_update(path=marker, install_root=Path(tmp_dir))
            self.assertIsNone(live)
            self.assertFalse(marker.is_file())


if __name__ == "__main__":
    unittest.main()
