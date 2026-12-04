"""Native Windows host relaunch regression tests; no real process is launched."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from hermes_cli import gateway, gateway_windows
import hermes_constants


class WindowsHostRelaunchTests(unittest.TestCase):
    def setUp(self):
        scratch = Path(os.environ.get("TMPDIR") or hermes_constants.get_hermes_home() / "cache" / "scratch")
        scratch.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.named = self.root / "profiles" / "sage"
        self.named.mkdir(parents=True)

    def test_host_launchers_explicitly_select_default(self):
        with patch.object(gateway_windows, "_hermes_home", return_value=self.root), \
             patch.object(hermes_constants, "get_default_hermes_root", return_value=self.root), \
             patch.object(gateway, "get_python_path", return_value="python.exe"), \
             patch.object(gateway_windows, "_stable_gateway_working_dir", return_value=str(self.root)):
            settings = gateway_windows._launcher_settings()
        self.assertEqual(settings[3], "--profile default")
        for renderer in (gateway_windows._build_gateway_cmd_script, gateway_windows._build_gateway_vbs_script):
            self.assertIn("--profile", renderer(*settings))
            self.assertIn("default", renderer(*settings))

    def test_named_launcher_keeps_named_selector(self):
        with patch.object(gateway_windows, "_hermes_home", return_value=self.named), \
             patch.object(hermes_constants, "get_default_hermes_root", return_value=self.root), \
             patch.object(gateway, "get_python_path", return_value="python.exe"), \
             patch.object(gateway_windows, "_stable_gateway_working_dir", return_value=str(self.root)):
            self.assertEqual(gateway_windows._launcher_settings()[3], "--profile sage")

    def test_custom_home_is_not_redirected_to_default(self):
        custom = self.root / "standalone"
        with patch.object(gateway_windows, "_hermes_home", return_value=custom), \
             patch.object(hermes_constants, "get_default_hermes_root", return_value=self.root), \
             patch.object(gateway, "get_python_path", return_value="python.exe"), \
             patch.object(gateway_windows, "_stable_gateway_working_dir", return_value=str(self.root)):
            self.assertEqual(gateway_windows._launcher_settings()[3], "")

    def test_host_restart_command_explicitly_selects_default(self):
        with patch("hermes_cli._launchers.runtime_command", side_effect=lambda root, args: args):
            self.assertEqual(gateway._gateway_run_args_for_profile("default"),
                             ["--profile", "default", "gateway", "run", "--replace"])
            self.assertEqual(gateway._gateway_run_args_for_profile("sage"),
                             ["--profile", "sage", "gateway", "run", "--replace"])

    def test_windows_host_watcher_does_not_overlay_updater_home(self):
        launches = []
        argv = ["python.exe", "-m", "hermes_cli.main", "--profile", "default", "gateway", "run"]
        with patch.object(gateway_windows, "_hermes_home", return_value=self.named), \
             patch.object(gateway, "restart_watcher_env", return_value={"HERMES_HOME": str(self.root)}) as watcher_env, \
             patch.object(gateway.subprocess, "Popen", side_effect=lambda a, **k: launches.append((a, k))):
            self.assertTrue(gateway._spawn_gateway_restart_watcher(31836, argv, host=True))
        import ast
        tree = ast.parse(launches[0][0][2])
        overlay = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                       and any(isinstance(t, ast.Name) and t.id == "_respawn_env_overlay" for t in n.targets))
        self.assertEqual(Path(overlay["HERMES_HOME"]), self.root)
        watcher_env.assert_called_once_with(argv, host=True, home=None)
        self.assertEqual(Path(launches[0][1]["env"]["HERMES_HOME"]), self.root)


if __name__ == "__main__":
    unittest.main()
