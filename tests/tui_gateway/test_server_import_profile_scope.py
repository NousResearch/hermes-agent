"""A first Desktop import inside a served profile must not redefine the launch home."""

import os
from pathlib import Path
import subprocess
import sys
import textwrap


def test_first_import_in_secondary_profile_preserves_build_scope(tmp_path):
    launch = tmp_path / ".hermes"
    work = launch / "profiles" / "work"
    work.mkdir(parents=True)
    env = {**os.environ, "HOME": str(tmp_path), "HERMES_HOME": str(launch),
           "HERMES_DISABLE_LAZY_INSTALLS": "1"}
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent("""
            from pathlib import Path
            import os
            from hermes_constants import (
                get_hermes_home, set_hermes_home_override, reset_hermes_home_override)
            launch = Path(os.environ["HERMES_HOME"])
            work = launch / "profiles" / "work"
            token = set_hermes_home_override(str(work))
            try:
                from tui_gateway import server
            finally:
                reset_hermes_home_override(token)
            assert server._hermes_home == launch, (server._hermes_home, launch)
            assert server._profile_home("default") is None
            home = server._profile_home("work")
            assert home == work, home
            scopes = server._bind_build_profile_scopes(str(home))
            try:
                assert get_hermes_home() == work
                assert server._active_config_path() == work / "config.yaml"
            finally:
                server._release_build_profile_scopes(scopes)
            assert get_hermes_home() == launch
        """)], cwd=Path(__file__).resolve().parents[2], env=env,
        capture_output=True, check=False, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
