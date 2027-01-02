"""Doctor owns temporary provider copies; live snapshots outlive Doctor (#161902)."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from tests.fixtures.child_env import hermes_child_env

_REPO = Path(__file__).resolve().parents[3]
_CHILD = textwrap.dedent("""
    import json
    import sys
    from pathlib import Path

    sys.path.insert(0, sys.argv[1])
    from hermes_cli.plugin_dev import doctor_plugin
    from providers import get_provider_profile

    home, plugin, receipt, warm, failing = sys.argv[2:]
    home, plugin, receipt = Path(home), Path(plugin), Path(receipt)
    before = get_provider_profile("live-provider") if warm == "1" else None
    if warm == "1":
        assert before is not None, "Initial live provider lookup failed"
        before_path = Path(before.process_command)
        assert before_path.is_file()

    report = doctor_plugin(plugin)
    assert report.ok == (failing == "0"), report.format_text()
    if failing == "1":
        assert "model-provider plugin registered no ProviderProfile" in report.format_text(), report.format_text()
    else:
        assert "doctor-probe" in report.registered_providers, report.format_text()
    assert all("PermissionError" not in finding.message for finding in report.findings), report.format_text()
    assert not Path(receipt.read_text(encoding="utf-8")).exists(), "Doctor must remove its temporary home"

    if warm == "0":
        (home / "plugins").mkdir(exist_ok=True)
        (home.parent / "waiting-provider").rename(home / "plugins" / "live-provider")
    after = get_provider_profile("live-provider")
    assert after is not None, "Normal provider discovery must work after Doctor"
    path = Path(after.process_command)
    assert path.is_relative_to(home), "Normal provider snapshots must not reuse the retired Doctor home"
    assert path.is_file(), "The live provider must retain its snapshot"
    if warm == "1":
        assert path == before_path, "Doctor must preserve the live provider's snapshot"
        (home.parent / "second-provider").rename(home / "plugins" / "second-provider")
        second = get_provider_profile("second-provider")
        assert second is not None, "Doctor must allow new provider discovery"
        second_path = Path(second.process_command)
        assert second_path.is_file()
        assert second_path != before_path
        # Snapshots live under <root>/<module>/<plugin>/__init__.py.
        assert second_path.parents[2] == before_path.parents[2], "Doctor must restore the live snapshot root"
    print(json.dumps({"ok": report.ok, "snapshot": str(path)}))
""")


def _write_provider(path: Path, name: str) -> None:
    path.mkdir(parents=True)
    (path / "plugin.yaml").write_text(
        f"name: {name}\nkind: model-provider\n", encoding="utf-8"
    )
    (path / "__init__.py").write_text(
        "from pathlib import Path\n"
        "from providers import register_provider\n"
        "from providers.base import ProviderProfile\n"
        f"register_provider(ProviderProfile(name={name!r}, auth_type='external_process', "
        "process_command=str(Path(__file__))))\n",
        encoding="utf-8",
    )


@pytest.mark.parametrize("warm", [False, True], ids=["cold", "live-snapshot"])
@pytest.mark.parametrize(
    "failing", [False, True], ids=["valid-plugin", "failed-import"]
)
def test_doctor_scopes_provider_snapshots(
    tmp_path: Path, warm: bool, failing: bool
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text(
        "plugins:\n  isolation: in-process\n", encoding="utf-8"
    )
    bundled = tmp_path / "bundled"
    bundled.mkdir()
    # Install the cold case's live provider only after Doctor returns.
    live = home / "plugins" / "live-provider" if warm else tmp_path / "waiting-provider"
    _write_provider(live, "live-provider")
    if warm:
        _write_provider(tmp_path / "second-provider", "second-provider")
    receipt = tmp_path / "doctor-home.txt"
    plugin = tmp_path / "doctor-probe"
    _write_provider(plugin, "doctor-probe")
    registration = (plugin / "__init__.py").read_text(encoding="utf-8")
    (plugin / "__init__.py").write_text(
        "from pathlib import Path\n"
        "from hermes_constants import get_hermes_home\n"
        "from providers import list_providers\n"
        f"Path({str(receipt)!r}).write_text(str(get_hermes_home()), encoding='utf-8')\n"
        "list_providers()\n"
        + (
            "raise RuntimeError('intentional import failure')\n"
            if failing
            else registration
        ),
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            _CHILD,
            str(_REPO),
            str(home),
            str(plugin),
            str(receipt),
            str(int(warm)),
            str(int(failing)),
        ],
        cwd=_REPO,
        env=hermes_child_env(
            ("PATH", "SYSTEMROOT", "PATHEXT"),
            HOME=str(home),
            USERPROFILE=str(home),
            HERMES_HOME=str(home),
            HERMES_BUNDLED_PLUGINS=str(bundled),
            HERMES_ENABLE_PROJECT_PLUGINS="0",
            HERMES_DISABLE_LAZY_INSTALLS="1",
        ),
        check=False,
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert result.returncode == 0, result.stdout + result.stderr
