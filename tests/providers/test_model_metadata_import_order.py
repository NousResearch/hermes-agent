"""Provider discovery must not run while model metadata is being imported."""

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_model_metadata_import_does_not_break_provider_plugin(tmp_path):
    home = tmp_path / "hermes"
    plugin = home / "plugins" / "model-providers" / "metadata-import-probe"
    plugin.mkdir(parents=True)
    (home / "config.yaml").write_text("plugins:\n  isolation: in-process\n", encoding="utf-8")
    (plugin / "__init__.py").write_text(
        "import hermes_cli.models\n"
        "from providers import register_provider\n"
        "from providers.base import ProviderProfile\n"
        "register_provider(ProviderProfile(name='metadata-import-probe', "
        "aliases=('metadata-import-alias',), base_url='https://probe.example/v1'))\n",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env.pop("HERMES_PROFILE", None)
    env.update(HERMES_HOME=str(home), HERMES_CONFIG_BACKEND="file", PYTHONPATH=str(REPO_ROOT))

    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import hermes_bootstrap; "
            "from agent.model_metadata import _infer_provider_from_url, _strip_provider_prefix; "
            "from providers import get_provider_profile; "
            "assert get_provider_profile('metadata-import-probe') is not None; "
            "assert _strip_provider_prefix('metadata-import-alias:model-name') == 'model-name'; "
            "assert _infer_provider_from_url('https://probe.example/v1') == 'metadata-import-probe'",
        ],
        cwd=REPO_ROOT,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert probe.returncode == 0, probe.stdout + probe.stderr
    # Discovery can retry a failed plugin on the explicit lookup above. Check
    # startup too, so recovery cannot hide the earlier partial-module import.
    assert "Failed to load user provider plugin metadata-import-probe:" not in probe.stderr
