"""A bundled platform folder whose ``gateway_env.py`` cannot import does not stop the gateway.

``gateway.platform_env.bundled_sibling`` executes ``plugins/platforms/<dir>/gateway_env.py`` by path for a
configured platform whose registry entry is absent. A release that moved a platform out of core removed
``Platform.<X>``; an update that overlays files instead of swapping the tree leaves the old folder behind, and
its ``gateway_env.py`` still names ``Platform.<X>`` at import time. That ``AttributeError`` escaped the config
load and the gateway exited on every start (v0.23.6, QQ Bot). The broken platform now reads as unavailable
with one warning, and every other platform resolves as before.
"""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

_PROBE = textwrap.dedent("""
    import json, logging
    records = []
    class _Keep(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())
    logging.getLogger("gateway.config").addHandler(_Keep())
    from gateway.config import load_gateway_config
    from gateway.platform_env import authz_field, bundled_env_rows
    config = load_gateway_config()
    print(json.dumps({
        "enabled": sorted(p.value for p, c in config.platforms.items() if c.enabled),
        "configured": sorted(p.value for p in config.platforms),
        "broken_rows": bundled_env_rows("staleplat"),
        "broken_authz": authz_field("staleplat", "allowed_users_env"),
        "good_rows": len(bundled_env_rows("goodchat")[0]),
        "warnings": [m for m in records if "staleplat" in m],
    }))
""")

# What a release that moved a platform out of core left in the folder: it still names the removed member.
_STALE_ENV = '''\
from gateway.config import Platform
from gateway.platform_env import EnvCred

ENV_OVERRIDES = (EnvCred(Platform.STALEPLAT, (("STALEPLAT_TOKEN",),)),)
'''

_GOOD_ENV = '''\
from gateway.config import Platform
from gateway.platform_env import EnvCred

ENV_ENABLE_CREDENTIALS = ("GOODCHAT_TOKEN",)
ENV_OVERRIDES = (EnvCred(Platform("goodchat"), (("GOODCHAT_TOKEN",),)),)
'''


def _bundled_platform(root: Path, name: str, gateway_env: str) -> None:
    folder = root / "platforms" / name
    folder.mkdir(parents=True)
    (folder / "__init__.py").write_text("def register(ctx):\n    return None\n", encoding="utf-8")
    (folder / "plugin.yaml").write_text(f"name: {name}-platform\nkind: platform\nversion: 1.0.0\n",
                                        encoding="utf-8")
    (folder / "gateway_env.py").write_text(gateway_env, encoding="utf-8")


def test_a_bundled_env_module_that_raises_at_import_leaves_the_other_platforms_working(tmp_path):
    bundled = tmp_path / "plugins"
    _bundled_platform(bundled, "staleplat", _STALE_ENV)
    _bundled_platform(bundled, "goodchat", _GOOD_ENV)
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text("platforms:\n  staleplat:\n    enabled: true\n", encoding="utf-8")
    (home / ".env").write_text("STALEPLAT_TOKEN=tok\nGOODCHAT_TOKEN=tok\n", encoding="utf-8")
    # A clean child: the suite process has imported adapters, and the developer's shell may carry platform env.
    child_env = {k: v for k, v in os.environ.items()
                 if k in {"PATH", "LANG", "TZ", "HERMES_RUNTIME_DIR", "TMPDIR", "SYSTEMROOT"}}
    child_env.update(HOME=str(tmp_path), HERMES_HOME=str(home), HERMES_BUNDLED_PLUGINS=str(bundled),
                     PYTHONPATH=str(REPO))

    out = subprocess.run([sys.executable, "-c", _PROBE], cwd=str(REPO), env=child_env,
                         capture_output=True, text=True, timeout=120, check=False)

    assert out.returncode == 0, out.stderr[-2000:]
    result = json.loads(out.stdout.strip().splitlines()[-1])
    assert "goodchat" in result["enabled"], result
    assert result["broken_rows"] is None
    assert not result["broken_authz"]
    assert result["good_rows"] == 1
    assert len(result["warnings"]) == 1, result["warnings"]
    assert "AttributeError" in result["warnings"][0]
