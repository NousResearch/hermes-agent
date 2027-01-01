"""Script paths an installed bundled SKILL.md tells the agent to run must exist after install.

Skills are copied into ``$HERMES_HOME/skills/<category>/<name>/``. When a skill moves category
or is merged, commands that spell out its old install path (``~/.hermes/skills/maps/scripts/...``)
keep shipping and fail only when the agent runs them.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from hermes_constants import get_hermes_home
from tools.skills_sync import sync_skills

_HOME_SKILL_SCRIPT = re.compile(
    r"(?:\$\{HERMES_HOME:-\$HOME/\.hermes\}|\$HERMES_HOME|~/\.hermes)/skills/"
    r"([\w.-]+(?:/[\w.-]+)*/scripts/[\w.-]+\.\w+)"
)


def test_installed_skill_md_script_paths_exist():
    sync_skills(quiet=True)
    skills_dir = get_hermes_home() / "skills"
    skill_mds = list(skills_dir.rglob("SKILL.md"))
    assert skill_mds, "bundled skill sync installed nothing"

    missing = sorted({
        f"{path.relative_to(skills_dir)} -> {rel}"
        for path in skill_mds
        for rel in _HOME_SKILL_SCRIPT.findall(path.read_text(encoding="utf-8", errors="replace"))
        if not (skills_dir / rel).is_file()
    })
    assert not missing, "SKILL.md files name script paths that are not installed:\n" + "\n".join(missing)


def test_maps_quoted_invocation_survives_space_in_hermes_home():
    """The documented `"$MAPS"` pattern must work when HERMES_HOME contains spaces.

    Complements the path-existence guard above: a Windows git-bash user reported
    that unquoted `$MAPS` broke on a space-containing home. This installs the
    real client script under such a home and runs its offline argparse ``--help``
    exactly as the maps SKILL.md documents, which fails loudly if the path
    expansions are ever unquoted again.
    """
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash required to exercise the documented shell invocation")

    client = (Path(__file__).resolve().parents[2]
              / "skills/productivity/maps/scripts/maps_client.py")
    assert client.is_file(), "maps_client.py missing from the repository"

    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp) / "Hermes Home With Spaces"
        installed = home / "skills/productivity/maps/scripts/maps_client.py"
        installed.parent.mkdir(parents=True)
        shutil.copyfile(client, installed)

        result = subprocess.run(
            [bash, "-c",
             'MAPS="${HERMES_HOME:-$HOME/.hermes}/skills/productivity/maps/scripts/maps_client.py"; '
             '"$PYTHON" "$MAPS" --help'],
            env={**os.environ, "HERMES_HOME": str(home), "PYTHON": sys.executable},
            capture_output=True, text=True, timeout=120,
        )
        assert result.returncode == 0, (
            "quoted maps invocation failed under a space-containing HERMES_HOME:\n"
            + result.stderr
        )
        assert "usage" in result.stdout.lower(), result.stdout[:400]
