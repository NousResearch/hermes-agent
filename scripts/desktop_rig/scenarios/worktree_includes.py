"""New worktree from a project whose `.worktreeinclude` lists safe, secret-like and missing inputs.

Builds a synthetic repo per leg (no personal data), creates a worktree through the real
Electron IPC (`hermesDesktop.git.worktreeAdd`, the call `startWorkInRepo` makes), records the
include plan and which files landed, then shoots the window:

    just desktop-rig shoot scripts/desktop_rig/scenarios/worktree_includes.py \\
        --expect "head.env_copied=False" --expect "head.local_cfg_copied=True" \\
        --expect "head.tracked_kept=True" --expect "head.missing=['fixtures/required.db']"

On main the plan is absent (`includes` = None) and nothing but the checkout lands.
The warning toast itself is raised by the store after the New worktree dialog; driving that
dialog for a still is the outstanding visual step (see the job HANDOFF.md).
"""

import json
import subprocess
import tempfile
from pathlib import Path


def _repo() -> Path:
    base = Path(tempfile.mkdtemp(prefix="rig-wt-includes-"))
    repo = base / "demo-repo"
    repo.mkdir()

    def git(*args):
        subprocess.run(["git", "-c", "user.email=rig@example.invalid", "-c", "user.name=rig", *args],
                       cwd=repo, check=True, capture_output=True, timeout=30)

    git("init", "-q", "-b", "main")
    (repo / "settings.json").write_text('{"tracked": true}\n', encoding="utf-8")
    (repo / ".gitignore").write_text("local.cfg\n.env\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-q", "-m", "init")
    (repo / "settings.json").write_text('{"local edit": true}\n', encoding="utf-8")
    (repo / "local.cfg").write_text("x=1\n", encoding="utf-8")
    (repo / ".env").write_text("TOKEN=synthetic\n", encoding="utf-8")
    (repo / ".worktreeinclude").write_text(
        "local.cfg\n.env\nsettings.json\n../outside.txt\nfixtures/required.db\n?fixtures/optional.db\n",
        encoding="utf-8")
    return repo


def run(leg):
    repo = _repo()
    result = leg.eval(f"window.hermesDesktop.git.worktreeAdd({json.dumps(str(repo))}, {{ name: 'rig-includes' }})")
    wt = Path(result["path"])
    includes = result.get("includes")
    leg.record("includes", includes)
    leg.record("missing", [i["path"] for i in includes or [] if i["action"] == "missing"])
    leg.record("review", [i["path"] for i in includes or [] if i["action"] == "review"])
    leg.record("local_cfg_copied", (wt / "local.cfg").exists())
    leg.record("env_copied", (wt / ".env").exists())
    leg.record("tracked_kept", (wt / "settings.json").read_text(encoding="utf-8-sig") == '{"tracked": true}\n')
    leg.shot("worktree-includes")
