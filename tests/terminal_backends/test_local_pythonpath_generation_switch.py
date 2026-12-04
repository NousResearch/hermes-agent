"""Fresh-process regression through the selection switch and the real child consumer."""
import os
import subprocess
import sys
from pathlib import Path


def test_superseded_generation_is_still_stripped_after_the_selection_moves_on(tmp_path):
    home = tmp_path / "home"
    user = tmp_path / "custom" / "lib" / "python3.13" / "site-packages"
    user_dist = tmp_path / "custom" / "dist-packages"
    import hashlib
    install_id = hashlib.sha256(str(Path(__file__).resolve().parents[2]).encode()).hexdigest()[:16]
    old = home / "installs" / install_id / "environments" / "old" / "venv" / "lib" / "python3.14" / "site-packages"
    new = home / "installs" / install_id / "environments" / "new" / "venv" / "lib" / "python3.14" / "site-packages"
    for path in (old, new, user, user_dist):
        path.mkdir(parents=True)
    env = dict(os.environ, HERMES_HOME=str(home), PYTHONPATH=os.pathsep.join(map(str, (old, user, user_dist))))
    # A launcher-named state folder would redirect facts.json out of the sandbox home.
    env.pop("HERMES_INSTALL_STATE_DIR", None)
    code = '''
import os
from pathlib import Path
from terminal_backends import local, local_pythonpath
old, user, user_dist, new = map(Path, __import__('sys').argv[1:])
# Judge ownership by the store alone: no interpreter site-packages, no repo aliases.
local._hermes_site_packages = []
local._hermes_repo_root_aliases = ()
from pm import environments as pe
# The runtime selection advances after this process was launched on `old`.
(new.parents[2] / "pyvenv.cfg").write_text("home = /fake/python\\n")
facts = pe.runtime_facts_path(Path.cwd())
facts.parent.mkdir(parents=True, exist_ok=True)
facts.write_text(__import__('json').dumps({"packages": {"venv": {"environment": str(new.parents[2])}}}))
assert pe.selected_venv(Path.cwd()) == new.parents[2]
child = {"PYTHONPATH": os.pathsep.join(map(str, (old, new, user, user_dist)))}
local_pythonpath._strip_hermes_owned_pythonpath(child)
assert child["PYTHONPATH"] == os.pathsep.join(map(str, (user, user_dist))), child
'''
    proc = subprocess.run([sys.executable, "-c", code, *map(str, (old, user, user_dist, new))],
                          cwd=Path(__file__).resolve().parents[2], env=env, capture_output=True, text=True,
                          timeout=30, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
