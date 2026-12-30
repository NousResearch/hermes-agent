"""Process death cannot leave new plugin code paired with the old dependency selection."""
from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("committed,corrupt", [(False, False), (True, False), (False, True)])
def test_boot_recovers_plugin_publication_after_process_death(tmp_path, committed, corrupt):
    home = tmp_path / "home"
    target = home / "plugins" / "example"
    target.mkdir(parents=True)
    (target / "__init__.py").write_text("old code", encoding="utf-8")
    metadata = target.parent / ".install-metadata.json"
    metadata.write_text('{"example":{"revision":"old"}}\n', encoding="utf-8")
    previous = metadata.read_bytes()
    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / "__init__.py").write_text("new code", encoding="utf-8")
    (staged / "lib").mkdir()
    (staged / "lib" / "helper.py").write_bytes(b"value = 42\n")
    project = tmp_path / "project"
    project.mkdir()
    env = {**os.environ, "HERMES_HOME": str(home), "PYTHONPATH": str(Path(__file__).resolve().parents[2])}
    program = '''
from pathlib import Path
import os,sys
from pm.publication import StagedPlugin
from pm.store import tree_digest
from pm.environments import runtime_facts_path
from pm.lock import Facts
project,staged,target = map(Path,sys.argv[1:4])
if sys.argv[5] == "True":
    from pm import publication
    def corrupt_after_rename(folder):
        (folder / "__pycache__" / "hermes-sources.json").write_bytes(b"{}")
        return True
    publication.inherit_parent_acl = corrupt_after_rename
StagedPlugin({"staged": str(staged), "target": str(target), "target_digest": tree_digest(target),
              "old_metadata": {"example":{"revision":"old"}},
              "new_metadata": {"example":{"revision":"new"}}}).publish(project)
if sys.argv[4] == "True":
    Facts(runtime_facts_path(project)).record_state("venv","new",[])
os._exit(17)
'''
    child = subprocess.run([sys.executable, "-c", program, str(project), str(staged), str(target), str(committed),
                            str(corrupt)],
                           env=env, cwd=tmp_path, capture_output=True, text=True, timeout=30, check=False)
    if corrupt:
        assert child.returncode == 1 and "archive failed verification" in child.stderr, child.stderr
    else:
        assert child.returncode == 17, child.stderr
    recovery = '''
from pathlib import Path
import sys
from hermes_cli.runtime_state import runtime_lock,recover_publication
project=Path(sys.argv[1])
with runtime_lock(project):
    recover_publication(project)
    recover_publication(project)
'''
    result = subprocess.run([sys.executable, "-c", recovery, str(project)], env=env, cwd=tmp_path,
                            capture_output=True, text=True, timeout=30, check=False)
    assert result.returncode == 0, result.stderr
    assert (target / "__init__.py").read_text(encoding="utf-8") == ("new code" if committed else "old code")
    assert json.loads(metadata.read_text(encoding="utf-8"))["example"]["revision"] == ("new" if committed else "old")
    archive = target / "__pycache__" / "hermes-sources.json"
    if committed:
        data = archive.read_bytes()
        assert json.loads(metadata.read_bytes())["example"]["source_archive"] == hashlib.sha256(data).hexdigest()
        assert {path: base64.b64decode(body, validate=True) for path, body in json.loads(data).items()} == {
            "__init__.py": b"new code", "lib/helper.py": b"value = 42\n",
        }
    else:
        assert not archive.exists()
        assert metadata.read_bytes() == previous
    assert not list(target.parent.glob(".previous-*"))


@pytest.mark.platforms("windows")
def test_archive_never_writes_through_cache_junction(tmp_path):
    from pm.publication import _stage_source_archive

    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / "__init__.py").write_bytes(b"value = 42\n")
    outside = tmp_path / "outside"
    outside.mkdir()
    junction = staged / "__pycache__"
    command = str(Path(os.environ["SystemRoot"]) / "System32" / "cmd.exe")
    subprocess.run([command, "/d", "/c", "mklink", "/J", str(junction), str(outside)],
                   check=True, timeout=15, capture_output=True)
    try:
        assert _stage_source_archive(staged) is None
        assert not list(outside.iterdir())
    finally:
        junction.rmdir()
