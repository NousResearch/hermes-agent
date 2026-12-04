"""A headless Windows completion reports a conflicted bundled skill without prompting.

A disposable completion peer runs the real bundled-skill sync/review, not an
update. No dependencies, gateways or installed skills are changed.
"""
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.platforms("windows")
def test_headless_completion_leaves_skill_review_pending(tmp_path):
    repo = Path(__file__).resolve().parents[2]
    peer = tmp_path / "checkout" / "hermes_cli" / "update_completion.py"
    peer.parent.mkdir(parents=True)
    peer.write_text(
        f"import sys; sys.path[:0] = {sys.path!r}\n"
        "import json, os, subprocess\nfrom pathlib import Path\n"
        "if '--prepared' not in sys.argv:\n"
        "    sys.exit(subprocess.call([sys.executable, '-I', '-S', '-u', __file__, *sys.argv[1:], '--prepared']))\n"
        "from hermes_cli.update_completion import _ForwardedOutput\n"
        "request=json.loads(Path(sys.argv[1]).read_text())\n"
        "sys.stdout=_ForwardedOutput(sys.stdout, request['stdout_isatty'])\n"
        "from tools import skills_sync as ss\n"
        "from tools.skills_sync_merge import state_dir\n"
        "source=Path(request['home']).parent/'bundle'/'example'\n"
        "source.mkdir(parents=True)\n"
        "base=b'---\\nname: example\\n---\\nbase\\n'\n"
        "(source/'SKILL.md').write_bytes(base)\n"
        "ss._get_bundled_dir=lambda:source.parent\n"
        "ss._get_optional_dir=lambda:source.parent/'absent'\n"
        "ss.sync_skills(quiet=True)\n"
        "local=Path(request['home'])/'skills'/'example'/'SKILL.md'\n"
        "local.write_bytes(base.replace(b'base',b'ours'))\n"
        "(source/'SKILL.md').write_bytes(base.replace(b'base',b'theirs'))\n"
        "from hermes_cli.update_cmd_maint import _print_bundled_skills_sync_report\n"
        "_print_bundled_skills_sync_report()\n"
        "pending=(state_dir(Path(request['home']),'example')/'pending').exists()\n"
        "print('REVIEW_PENDING',pending,flush=True)\n"
        "Path(sys.argv[2]).write_text(json.dumps({'schema':1,'update_id':'console-test',"
        "'exit_code':0,'receipt':{'update_id':'console-test','finished_at':'test',"
        "'outcome':'success'}}))\n",
        encoding="utf-8",
    )
    parent = tmp_path / "parent.py"
    request = {"source": str(peer.parents[1]), "home": str(tmp_path / "home"),
               "receipt": {"update_id": "console-test"}}
    parent.write_text(
        f"import sys; sys.path.insert(0, {str(repo)!r})\n"
        "from hermes_cli.update_completion import run_completion\n"
        f"result=run_completion({request!r})\n"
        "assert result['exit_code']==0, result\n",
        encoding="utf-8",
    )
    env = dict(os.environ, HERMES_HOME=str(tmp_path / "home"), TERM="xterm-256color")
    result = subprocess.run([sys.executable, str(parent)], cwd=repo, env=env,
                            stdin=subprocess.DEVNULL, capture_output=True, timeout=20, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    assert b"Accept this reviewed skill update?" not in result.stdout
    assert b"REVIEW_PENDING True" in result.stdout
