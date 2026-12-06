import os
from pathlib import Path
import subprocess
import sys


def _probe(tmp_path, script):
    env = {**os.environ, "HERMES_HOME": str(tmp_path)}
    result = subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).resolve().parents[2],
                            env=env, capture_output=True, text=True, timeout=120, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


def test_frozen_worker_override_reconstruction_is_once_and_detached(tmp_path):
    _probe(tmp_path, '''
from agent.safe_worker_policy import _bind_worker_config
_bind_worker_config({"model_overrides": {"custom": {"m": {"stream_usage": False}}}})
from hermes_cli import config
original = config.load_config_readonly
calls = []
def counted():
    calls.append(1)
    return original()
config.load_config_readonly = counted
from agent.models_dev import _load_model_overrides
first = _load_model_overrides()
first["custom"]["m"]["stream_usage"] = True
second = _load_model_overrides()
assert second["custom"]["m"]["stream_usage"] is False
assert len(calls) == 1, calls
''')


def test_ordinary_process_observes_config_edit(tmp_path):
    _probe(tmp_path, '''
from pathlib import Path
import os
path = Path(os.environ["HERMES_HOME"]) / "config.yaml"
path.write_text("model_overrides:\\n  custom:\\n    m:\\n      stream_usage: false\\n")
from agent.models_dev import _load_model_overrides
assert _load_model_overrides()["custom"]["m"]["stream_usage"] is False
path.write_text("model_overrides:\\n  custom:\\n    m:\\n      stream_usage: true\\n")
assert _load_model_overrides()["custom"]["m"]["stream_usage"] is True
''')


def test_policy_inherited_across_fork_falls_back_to_empty_overrides(tmp_path):
    _probe(tmp_path, '''
from agent import safe_worker_policy
safe_worker_policy._bind_worker_config({"model_overrides": {"custom": {"m": {"stream_usage": False}}}})
object.__setattr__(safe_worker_policy._policy, "pid", -1)
from agent.models_dev import _load_model_overrides
assert _load_model_overrides() == {}
''')
