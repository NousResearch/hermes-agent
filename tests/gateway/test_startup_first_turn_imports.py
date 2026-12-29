"""The gateway warm-up imports what a first turn needs, so the first chat after a boot does not pay for it."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

_CHILD = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
from pathlib import Path
import gateway.run as gateway_run
from agent import environment_probe
from tools import schemas

def offline(*a, **k): raise RuntimeError("offline")

environment_probe.get_environment_probe_line = lambda: ""
gateway_run._resolve_gateway_model_context = offline
gateway_run._warm_turn_machinery_sync()

late = []
class Recorder:
    armed = True
    def find_spec(self, name, path=None, target=None):
        if self.armed: late.append(name)
sys.meta_path.insert(0, recorder := Recorder())

import run_agent
from persistence_assembly import open_persistence, profile_scope
from tests.fakes.fake_llm_provider import FakeLLMServer, Text

def respond(rec):
    recorder.armed = False
    return Text("done")

with FakeLLMServer(respond) as srv:
    db = open_persistence(profile_scope(home=Path(sys.argv[2])))
    agent = run_agent.AIAgent(provider="custom", base_url=srv.base_url, api_key="sk-fake", model="fake-model",
                              persistence=db, session_id="first-turn", quiet_mode=True, platform="cli",
                              enabled_toolsets=["file"], skip_context_files=True, skip_memory=True)
    reply = agent.run_conversation("hi")
    agent.close(); db.close()
assert reply.get("final_response") == "done", reply
print(json.dumps(late))
'''

_EXPENSIVE = {"agent.agent_init", "agent.chat_completion_helpers", "agent.system_prompt", "agent.tool_executor"}


def test_first_turn_after_the_warmup_imports_nothing_expensive(tmp_path):
    home = tmp_path / ".hermes"
    home.mkdir()
    env = {k: v for k, v in os.environ.items() if k not in {"PYTEST_CURRENT_TEST", "HERMES_RUNTIME_DIR"}}
    env.update(HOME=str(tmp_path), HERMES_HOME=str(home), HERMES_DISABLE_LAZY_INSTALLS="1",
               HERMES_STATE_DB_GUARD_BYPASS="1")
    script = tmp_path / "probe.py"
    script.write_text(_CHILD, encoding="utf-8")
    proc = subprocess.run([sys.executable, str(script), str(REPO), str(home)], cwd=tmp_path, env=env,
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", timeout=120,
                          check=False)
    assert proc.returncode == 0, proc.stderr[-3000:]
    expensive = _EXPENSIVE | ({"nemo_relay"} if importlib.util.find_spec("nemo_relay") else set())
    assert not expensive & set(json.loads(proc.stdout.strip().splitlines()[-1]))
