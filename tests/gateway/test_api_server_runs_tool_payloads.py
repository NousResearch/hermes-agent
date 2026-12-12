"""/v1/runs tool events carry redacted full args and result next to the short preview."""
import asyncio
import json

import pytest

from gateway.config import PlatformConfig
from gateway.platforms import api_server as _api_server
from gateway.platforms.api_server import APIServerAdapter
from gateway.platforms.api_server_runs import _RunStream, _execute_run
from gateway.session_api_turn import admit_api_turn
from tests.gateway.test_api_canonical_projection import _events, _launch, _turn_runner

SECRET = "abcdefghijklmnopqrstuvwxyz0123"


async def _emit(adapter, event_type, *args, **kwargs):
    adapter._run_streams["run"] = _RunStream()
    adapter._make_run_event_callback("run", asyncio.get_running_loop())(event_type, *args, **kwargs)
    await asyncio.sleep(0)
    return adapter._run_streams["run"].backlog[-1][1]


@pytest.fixture
def adapter():
    return APIServerAdapter(PlatformConfig(enabled=True, extra={}))


@pytest.mark.asyncio
async def test_tool_started_carries_redacted_full_args(adapter):
    command = "cd /repo && " + "echo long; " * 40 + f"OPENAI_API_KEY=sk-{SECRET} run"
    event = await _emit(adapter, "tool.started", "terminal", "cd /repo && echo…", {"command": command, "timeout": 60})

    assert event["preview"] == "cd /repo && echo…"
    assert event["args"]["timeout"] == 60
    assert event["args"]["command"].startswith("cd /repo && echo long;")
    assert len(event["args"]["command"]) > len(event["preview"])
    assert SECRET not in event["args"]["command"]


@pytest.mark.asyncio
async def test_tool_completed_carries_redacted_full_result_beside_preview(adapter):
    output = "line\n" * 300 + f"token sk-{SECRET} end"
    event = await _emit(adapter, "tool.completed", "terminal", None, None, is_error=False,
                        result={"exit_code": 0, "output": output})

    assert len(event["preview"]) <= 500
    assert len(event["result"]) > 500
    assert json.loads(event["result"])["output"].endswith(" end")
    assert SECRET not in event["result"]


@pytest.mark.asyncio
@pytest.mark.parametrize("result", [
    {"output": f"API_KEY=sk-{SECRET}", "return_code": 0},
    json.dumps({"output": f"API_KEY=sk-{SECRET}", "return_code": 0}),
])
async def test_tool_completed_result_stays_valid_json_when_secret_ends_a_string(adapter, result):
    event = await _emit(adapter, "tool.completed", "terminal", None, None, is_error=False, result=result)
    parsed = json.loads(event["result"])

    assert parsed["return_code"] == 0
    assert parsed["output"].startswith("API_KEY=") and SECRET not in parsed["output"]


CANARY = f"sk-proj-{SECRET}"
CANARY_2 = f"sk-proj-{SECRET[::-1]}"


class _Opaque:
    def __str__(self):
        return f"token {CANARY}"


@pytest.mark.asyncio
async def test_tool_started_args_redact_dict_keys_and_opaque_leaves(adapter):
    args = {CANARY: "created", "nested": {CANARY_2: 1}, "obj": _Opaque()}
    event = await _emit(adapter, "tool.started", "t", "p", args)

    wire = json.dumps(event["args"])
    assert SECRET not in wire and SECRET[::-1] not in wire
    assert event["args"]["obj"].startswith("token ")
    assert "created" in event["args"].values()


@pytest.mark.asyncio
async def test_tool_completed_result_redacts_dict_keys_and_opaque_leaves(adapter):
    result = {CANARY: "created 2024", CANARY_2: "created 2025", "obj": _Opaque()}
    event = await _emit(adapter, "tool.completed", "t", None, None, is_error=False, result=result)
    parsed = json.loads(event["result"])

    assert SECRET not in event["result"] and SECRET[::-1] not in event["result"]
    # Keys that redact to the same text must not silently drop an entry.
    assert sorted(v for k, v in parsed.items() if k != "obj") == ["created 2024", "created 2025"]
    assert parsed["obj"].startswith("token ")


@pytest.mark.asyncio
async def test_admitted_run_tool_completed_carries_result(api, owner):
    admitted = admit_api_turn(api, session_id="payloads", user_message="hello", conversation_history=[])
    launch, queue = _launch(api, admitted, run_id="run_admitted")

    async def handle(event):
        from gateway.session_results import execution_result
        turn = _turn_runner(owner, admitted[1])
        turn.combined_tool_start_callback("call-1", "read_file", {"path": "/tmp/x"})
        turn.combined_tool_complete_callback("call-1", "read_file", {"path": "/tmp/x"}, {"content": "body"})
        execution_result.get()["result"] = {"final_response": "ok"}
        return "ok"
    owner.runner._handle_message = handle
    await _execute_run(api, launch, _api_server=_api_server)
    await asyncio.sleep(0)
    completed = next(e for e in _events(queue) if e["event"] == "tool.completed")

    assert json.loads(completed["result"]) == {"content": "body"}
    assert "body" in completed["preview"]


ARGS_CAP = 100_000


@pytest.mark.asyncio
@pytest.mark.parametrize("args", [
    {"path": "/tmp/big", "content": "x" * 3_000_000 + f" API_KEY=sk-{SECRET}"},
    {"path": "/tmp/big", "content": "y" * (ARGS_CAP - 30) + f" OPENAI_API_KEY=sk-{SECRET} tail"},
    {"edits": [{"old": "a" * 200, "new": f"sk-proj-{SECRET}"} for _ in range(20_000)]},
    {f"k{i}-sk-proj-{SECRET}": "v" * 50 for i in range(50_000)},
], ids=["multi_mb_string", "secret_straddles_cut", "huge_list", "huge_dict"])
async def test_tool_started_oversized_args_stay_bounded_and_redacted(adapter, args):
    event = await _emit(adapter, "tool.started", "write_file", "p", args)
    wire = json.dumps(event["args"], ensure_ascii=False)

    assert isinstance(event["args"], dict)
    assert len(wire) <= ARGS_CAP
    assert SECRET not in wire
    assert len(json.dumps(event, ensure_ascii=False)) <= ARGS_CAP + 1_000


@pytest.mark.asyncio
@pytest.mark.parametrize("offset", [-2000, -500])
async def test_tool_started_long_pem_straddling_old_redaction_window_is_redacted(adapter, offset):
    # Synthetic single-line PEM longer than 4096 chars whose END footer sits past cut + 4096.
    chunks = [f"CANARYpemBODY{i:04d}" + "Q" * 44 for i in range(100)]
    pem = "-----BEGIN RSA PRIVATE KEY----- " + " ".join(chunks) + " -----END RSA PRIVATE KEY-----"
    content = "a" * (ARGS_CAP + offset) + " " + pem + " " + "z" * 10_000
    event = await _emit(adapter, "tool.started", "write_file", "p", {"path": "/tmp/k", "content": content})
    wire = json.dumps(event["args"], ensure_ascii=False)

    assert len(pem) > 4096 and len(content) > ARGS_CAP + 4096
    assert len(wire) <= ARGS_CAP
    assert "CANARYpemBODY" not in wire


@pytest.mark.asyncio
async def test_tool_started_normal_args_unchanged(adapter):
    args = {"command": "ls -la", "path": "/repo", "query": "foo", "timeout": 60,
            "flag": True, "ratio": 0.5, "none": None, "items": [1, "two"]}
    event = await _emit(adapter, "tool.started", "terminal", "p", args)

    assert event["args"] == args


@pytest.mark.asyncio
@pytest.mark.parametrize("event_type", ["tool.started", "tool.completed"])
async def test_tool_payload_many_colliding_keys_stay_linear_and_bounded(adapter, event_type):
    # 30k distinct keys that all redact to the same text: a linear #n probe per key was O(N^2).
    big = {f"sk-proj-{i:06d}{SECRET}": 1 for i in range(30_000)}
    big["k#2"], big["k"] = "literal", "plain"
    loop = asyncio.get_running_loop()
    start = loop.time()
    if event_type == "tool.started":
        payload = (await _emit(adapter, event_type, "t", "p", big))["args"]
    else:
        event = await _emit(adapter, event_type, "t", None, None, is_error=False, result=big)
        assert len(event["result"]) <= ARGS_CAP
        payload = json.loads(event["result"])
    elapsed = loop.time() - start

    assert elapsed < 5, elapsed
    assert len(json.dumps(payload, ensure_ascii=False)) <= ARGS_CAP and SECRET not in json.dumps(payload)
    keys = [k for k in payload if k != "..."]
    assert len(keys) == len(set(keys)) > 100 and keys[1].endswith("#2") and keys[2].endswith("#3")
    assert "more entries omitted" in payload["..."]


def test_dedup_key_never_clobbers_literal_suffix():
    from gateway.platforms.api_server_runs import _dedup_key
    out, seen = {"a#2": 0}, {}
    for _ in range(3):
        out[_dedup_key(out, seen, "a")] = 1
    assert list(out) == ["a#2", "a", "a#3", "a#4"]
