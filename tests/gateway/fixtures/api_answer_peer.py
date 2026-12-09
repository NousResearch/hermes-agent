"""Canonical Runs probe with a disposable gateway and deterministic inference peer."""

import asyncio, json, os, sys, sqlite3, threading, traceback
from pathlib import Path
from http.server import ThreadingHTTPServer
from unittest.mock import patch
from contextlib import nullcontext
from shared_authority_peer import ModelPeer
from api_authority_peer import _poll_run_terminal
from tests.waiting import async_wait_until

state = Path(os.environ["HERMES_HOME"])


class Peer(ModelPeer):
    def do_POST(self):
        if self.path == "/api/show":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(
                b'{"capabilities":["completion","vision"],"model_info":{"fixture.context_length":65536}}'
            )
            return
        assert self.path.endswith("/chat/completions"), self.path
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        case = self.server.case
        calls = self.server.calls.setdefault(case, [])
        n = len(calls) + 1
        visible = "FIXTURE_ANSWER" if case in ("valid", "image") or (case == "recover" and n == 2) else ""
        if case == "fallback" and req["model"] == "backup-model":
            visible = "FALLBACK_ANSWER"
        if case == "cancel" and n == 2:
            self.server.retry_started.set()
            assert self.server.release.wait(15)
        if case == "marker":
            visible = "[SILENT]"
        if case == "mention":
            visible = "The [SILENT] marker is documented."
        msg = dict(role="assistant", content=visible)
        if case != "zero":
            msg["reasoning_content"] = "synthetic reasoning"
        calls.append(
            dict(
                path=self.path,
                model=req["model"],
                stream=bool(req.get("stream")),
                message=msg,
                finish_reason="stop",
                image=any("image_url" in str(m.get("content")) for m in req["messages"]),
            )
        )
        usage = dict(
            prompt_tokens=10,
            completion_tokens=5 if case != "zero" else 0,
            total_tokens=15 if case != "zero" else 10,
            completion_tokens_details={"reasoning_tokens": 0 if case == "zero" else 4},
        )
        head = dict(id="chatcmpl-fixture", model="local-wire-stub", created=1)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream" if req.get("stream") else "application/json")
        self.end_headers()
        if req.get("stream"):
            for delta, reason in [(msg, None), ({}, "stop")]:
                chunk = dict(
                    head,
                    object="chat.completion.chunk",
                    choices=[dict(index=0, delta=delta, finish_reason=reason)],
                )
                if reason:
                    chunk["usage"] = usage
                self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            self.wfile.write(
                json.dumps(
                    dict(
                        head,
                        object="chat.completion",
                        choices=[dict(index=0, message=msg, finish_reason="stop")],
                        usage=usage,
                    )
                ).encode()
            )


async def probe(peer):
    import aiohttp
    from gateway.config import Platform, PlatformConfig
    from gateway.run import GatewayRunner
    from gateway.platforms.api_server import APIServerAdapter
    from gateway.session_authority import initialize_session_authority, admission_row
    from gateway.session_results import admission_result
    from gateway.session_local import create_local_session
    from gateway.session_contract import SessionActor
    from gateway.session_automation import admit_route_wake
    from agent import retry_utils

    runner = GatewayRunner()
    auth = await initialize_session_authority(runner, profile_id="default", instance_id="fixture")
    api = APIServerAdapter(
        PlatformConfig(enabled=True, extra={"key": "synthetic-run-test", "host": "127.0.0.1", "port": 0})
    )
    api.gateway_runner = runner
    api.set_message_handler(runner._handle_message)
    runner.adapters[Platform.API_SERVER] = api
    assert await api.connect()
    url = f"http://127.0.0.1:{api._site._server.sockets[0].getsockname()[1]}/v1/runs"
    headers = {"Authorization": "Bearer synthetic-run-test"}
    results = []
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60)) as client:
            for case in (
                ("fallback",)
                if "fallback" in sys.argv
                else (
                    "valid",
                    "selfpost",
                    "empty",
                    "notification",
                    "recover",
                    "zero",
                    "off",
                    "marker",
                    "mention",
                    "image",
                    "cancel",
                )
            ):
                peer.case = case
                sid = "fixture-" + case
                run = None
                poll = None
                sse = None
                with (
                    patch.object(retry_utils, "jittered_backoff", return_value=0),
                    (
                        patch.dict(os.environ, HERMES_TURN_COMPLETION_EXPLAINER="0")
                        if case == "off"
                        else nullcontext()
                    ),
                ):
                    if case == "selfpost":
                        from gateway.wake import deliver_wake

                        sid = "fixture-valid"
                        api._port = api._site._server.sockets[0].getsockname()[1]
                        await deliver_wake(api, text="Synthetic wake", session_id=sid)
                    elif case == "notification":
                        actor = SessionActor(
                            "fixture",
                            "default",
                            frozenset({"session:create", "session:submit", "session:read", "session:approve"}),
                            "viewer",
                        )
                        ref = create_local_session(
                            auth,
                            actor,
                            dict(request_id="test-notice", source="cli", model="local-wire-stub", toolsets=[]),
                        )
                        sid = ref.session_id
                        live = auth.sessions[sid]
                        assert await admit_route_wake(
                            runner,
                            runner._adapter_for_source(live.source),
                            live.source,
                            "Synthetic background work notice",
                            "kanban-wake",
                        )
                        await async_wait_until(
                            lambda: any(
                                r.status == "terminal"
                                for r in auth.persistence.admissions.list(session_id=sid, pending_only=False)
                            ),
                            timeout=30,
                        )
                    else:
                        body = {"session_id": sid, "input": "Synthetic fixture prompt"}
                        if case in ("empty", "image"):
                            png = "iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAIAAACQkWg2AAAAF0lEQVR4nGP4z8BAEiJN9aiGUQ1DSgMAkPn/Afnh+ngAAAAASUVORK5CYII="
                            body["input"] = [
                                {
                                    "role": "user",
                                    "content": [
                                        {"type": "text", "text": "Synthetic fixture prompt"},
                                        {
                                            "type": "image_url",
                                            "image_url": {"url": "data:image/png;base64," + png},
                                        },
                                    ],
                                }
                            ]
                        res = await client.post(
                            url, headers={**headers, "Idempotency-Key": "fixture-" + case}, json=body
                        )
                        accepted = await res.json()
                        assert res.status == 202, accepted
                        run = accepted["run_id"]
                        if case == "cancel":
                            assert await asyncio.to_thread(peer.retry_started.wait, 15)
                            queued = await client.post(
                                url, headers=headers, json={"session_id": sid, "input": "Queued fixture prompt"}
                            )
                            qid = (await queued.json())["run_id"]
                            stopped = await client.post(url + "/" + qid + "/stop", headers=headers)
                            assert (await stopped.json())["status"] == "cancelled"
                            stopping = await client.post(url + "/" + run + "/stop", headers=headers)
                            peer.release.set()
                            assert (await stopping.json())["status"] == "stopping"
                            qpoll = await _poll_run_terminal(client, url + "/" + qid, headers)
                            assert qpoll["status"] == "cancelled"
                            (qrow,) = [
                                r
                                for r in auth.persistence.admissions.list(session_id=sid, pending_only=False)
                                if r.request_id == qid
                            ]
                            assert qrow.outcome == "cancelled"
                        poll = await _poll_run_terminal(client, url + "/" + run, headers)
                        res = await client.get(url + "/" + run + "/events", headers=headers)
                        assert res.status == 200
                        replay = await client.post(
                            url, headers={**headers, "Idempotency-Key": "fixture-" + case}, json=body
                        )
                        replayed = await replay.json()
                        assert replayed["run_id"] == run and replayed["status"] == poll["status"]
                        events = [
                            json.loads(line[5:])
                            for line in (await res.text()).splitlines()
                            if line.startswith("data:")
                        ]
                        sse = events[-1]
                    *_, row = [
                        admission_row(r)
                        for r in auth.persistence.admissions.list(session_id=sid, pending_only=False)
                        if not run or r.request_id == run
                    ]
                    aid = row["admission_id"]
                    if run and case != "cancel":
                        assert len(auth.persistence.admissions.list(session_id=sid, pending_only=False)) == 1
                    if run:
                        assert row["request_id"] == run and poll["admission_id"] == aid
                    saved = admission_result(auth.persistence, aid)["result"]
                    keys = [
                        "final_response",
                        "completed",
                        "failed",
                        "turn_exit_reason",
                        "api_calls",
                        "error",
                        "failure_reason",
                    ]
                    with sqlite3.connect(f"file:{state}/state.db?mode=ro", uri=True) as db:
                        rows = db.execute(
                            "select role,display_kind,content,finish_reason from messages where session_id=? and role in ('assistant','user') order by id",
                            (sid,),
                        ).fetchall()
                    record = dict(
                        case=case,
                        wire=peer.calls.get(case, []),
                        rows=rows,
                        result={k: saved.get(k) for k in keys},
                        result_keys=list(saved),
                        admission={
                            k: row[k]
                            for k in (
                                "request_id",
                                "admission_id",
                                "generation",
                                "principal_id",
                                "status",
                                "outcome",
                            )
                        },
                        poll=poll,
                        sse=sse,
                    )
                    assert (
                        len(record["wire"])
                        == {
                            "valid": 1,
                            "cancel": 2,
                            "fallback": 7,
                            "image": 1,
                            "empty": 6,
                            "notification": 1,
                            "selfpost": 1,
                            "recover": 2,
                            "zero": 2,
                            "off": 6,
                            "marker": 1,
                            "mention": 1,
                        }[case]
                    ), record
                    if case == "cancel":
                        assert (
                            saved["interrupted"]
                            and not saved["completed"]
                            and row["outcome"] == "interrupted"
                            and poll["status"] == "cancelled"
                            and sse["event"] == "run.cancelled"
                        ), record
                        results.append(record)
                        (state.parent / "results.json").write_text(json.dumps(results, indent=2))
                        continue
                    if case == "fallback":
                        assert record["wire"][-1]["model"] == "backup-model"
                    assert rows[-2][0] == "user" and rows[-1][0] == "assistant"
                    quiet = case in ("notification", "selfpost")
                    assert rows[-2][1] == ("internal_notification" if quiet else None), rows
                    failed = case in ("empty", "zero", "off", "marker")
                    assert saved["failed"] is failed and saved["completed"] is not failed
                    status = "failed" if failed else "completed"
                    assert row["outcome"] == status and (
                        not run or (poll["status"] == status and sse["event"] == "run." + status)
                    )
                    if failed:
                        assert saved["final_response"] == poll["output"] == "" and not sse.get("output")
                        assert (
                            poll["failure_reason"]
                            == sse["failure_reason"]
                            == saved["failure_reason"]
                            == "empty_response"
                        )
                        assert poll["error"] == sse["error"] == saved["error"] and poll["error"]
                        if case != "marker":
                            assert saved["turn_exit_reason"] == "empty_response_exhausted"
                    elif quiet:
                        assert (
                            saved["turn_exit_reason"] == "notification_no_reply"
                            and rows[-1][2] == "[SILENT]"
                            and saved["final_response"] == ""
                        )
                    else:
                        assert (
                            poll["output"]
                            == sse["output"]
                            == saved["final_response"]
                            == record["wire"][-1]["message"]["content"]
                        )
                    if case in ("empty", "image"):
                        assert all(c["image"] for c in record["wire"])
                    results.append(record)
                    (state.parent / "results.json").write_text(json.dumps(results, indent=2))
                    print(case, len(record["wire"]), rows, record["result"], row["outcome"], flush=True)
    finally:
        await api.disconnect()


peer = ThreadingHTTPServer(("127.0.0.1", 0), Peer)
peer.calls = {}
peer.retry_started = threading.Event()
peer.release = threading.Event()
threading.Thread(target=peer.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{peer.server_port}/v1"
os.environ.update(OPENAI_API_KEY="loopback-only", OPENAI_BASE_URL=url)
(state / "config.yaml").write_text(
    json.dumps(
        {
            **(
                {
                    "fallback_providers": [
                        {
                            "provider": "custom",
                            "model": "backup-model",
                            "base_url": url,
                            "api_key": "loopback-only",
                        }
                    ]
                }
                if "fallback" in sys.argv
                else {}
            ),
            "agent": {"image_input_mode": "native"},
            "model": {
                "context_length": 65536,
                "supports_vision": True,
                "default": "local-wire-stub",
                "provider": "custom",
                "base_url": url,
            },
            "terminal": {"cwd": str(state)},
            "auxiliary": {"title_generation": {"enabled": False}},
        }
    )
)
rc = 0
try:
    asyncio.run(probe(peer))
except BaseException:
    traceback.print_exc()
    rc = 1
finally:
    peer.shutdown()
    peer.server_close()
sys.stdout.flush()
sys.stderr.flush()
os._exit(rc)
