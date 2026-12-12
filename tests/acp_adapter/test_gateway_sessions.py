"""Actual ACP stdio and WS clients against an ordinary isolated gateway."""
import asyncio
from contextlib import asynccontextmanager
import json
import sys
import time

import pytest
from websockets.asyncio.client import connect

from hermes_cli.gateway_client import GatewayClient
from tests.gateway.test_normal_runtime_boot import control
from tests.waiting import async_wait_until


@asynccontextmanager
async def viewer(daemon):
    home, descriptor, _, _ = daemon
    grant = control(home, "session-ticket", {"profile_id": str(home),
                    "instance_id": descriptor["instance_id"], "purpose": "interactive"})
    url = descriptor["api_origin"].replace("http:", "ws:") + "/api/ws"
    async with connect(url, subprotocols=["hermes-gateway-v1", "hermes-gateway-ticket." + grant["ticket"]]) as ws:
        async with GatewayClient(ws) as client:
            yield client


class ACPPeer:
    def __init__(self, process):
        self.process = process
        self.frames = []
        self.requests = {}
        self.serial = 0
        self.reader = asyncio.create_task(self.read())

    async def read(self):
        while line := await self.process.stdout.readline():
            frame = json.loads(line)
            self.frames.append(frame)
            future = self.requests.get(frame.get("id"))
            if future and ("result" in frame or "error" in frame):
                future.set_result(frame)

    async def rpc(self, method, **params):
        self.serial += 1
        rid = self.serial
        future = asyncio.get_running_loop().create_future()
        self.requests[rid] = future
        self.process.stdin.write(json.dumps({"jsonrpc": "2.0", "id": rid, "method": method, "params": params}).encode() + b"\n")
        await self.process.stdin.drain()
        return await asyncio.wait_for(future, 40)


@asynccontextmanager
async def editor(daemon, tmp_path):
    _, _, env, root = daemon
    with (tmp_path / "acp.log").open("w") as log:
        process = await asyncio.create_subprocess_exec(sys.executable, "-m", "acp_adapter.entry",
            cwd=root, env=env, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=log)
        peer = ACPPeer(process)
        try:
            yield peer
        finally:
            process.stdin.close()
            try:
                await asyncio.wait_for(process.wait(), 5)
            except TimeoutError:
                process.kill()
                await process.wait()
            await peer.reader


@pytest.mark.platforms("linux")
@pytest.mark.asyncio
async def test_acp_transport_shares_canonical_history_and_order(daemon, tmp_path, model_peer):
    async with viewer(daemon) as ws:
        created = await ws.rpc("session.create", request_id="shared-acp", source="cli", cwd=str(tmp_path))
        sid = created["session_id"]
        async with editor(daemon, tmp_path) as acp:
            init = await acp.rpc("initialize", protocolVersion=1, clientCapabilities={})
            assert "result" in init, init
            loaded = await acp.rpc("session/load", cwd=str(tmp_path), sessionId=sid, mcpServers=[])
            assert "result" in loaded, loaded
            reply = await acp.rpc("session/prompt", sessionId=sid, prompt=[{"type": "text", "text": "WS_SHARED ACP"}])
            assert reply.get("result", {}).get("stopReason") == "end_turn", reply
            assert "LOCAL_ACK_WS_SHARED" in json.dumps(acp.frames)
        accepted = await ws.rpc("prompt.submit", session_id=sid, input_id="after-acp-disconnect", text="WS_SHARED WS")
        deadline = time.monotonic() + 30
        while True:
            receipt = await ws.rpc("prompt.receipt", session_id=sid, admission_id=accepted["admission_id"])
            if receipt["status"] == "terminal":
                assert receipt["outcome"] == "completed", receipt
                break
            assert time.monotonic() < deadline, f"WS prompt never settled: {receipt}"
            await asyncio.sleep(.05)
        snapshot = await ws.rpc("session.resume", session_id=sid)
        assert "WS_SHARED ACP" in json.dumps(snapshot["messages"])
        assert "WS_SHARED WS" in json.dumps(snapshot["messages"])
        replay = await ws.rpc("session.events.since", session_id=sid, replay_epoch=created["replay_epoch"], last_sequence=0)
        events = replay["events"]
        assert [e["seq"] for e in events] == sorted({e["seq"] for e in events})
        assert len([e for e in events if e["type"] == "message.complete"]) == 2
        assert len(model_peer.requests) == 2
        print("ACP_SHARED_RECEIPT=" + json.dumps({"session_id": sid, "events": events, "messages": snapshot["messages"]}))


@pytest.mark.platforms("linux")
@pytest.mark.asyncio
async def test_acp_permission_detach_keeps_canonical_waiter(daemon, tmp_path, model_peer):
    import shlex
    from contextlib import suppress
    from hermes_cli.gateway_client import GatewayClientError
    from tests.gateway.fixtures.authority_controls_peer import ModelPeer as ApprovalPeer

    target = tmp_path / "owned-removal"
    target.mkdir()
    (target / "owned.txt").write_text("disposable")
    model_peer.command = "rm -r -- " + shlex.quote(str(target))
    model_peer.RequestHandlerClass = ApprovalPeer
    async with viewer(daemon) as ws:
        created = await ws.rpc("session.create", request_id="acp-permission", source="cli", cwd=str(tmp_path))
        sid = created["session_id"]
        async with editor(daemon, tmp_path) as acp:
            await acp.rpc("initialize", protocolVersion=1, clientCapabilities={})
            assert "result" in await acp.rpc("session/load", cwd=str(tmp_path), sessionId=sid, mcpServers=[])
            prompt_task = asyncio.create_task(acp.rpc("session/prompt", sessionId=sid,
                prompt=[{"type": "text", "text": "Remove the owned fixture"}]))
            try:
                await async_wait_until(lambda: any(f.get("method") == "session/request_permission" for f in acp.frames),
                                       timeout=15, what="the ACP permission request")
                permission = next(f for f in acp.frames if f.get("method") == "session/request_permission")
                assert target.exists()
                snapshot = await ws.rpc("session.resume", session_id=sid)
                pending = snapshot["prompts"][0]
                with pytest.raises(GatewayClientError, match="stale_generation"):
                    await ws.rpc("approval.respond", session_id=sid, prompt_id=pending["prompt_id"],
                        execution_generation=pending["execution_generation"] + 1, choice="once")
                assert target.exists()
            finally:
                prompt_task.cancel()
                with suppress(asyncio.CancelledError):
                    await prompt_task
        assert target.exists(), "Editor detach must not synthesize approval or denial"
        response = await ws.rpc("approval.respond", session_id=sid, prompt_id=pending["prompt_id"],
            execution_generation=pending["execution_generation"], choice="once")
        assert response["status"] == "resolved", response
        await async_wait_until(lambda: not target.exists(), timeout=20, what="the approved deletion")
        print("ACP_PERMISSION_RECEIPT=" + json.dumps({"session_id": sid, "permission": permission,
              "stale_generation_rejected": True, "detached_waiter_resolved_by_ws": True,
              "real_owned_deletion": not target.exists()}))


# 1x1 transparent PNG: smallest valid image an editor can attach.
_ONE_PX_PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4"
    "890000000a49444154789c6300010000000500010d0a2db40000000049454e44ae426082"
)


@pytest.mark.platforms("linux")
@pytest.mark.asyncio
# A loopback custom provider has no catalog entry; declaring vision is the documented
# knob and is exactly what a user of a self-hosted vision model does.
@pytest.mark.parametrize("daemon", [{"model": {"supports_vision": True}}], indirect=True)
async def test_acp_image_prompt_reaches_model_as_image_part(daemon, tmp_path, model_peer):
    import base64
    async with viewer(daemon) as ws:
        created = await ws.rpc("session.create", request_id="acp-image", source="cli", cwd=str(tmp_path))
        sid = created["session_id"]
        async with editor(daemon, tmp_path) as acp:
            init = await acp.rpc("initialize", protocolVersion=1, clientCapabilities={})
            assert init["result"]["agentCapabilities"]["promptCapabilities"]["image"] is True, init
            assert "result" in await acp.rpc("session/load", cwd=str(tmp_path), sessionId=sid, mcpServers=[])
            reply = await acp.rpc("session/prompt", sessionId=sid, prompt=[
                {"type": "text", "text": "WS_SHARED what is in this image?"},
                {"type": "image", "mimeType": "image/png", "data": base64.b64encode(_ONE_PX_PNG).decode()},
            ])
            assert reply.get("result", {}).get("stopReason") == "end_turn", reply
        (request,) = model_peer.requests
        user = next(m for m in reversed(request["messages"]) if m["role"] == "user")
        parts = user["content"]
        assert isinstance(parts, list), parts
        (image,) = [p for p in parts if p.get("type") == "image_url"]
        url = image["image_url"]["url"]
        assert url.startswith("data:image/png;base64,")
        assert base64.b64decode(url.split(",", 1)[1]) == _ONE_PX_PNG
        assert "WS_SHARED what is in this image?" in json.dumps([p for p in parts if p.get("type") == "text"])
        replay = await ws.rpc("session.events.since", session_id=sid, replay_epoch=created["replay_epoch"], last_sequence=0)
        completes = [e for e in replay["events"] if e["type"] == "message.complete"]
        assert len(completes) == 1
        receipt = await ws.rpc("prompt.receipt", session_id=sid, admission_id=completes[0]["admission_id"])
        assert (receipt["status"], receipt["outcome"]) == ("terminal", "completed"), receipt
        print("ACP_IMAGE_RECEIPT=" + json.dumps({"session_id": sid, "admission": receipt,
              "image_part_bytes": len(url), "text_parts": [p["text"] for p in parts if p.get("type") == "text"]}))


@pytest.mark.platforms("linux")
@pytest.mark.asyncio
@pytest.mark.parametrize("daemon", [{"model": {"supports_vision": True}}], indirect=True)
@pytest.mark.parametrize("image", [False, True])
async def test_t3_prompt_reopens_without_editor_context(daemon, tmp_path, model_peer, image):
    import base64

    text = "  /clear is an example.\n\nWS_SHARED keep the spacing.  "
    wrapped = ("<t3_code_instructions>\nEditor rules\n</t3_code_instructions>\n\n"
               f"<user_request>\n{text}\n</user_request>\n<runtime_info>IDE</runtime_info>")
    blocks = [{"type": "text", "text": wrapped}]
    if image:
        blocks.append({"type": "image", "mimeType": "image/png", "data": base64.b64encode(_ONE_PX_PNG).decode()})
    async with editor(daemon, tmp_path) as acp:
        await acp.rpc("initialize", protocolVersion=1, clientCapabilities={},
                      clientInfo={"name": "t3-code", "version": "1"})
        sid = (await acp.rpc("session/new", cwd=str(tmp_path), mcpServers=[]))["result"]["sessionId"]
        reply = await acp.rpc("session/prompt", sessionId=sid, prompt=blocks)
        assert reply.get("result", {}).get("stopReason") == "end_turn", reply
    (request,) = model_peer.requests
    content = next(m["content"] for m in request["messages"] if m["role"] == "user")
    if image:
        assert any(part["type"] == "image_url" for part in content)
        content = content[0]["text"]
    assert wrapped in content
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_read import transcript_rows

    db = open_persistence(profile_scope(home=daemon[0]))
    try:
        rows = transcript_rows(db, sid)
        stored = next(row["content"] for row in rows if row["role"] == "user")
        if image:
            assert stored.startswith(text + "\n\n[Image attached at:")
            assert "Editor rules" not in stored
        else:
            assert stored == text
    finally:
        db.close()
    async with editor(daemon, tmp_path) as reopened:
        await reopened.rpc("initialize", protocolVersion=1, clientCapabilities={})
        assert "result" in await reopened.rpc("session/load", cwd=str(tmp_path), sessionId=sid, mcpServers=[])
        updates = [frame["params"]["update"] for frame in reopened.frames if frame.get("method") == "session/update"]
        chunks = [u["content"] for u in updates if u["sessionUpdate"] == "user_message_chunk"]
        replay = "".join(c.get("text", "") for c in chunks)
        assert "Editor rules" not in replay
        # ACP display trims outer whitespace and renders image references.
        assert replay.startswith(text.strip())
