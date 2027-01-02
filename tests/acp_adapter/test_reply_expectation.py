"""An ACP client can opt out of the warning for an intentional silent turn."""

import json

import pytest

from tests.acp_adapter.test_gateway_sessions import editor
from tests.gateway.fixtures.shared_authority_peer import ModelPeer


class SilencePeer(ModelPeer):
    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(request)
        response = {"id": "chatcmpl-silence", "model": "local-wire-stub", "created": 1}
        self.send_response(200)
        if request.get("stream"):
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for delta, finish in [({"role": "assistant", "content": "NO_REPLY"}, None), ({}, "stop")]:
                chunk = {**response, "object": "chat.completion.chunk", "choices": [
                    {"index": 0, "delta": delta, "finish_reason": finish},
                ]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({**response, "object": "chat.completion", "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "NO_REPLY"}, "finish_reason": "stop"},
            ], "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}).encode())


@pytest.mark.asyncio
async def test_only_explicit_quiet_acp_prompt_can_end_silently(daemon, tmp_path, model_peer):
    model_peer.RequestHandlerClass = SilencePeer
    warning = "The model returned only a silence marker for a message that needed a reply."
    async with editor(daemon, tmp_path) as acp:
        assert "result" in await acp.rpc("initialize", protocolVersion=1, clientCapabilities={})
        created = await acp.rpc("session/new", cwd=str(tmp_path), mcpServers=[])
        session = created["result"]["sessionId"]
        for label, options, expected_warning in (
            ("quiet", {"_meta": {"hermes": {"replyExpected": False}}}, False),
            ("direct", {}, True),
            ("malformed", {"_meta": {"hermes": {"replyExpected": "false"}}}, True),
        ):
            start = len(acp.frames)
            reply = await acp.rpc(
                "session/prompt", sessionId=session,
                prompt=[{"type": "text", "text": f"fixture {label}"}], **options,
            )
            assert reply.get("result", {}).get("stopReason") == "end_turn", reply
            assert f"fixture {label}" in json.dumps(model_peer.requests)
            output = json.dumps(acp.frames[start:])
            assert (warning in output) is expected_warning, output
            if not expected_warning:
                assert "NO_REPLY" not in output


def test_batch_keeps_quiet_intent_only_when_all_inputs_are_quiet():
    from gateway.session_queue_batch import compile_claim

    quiet = {"admission_id": "a", "request_id": "q", "seq": 1, "payload": {"text": "quiet", "reply_expected": False}}
    direct = {"admission_id": "b", "request_id": "d", "seq": 2, "payload": {"text": "direct"}}
    assert compile_claim(quiet, [quiet, quiet])["payload"]["reply_expected"] is False
    assert "reply_expected" not in compile_claim(quiet, [quiet, direct])["payload"]
    assert "reply_expected" not in compile_claim(direct, [direct, quiet])["payload"]
    assert quiet["payload"]["reply_expected"] is False
