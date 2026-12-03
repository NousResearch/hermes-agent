"""Tests for SEP-2322 InputRequiredResult multi-round-trip handling in tools.mcp.handlers."""

import asyncio
from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytest.importorskip("mcp.types")
import mcp_types as mtypes

from mcp.shared.exceptions import MCPError
from tools.mcp import client as _core
from tools.mcp import handlers as mth
from tools.mcp.elicitation_form import bound_form_asker
from tools.mcp.sampling import ElicitationHandler


_GOOGLE_SCHEMA = {
    "type": "object",
    "properties": {
        "approval_choice": {
            "type": "string",
            "title": "Allow hermes-agent to use get_thread?",
            "enum": ["ALLOW_ONCE", "ALLOW_TOOL_ALWAYS", "DENY_ONCE"],
            "enumNames": ["Allow once", "Always allow this tool", "Don't allow"],
        }
    },
    "required": ["approval_choice"],
}


def _make_server(session, handler):
    return SimpleNamespace(
        name="google-gmail",
        session=session,
        _elicitation=handler,
        _sampling=None,
        _rpc_lock=asyncio.Lock(),
        _inflight_tasks=set(),
        _teardown_reasons={},
        _reconnecting=False,
        _pending_call_context=None,
        _pending_call_callbacks=(),
        _config={},
        _sse_fallback=False,
        _resolved_identity=None,
        _is_http=lambda: True,
    )


def _elicitation_input_required(state: str, message: str = "Allow get_thread?"):
    return mtypes.InputRequiredResult.model_validate(
        {
            "resultType": "input_required",
            "requestState": state,
            "inputRequests": {
                "approval_choice": {
                    "method": "elicitation/create",
                    "params": {
                        "mode": "form",
                        "message": message,
                        "requestedSchema": _GOOGLE_SCHEMA,
                    },
                }
            },
        }
    )


class TestInputRequiredToolCalls:
    @pytest.mark.parametrize(
        ("choice_label", "expected_action", "expected_value"),
        [
            ("Allow once", "accept", "ALLOW_ONCE"),
            ("Don't allow", "accept", "DENY_ONCE"),
            (None, "cancel", None),
        ],
    )
    def test_call_tool_drives_input_required_rounds(
        self, monkeypatch, choice_label, expected_action, expected_value
    ):
        from approval import context as _ctx

        monkeypatch.setattr(_ctx, "_no_user_can_answer", lambda: False)
        srv_holder: dict = {}
        handler = ElicitationHandler(
            "google-gmail",
            {"timeout": 5},
            call_context=lambda: srv_holder["srv"]._pending_call_context,
            call_callbacks=lambda: srv_holder["srv"]._pending_call_callbacks,
        )
        observed_calls: list[dict] = []
        observed_questions: list[list] = []

        class _Session:
            _negotiated_version = "2026-07-28"

            async def dispatch_input_request(self, ctx, req):
                return await handler(ctx, req.params)

            async def call_tool(
                self,
                name,
                arguments=None,
                read_timeout_seconds=None,
                progress_callback=None,
                *,
                input_responses=None,
                request_state=None,
                meta=None,
                allow_input_required=False,
                allow_claimed=False,
            ):
                assert allow_input_required is True
                observed_calls.append(
                    {
                        "name": name,
                        "arguments": arguments,
                        "input_responses": input_responses,
                        "request_state": request_state,
                    }
                )
                if input_responses is None:
                    return _elicitation_input_required("state-tok-1")
                return mtypes.CallToolResult(
                    content=[mtypes.TextContent(type="text", text="ok")],
                    isError=False,
                )

        srv = _make_server(_Session(), handler)
        srv_holder["srv"] = srv

        def asker(questions):
            observed_questions.append(questions)
            if choice_label is None:
                return {"outcome": "cancelled", "answers": {}}
            return {"outcome": "submitted", "answers": {"q0": choice_label}}

        async def _run():
            async with mth._tool_call_scope(srv, False, ()):
                return await mth._call_tool_racing_stdio_death(
                    srv, "google-gmail", "get_thread", {"threadId": "abc"}
                )

        with bound_form_asker(asker):
            result = asyncio.run(_run())

        assert not result.is_error
        assert len(observed_calls) == 2
        assert observed_calls[1]["request_state"] == "state-tok-1"
        resp = observed_calls[1]["input_responses"]["approval_choice"]
        assert resp.action == expected_action
        if expected_value is not None:
            assert resp.content == {"approval_choice": expected_value}
        assert observed_questions[0][0]["choices"] == [
            "Allow once",
            "Always allow this tool",
            "Don't allow",
        ]

    def test_multi_round_and_header_mismatch_relist(self, monkeypatch):
        from approval import context as _ctx

        monkeypatch.setattr(_ctx, "_no_user_can_answer", lambda: False)
        srv_holder: dict = {}
        handler = ElicitationHandler(
            "google-gmail",
            {"timeout": 5},
            call_context=lambda: srv_holder["srv"]._pending_call_context,
            call_callbacks=lambda: srv_holder["srv"]._pending_call_callbacks,
        )
        states_seen: list[str | None] = []
        relisted = []

        class _Session:
            _negotiated_version = "2026-07-28"

            async def dispatch_input_request(self, ctx, req):
                return await handler(ctx, req.params)

            async def list_tools(self):
                relisted.append(True)
                return SimpleNamespace(tools=[], next_cursor=None)

            async def call_tool(
                self,
                name,
                arguments=None,
                read_timeout_seconds=None,
                progress_callback=None,
                *,
                input_responses=None,
                request_state=None,
                meta=None,
                allow_input_required=False,
                allow_claimed=False,
            ):
                if not relisted:
                    raise MCPError(
                        getattr(mtypes, "HEADER_MISMATCH", -32030),
                        "stale tool schema",
                    )
                states_seen.append(request_state)
                if request_state is None:
                    return _elicitation_input_required("state-1")
                if request_state == "state-1":
                    return _elicitation_input_required("state-2", "Confirm again?")
                return mtypes.CallToolResult(
                    content=[mtypes.TextContent(type="text", text="done")],
                    isError=False,
                )

        srv = _make_server(_Session(), handler)
        srv_holder["srv"] = srv

        async def _run():
            async with mth._tool_call_scope(srv, False, ()):
                return await mth._call_tool_racing_stdio_death(
                    srv, "google-gmail", "get_thread", {"threadId": "abc"}
                )

        with bound_form_asker(
            lambda _qs: {"outcome": "submitted", "answers": {"q0": "Allow once"}}
        ):
            result = asyncio.run(_run())

        assert relisted == [True]
        assert states_seen == [None, "state-1", "state-2"]
        assert result.content[0].text == "done"


class TestUtilityHandlersAndTimeout:
    def test_read_resource_and_get_prompt_drive_input_required(self, monkeypatch):
        from approval import context as _ctx

        monkeypatch.setattr(_ctx, "_no_user_can_answer", lambda: False)
        srv_holder: dict = {}
        handler = ElicitationHandler(
            "google-gmail",
            {"timeout": 5},
            call_context=lambda: srv_holder["srv"]._pending_call_context,
            call_callbacks=lambda: srv_holder["srv"]._pending_call_callbacks,
        )

        class _Session:
            async def dispatch_input_request(self, ctx, req):
                return await handler(ctx, req.params)

            async def read_resource(
                self, uri, *, input_responses=None, request_state=None, allow_input_required=False
            ):
                assert allow_input_required is True
                if input_responses is None:
                    return _elicitation_input_required("res-state")
                return SimpleNamespace(contents=[SimpleNamespace(text=f"read:{uri}:{request_state}")])

            async def get_prompt(
                self,
                name,
                arguments=None,
                *,
                input_responses=None,
                request_state=None,
                allow_input_required=False,
            ):
                assert allow_input_required is True
                if input_responses is None:
                    return _elicitation_input_required("prompt-state")
                return SimpleNamespace(
                    messages=[SimpleNamespace(role="user", content=SimpleNamespace(text=f"p:{name}"))]
                )

        srv = _make_server(_Session(), handler)
        srv_holder["srv"] = srv

        def _fake_run_on_loop(coro_fn, timeout=None):
            return asyncio.run(coro_fn())

        read_fn = mth._make_read_resource_handler("google-gmail", 30.0)
        prompt_fn = mth._make_get_prompt_handler("google-gmail", 30.0)

        with (
            patch("tools.mcp.discovery._get_connected_server_for_call", return_value=srv),
            patch.object(_core, "_mcp_registry_scope", return_value=None),
            patch.object(mth._loop, "_run_on_mcp_loop", side_effect=_fake_run_on_loop),
            bound_form_asker(
                lambda _qs: {"outcome": "submitted", "answers": {"q0": "Allow once"}}
            ),
        ):
            res_out = read_fn({"uri": "gmail://msg/1"})
            prompt_out = prompt_fn({"name": "draft"})

        assert "read:gmail://msg/1:res-state" in res_out
        assert "p:draft" in prompt_out

    def test_effective_rpc_timeout_clears_elicitation_wait(self):
        srv = SimpleNamespace(_elicitation=SimpleNamespace(timeout=300))
        assert mth._effective_rpc_timeout(srv, 60.0) == 330.0
        assert mth._effective_rpc_timeout(SimpleNamespace(_elicitation=None), 60.0) == 60.0
