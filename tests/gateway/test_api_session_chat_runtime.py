"""Runtime attribution for settled session-chat turns."""
import unittest
from types import SimpleNamespace

from gateway.platforms.api_server import APIServerAdapter
from gateway.run_turn_runner import _settle_api_runtime_lock
from gateway.session_api_turn import api_execution
from gateway.session_results import prepare_result


class TestSessionChatRuntime(unittest.TestCase):
    def setUp(self):
        self.adapter = object.__new__(APIServerAdapter)
        self.adapter._model_name = "hermes"
        self.adapter._model_routes = {}
        self.agent = SimpleNamespace(provider="served-provider", model="served-model")

    def settle(self, settings):
        result = {"final_response": "ok", "completed": True}
        captured = {"result": result, "usage": {"input_tokens": 12}}
        token = api_execution.set({"adapter": self.adapter, "settings": settings})
        try:
            _settle_api_runtime_lock(self.agent, result, captured)
        finally:
            api_execution.reset(token)
        _, receipt = prepare_result({"payload": {"text": "hello"}}, "ok", "completed", captured)
        assert isinstance(receipt, dict)
        return receipt

    def test_unlocked_session_chat_reports_the_turn_route(self):
        runtime_request = self.adapter._session_runtime_request_from_body({"message": "hello"})
        receipt = self.settle({"requested_runtime": runtime_request["requested"],
                               "route_source": runtime_request["route_source"]})
        self.assertEqual(receipt["usage"]["input_tokens"], 12)
        self.assertEqual(self.adapter._effective_turn_runtime(
            runtime_request, receipt["result"], receipt["usage"]), {
                "provider": "served-provider", "model": "served-model", "route_source": "global",
                "requested": {"provider": "", "model": ""},
            })

    def test_confirmed_lock_still_rejects_a_mismatch(self):
        receipt = self.settle({"confirmed_runtime_lock": True, "route_source": "raw_request",
                               "route": {"provider": "served-provider", "model": "locked-model"}})
        self.assertTrue(receipt["result"]["failed"])
        self.assertIn("confirmed model lock runtime mismatch", receipt["result"]["error"])

    def test_non_session_chat_admission_keeps_its_existing_usage_shape(self):
        receipt = self.settle({"requested_runtime": {}, "route_source": "global"})
        self.assertEqual(receipt["usage"], {"input_tokens": 12})
