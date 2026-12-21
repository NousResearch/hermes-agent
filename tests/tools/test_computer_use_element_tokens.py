"""Element-token attachment for cua-driver element actions (moved out of test_computer_use.py).

Covers both driver generations: 0.21-era schemas that accept element_index beside element_token, and
0.3x+/0.5x strict schemas that accept only element_token (#134857, #135872)."""
from __future__ import annotations


class TestElementTokenAttachment:
    """Surface 6 (NousResearch/hermes-agent#47072): trycua/cua#1961 added
    an opaque `element_token` alongside `element_index` so the wrapper
    can carry per-snapshot handles instead of relying on raw indices that
    silently re-resolve when the snapshot is superseded.

    The contract the wrapper implements:
    1. capture() refreshes a per-snapshot {index -> token} map from
       structuredContent.elements.
    2. Whenever an action carrying element_index is about to hit cua-driver,
       look up the matching token and attach it — but ONLY for tools that
       advertise `accessibility.element_tokens` (Surface 4 gate). Older
       drivers reject unknown args via additionalProperties=false.
    3. cua-driver prefers token over index when both are supplied, so
       sending both is safe and stale-detection becomes explicit.
    """

    def _backend_with_session(self, capabilities):
        """Build a backend whose session reports the given capabilities map."""
        from unittest.mock import MagicMock
        from tools.computer_use.cua_backend import CuaDriverBackend

        backend = CuaDriverBackend()
        backend._session = MagicMock()
        backend._session.call_tool.return_value = {
            "data": "ok", "images": [], "image_mime_types": [],
            "structuredContent": None, "isError": False,
        }
        # `supports_capability(cap, tool=None)` honors the supplied map.
        def _supports(cap, tool=None):
            if tool is not None:
                return cap in capabilities.get(tool, set())
            return any(cap in caps for caps in capabilities.values())
        backend._session.supports_capability = _supports
        backend._active_pid = 111
        backend._active_window_id = 222
        return backend

    def test_token_attached_when_tool_advertises_capability(self):
        backend = self._backend_with_session({
            "click": {"input.pointer.click", "accessibility.element_tokens"},
        })
        backend._snapshot_tokens = {5: "s0001:5", 6: "s0001:6"}
        backend.click(element=5, button="left")
        name, args = backend._session.call_tool.call_args.args
        assert name == "click"
        assert args["element_index"] == 5
        # The matching token rode along — cua-driver will prefer it.
        assert args["element_token"] == "s0001:5"

    def test_token_attached_when_only_input_schema_advertises_it(self):
        """cua-driver >= 0.21 dropped the per-tool `capabilities[]` array from tools/list but advertises
        `element_token` in `click`'s inputSchema and REFUSES a bare element_index (`snapshot_id_required`).
        The token must ride along from the live schema alone, or every element click is refused."""
        backend = self._backend_with_session({})  # no capabilities[] at all — the modern shape
        backend._session.supports_input_property = lambda tool, prop: (tool, prop) == ("click", "element_token")
        backend._snapshot_tokens = {5: "s00000001:5"}
        backend.click(element=5, button="left")
        _, args = backend._session.call_tool.call_args.args
        assert args["element_token"] == "s00000001:5"

    def test_index_stripped_when_schema_is_token_only(self):
        """cua-driver 0.32+ strict schemas declare `element_token`, drop `element_index`, and set
        additionalProperties: false — sending the pair gets the action rejected before it runs
        (#132876). The wrapper must send the token alone when the live schema names the token
        but not the index."""
        backend = self._backend_with_session({})  # no capabilities[] — the modern shape
        backend._session.supports_input_property = lambda tool, prop: (tool, prop) == ("click", "element_token")
        backend._snapshot_tokens = {5: "s00000001:5"}
        backend.click(element=5, button="left")
        _, args = backend._session.call_tool.call_args.args
        assert args["element_token"] == "s00000001:5"
        assert "element_index" not in args

    def test_index_kept_when_schema_accepts_both(self):
        """0.21-era schemas keep `element_index` alongside `element_token` and accept both, so
        the strip must stay scoped to token-only schemas."""
        backend = self._backend_with_session({})
        backend._session.supports_input_property = lambda tool, prop: (
            (tool, prop) in {("click", "element_token"), ("click", "element_index")})
        backend._snapshot_tokens = {5: "s00000001:5"}
        backend.click(element=5, button="left")
        _, args = backend._session.call_tool.call_args.args
        assert args["element_token"] == "s00000001:5"
        assert args["element_index"] == 5

    def test_refused_when_token_only_schema_has_no_token_for_index(self):
        """A strict token-only schema never accepts the bare `element_index` either, so an index
        with no token from the latest capture (model reusing an older capture, or a capture that
        returned no tokens) must be refused locally with an actionable message instead of being
        sent to the driver for the same opaque `unknown argument element_index` rejection."""
        backend = self._backend_with_session({})
        backend._session.supports_input_property = lambda tool, prop: (tool, prop) == ("click", "element_token")
        backend._snapshot_tokens = {}  # index 5 not in the latest capture's tokens
        res = backend.click(element=5, button="left")
        assert res.ok is False
        assert res.code == "stale_element"
        assert "5" in res.message and "capture" in res.message
        backend._session.call_tool.assert_not_called()


    def test_capture_refreshes_snapshot_tokens(self):
        """A fresh capture should overwrite any stale tokens from a
        previous snapshot — token cache invariant: only the latest
        capture's tokens are eligible for attachment."""
        from unittest.mock import MagicMock
        from tools.computer_use.cua_backend import CuaDriverBackend

        backend = CuaDriverBackend()
        backend._session = MagicMock()
        backend._session.supports_capability = lambda cap, tool=None: True
        # Pretend an earlier capture left this stale state.
        backend._snapshot_tokens = {99: "stale:99"}

        windows_payload = {"windows": [{
            "app_name": "Demo", "pid": 9, "window_id": 1,
            "is_on_screen": True, "title": "", "z_index": 0,
        }]}

        def fake_call_tool(name, args):
            if name == "list_windows":
                return {"data": "", "images": [], "image_mime_types": [],
                        "structuredContent": windows_payload, "isError": False}
            if name == "get_window_state":
                return {
                    "data": '✅ Demo — 2 elements, turn 1\n',
                    "images": [], "image_mime_types": [],
                    "structuredContent": {"elements": [
                        {"element_index": 1, "role": "AXButton", "label": "OK",
                         "element_token": "snap2:1"},
                        {"element_index": 2, "role": "AXButton", "label": "X",
                         "element_token": "snap2:2"},
                    ]},
                    "isError": False,
                }
            return {"data": "", "images": [], "image_mime_types": [],
                    "structuredContent": None, "isError": False}

        backend._session.call_tool.side_effect = fake_call_tool
        backend.capture(mode="ax")

        # Stale 99 token is gone; only the two new tokens remain.
        assert backend._snapshot_tokens == {1: "snap2:1", 2: "snap2:2"}


class TestForegroundElementMovedSinceCapture:
    """Foreground element input is delivered at the position the capture saw. A control that moved since then
    must be refused before any input, never clicked through to whatever now sits at the old point."""

    def _backend(self, fresh_bounds):
        from unittest.mock import MagicMock
        from tools.computer_use.cua_backend import CuaDriverBackend

        backend = CuaDriverBackend()
        backend._session = MagicMock()
        backend._session.supports_input_property = lambda tool, prop: prop in {"delivery_mode", "element_index", "element_token"}
        backend._session.supports_capability = lambda cap, tool=None: False
        backend._session.supports_input_value = lambda tool, prop, value: False
        frames = iter(enumerate([(308, 531, 180, 40), fresh_bounds], start=1))  # capture, then the re-read

        def fake_call_tool(name, args):
            if name == "list_windows":
                return {"data": "", "isError": False, "structuredContent": {"windows": [{
                    "app_name": "GammaApp.exe", "pid": 9, "window_id": 1, "is_on_screen": True,
                    "title": "CUA9 Gamma", "z_index": 0}]}}
            if name == "get_window_state":
                n, (x, y, w, h) = next(frames)
                return {"data": "", "isError": False, "images": [], "image_mime_types": [], "structuredContent": {
                    "elements": [{"element_index": 0, "role": "Button", "label": "Left Btn",
                                  "frame": {"x": x, "y": y, "w": w, "h": h}, "element_token": f"s{n}:0"}]}}
            return {"data": "ok", "isError": False, "structuredContent": None}

        backend._session.call_tool.side_effect = fake_call_tool
        backend.capture(mode="ax")
        return backend

    def _input_calls(self, backend):
        return [c.args for c in backend._session.call_tool.call_args_list if c.args[0] == "click"]

    def test_moved_control_is_refused_before_input(self):
        backend = self._backend(fresh_bounds=(508, 531, 180, 40))
        result = backend.click(element=0, delivery_mode="foreground")
        assert not result.ok and result.code == "stale_element"
        assert "moved" in result.message
        assert self._input_calls(backend) == []
        from tools.computer_use.tool import _classify_action_result
        verdict = _classify_action_result(result)  # never steer a coordinate retry at the old position
        assert verdict["decision"] == "verify_fresh_state" and "No input was sent" in verdict["hint"]

    def test_unmoved_control_clicks_with_the_fresh_token(self):
        backend = self._backend(fresh_bounds=(308, 531, 180, 40))
        result = backend.click(element=0, delivery_mode="foreground")
        assert result.ok
        [(_, args)] = self._input_calls(backend)
        assert args["element_index"] == 0 and args["element_token"] == "s2:0"
