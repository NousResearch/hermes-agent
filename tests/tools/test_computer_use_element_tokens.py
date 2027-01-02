"""Element-token attachment for cua-driver element actions (moved out of test_computer_use.py).

Covers both driver generations: 0.21-era schemas that accept element_index beside element_token, and
0.3x+/0.5x strict schemas that accept only element_token (#134857, #135872)."""
from __future__ import annotations

import pytest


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
    """Foreground element input is delivered at the position the capture saw. It only carries a token minted by a
    repeat of the capture's request for the same window, behind the lease fence and after any focus change, in
    which every addressed index still shows the row the ORIGINAL capture observed; anything else is refused before
    input and disarms the target."""

    LEFT, RIGHT = (308, 531, 180, 40), (508, 531, 180, 40)
    INPUT = ("click", "drag", "scroll", "set_value")

    def _backend(self, *reads, focus_relayout=False, window_bounds=None):
        """``reads``: per get_window_state call (capture first), rows by index as (role, label, bounds), or an
        Exception to raise."""
        from unittest.mock import MagicMock
        from tools.computer_use.cua_backend import CuaDriverBackend

        backend = CuaDriverBackend()
        backend._session = MagicMock()
        backend._session.supports_input_property = lambda tool, prop: prop in {
            "delivery_mode", "element_index", "element_token", "include_screenshot", "query"}
        backend._session.supports_capability = lambda cap, tool=None: False
        backend._session.supports_input_value = lambda tool, prop, value: prop in {"tree_format", "timeout_ms"}
        backend._session._has_tool = lambda name: True
        frames = iter(enumerate(reads, start=1))
        self.reads = []
        self.window_bounds = list(window_bounds or ({"x": 0, "y": 0, "width": 900, "height": 600},))

        def fake_call_tool(name, args):
            if name == "list_windows":
                return {"data": "", "isError": False, "structuredContent": {"windows": [{
                    "app_name": "GammaApp.exe", "pid": 9, "window_id": 1, "is_on_screen": True,
                    "title": "CUA9 Gamma", "z_index": 0}]}}
            if name == "bring_to_front":
                assert len(self.reads) == 1, "focus must not follow a pre-focus re-read"
                self.focused = True
            if name == "get_window_state":
                self.reads.append(dict(args))
                n, rows = next(frames)
                if focus_relayout and not getattr(self, "focused", False) and len(self.reads) > 1:
                    raise AssertionError("re-read before focus")
                if isinstance(rows, Exception):
                    raise rows
                return {"data": "", "isError": False, "images": [], "image_mime_types": [], "structuredContent": {
                    "pid": 9, "window_id": 1, "snapshot_id": f"s{n}", "window_bounds": self.window_bounds.pop(0) if len(self.window_bounds) > 1 else self.window_bounds[0], "truncated": False, "elements_complete": True,
                    "total_element_count": len(rows), "returned_element_count": len(rows), "elements": [
                        {"element_index": i, "role": role, "label": label, "element_token": f"s{n}:{i}",
                         "frame": dict(zip("xywh", bounds))} for i, (role, label, bounds) in enumerate(rows)]}}
            return {"data": "ok", "isError": False, "structuredContent": None}

        backend._session.call_tool.side_effect = fake_call_tool
        return backend

    def _inputs(self, backend):
        return [c.args for c in backend._session.call_tool.call_args_list if c.args[0] in self.INPUT]

    def test_only_a_verified_unmoved_control_gets_a_fresh_token(self):
        a, b, c = ("Button", "Left Btn", self.LEFT), ("Button", "Right Btn", self.RIGHT), ("Button", "Delete", self.RIGHT)
        backend = self._backend([a, b], [a, c], [a, c])
        backend.capture(mode="ax")
        assert backend.click(element=0, delivery_mode="foreground").ok
        [(_, sent)] = self._inputs(backend)
        assert sent["element_index"] == 0 and sent["element_token"] == "s2:0"
        assert self.reads[1] == self.reads[0]  # the capture's own request: a screenshot iff it took one
        # B became C at the same index: neither the superseded token nor a bare index is usable.
        assert backend._snapshot_tokens == {0: "s2:0"}
        assert backend.click(element=1).code == "stale_element"
        # A foreground action on B compares against the capture's row, not the last re-read.
        refused = backend.click(element=1, delivery_mode="foreground")
        assert refused.code == "stale_element" and "No input was sent" in refused.message
        from tools.computer_use.tool import _classify_action_result
        verdict = _classify_action_result(refused)  # never steer a coordinate retry at the old position
        assert verdict["decision"] == "verify_fresh_state" and "No input was sent" in verdict["hint"]
        # The refusal disarms the target: no later index or point reuses the stale map.
        assert not backend.set_value("x", element=1).ok and not backend.click(x=1, y=1).ok
        assert len(self._inputs(backend)) == 1

    @pytest.mark.parametrize("case", ["moved", "role", "label", "vanished", "read_failed", "foreign_window",
                                      "relayout_on_focus", "drag_frameless_endpoint", "drag_moved_endpoint",
                                      "scroll_moved", "lease_moved_during_read", "window_resized"])
    def test_refused_before_any_input(self, case):
        from bots.desktop.lease import HumanHasControl
        a = ("Button", "Left Btn " + "x" * 400, self.LEFT)
        b = ("Button", "Target", self.RIGHT)
        changed = {"moved": ("Button", a[1], self.RIGHT), "role": ("Link", a[1], self.LEFT),
                   "label": ("Button", "Delete", self.LEFT)}
        reads = {"vanished": ([a, b], [b]), "read_failed": ([a, b], RuntimeError("secret window text")),
                 "drag_frameless_endpoint": ([a, ("Button", "Target", (0, 0, 0, 0))],),
                 "drag_moved_endpoint": ([a, b], [a, ("Button", "Target", self.LEFT)]), "window_resized": ([a, b], [a, b]),
                 }.get(case, ([a, b], [changed.get(case, changed["moved"]), b]))
        backend = self._backend(*reads, focus_relayout=case == "relayout_on_focus", **(
            {"window_bounds": ({"x": 0, "y": 0, "width": 900, "height": 600}, {"x": 0, "y": 0, "width": 700, "height": 600})}
            if case == "window_resized" else {}))
        backend.capture(mode="ax")
        state = {"epoch": 0}
        backend.input_fence = lambda: (_ for _ in ()).throw(HumanHasControl("x")) if state["epoch"] else None
        if case == "foreign_window":
            backend._call_capture_tool = lambda n, a: {"structuredContent": {"pid": 9, "window_id": 2, "elements": []}}
        if case == "lease_moved_during_read":
            read = backend._call_capture_tool
            backend._call_capture_tool = lambda *a: (state.update(epoch=1), read(*a))[1]
            with pytest.raises(HumanHasControl):
                backend.click(element=0, delivery_mode="foreground")
        else:
            act = {"drag_frameless_endpoint": lambda: backend.drag(from_element=0, to_element=1, delivery_mode="foreground"),
                   "drag_moved_endpoint": lambda: backend.drag(from_element=0, to_element=1, delivery_mode="foreground"),
                   "scroll_moved": lambda: backend.scroll(direction="down", element=0, delivery_mode="foreground"),
                   "relayout_on_focus": lambda: backend.click(element=0, delivery_mode="foreground", bring_to_front=True),
                   }.get(case, lambda: backend.click(element=0, delivery_mode="foreground"))
            result = act()
            assert result.code == "stale_element" and len(result.message) < 200 and "secret" not in result.message
            assert backend._active_window_id is None  # disarmed until a fresh capture
        assert self._inputs(backend) == []

    @pytest.mark.parametrize("reread", [[("Button", "Save", RIGHT)], RuntimeError("read failed")])
    def test_interrupted_foreground_reread_disarms_index_and_point(self, reread):
        import json
        from tools import context
        from tools.computer_use.tool import _dispatch

        row = ("Button", "Save", self.LEFT)
        backend = self._backend([row], reread, [row], [row])
        backend.capture(mode="ax")
        driver = backend._session.call_tool.side_effect

        def interrupt_during_read(name, args):
            if name == "get_window_state":
                context.set_interrupt(True)
            return driver(name, args)

        backend._session.call_tool.side_effect = interrupt_during_read
        try:
            out = json.loads(_dispatch(backend, "run_steps", {
                "delivery_mode": "foreground", "steps": [{"action": "click", "element": 0}]}))
            assert out["completed"] == 0 and "interrupt" in out["error"].lower()
        finally:
            context.set_interrupt(False)
            backend._session.call_tool.side_effect = driver

        point = backend.click(x=398, y=551)
        index = backend.click(element=0)
        assert self._inputs(backend) == []
        assert not point.ok and not index.ok
        backend.capture(mode="ax")
        assert backend.click(element=0, delivery_mode="foreground").ok

    def test_filtered_press_capture_is_reread_with_the_same_request(self):
        row = ("Button", "Save", self.LEFT)
        backend = self._backend([row], [row])
        backend.capture_for_press(pid=9, window_id=1, app="GammaApp.exe", label="Save")
        assert backend.click(element=0, delivery_mode="foreground").ok
        capture, reread = self.reads
        assert capture["query"] == "Save" and capture["timeout_ms"] == 4000 and reread == capture

    def test_replaced_tokenless_sibling_cannot_be_clicked_or_dragged(self):
        from tools.computer_use.backend import UIElement
        from tools.computer_use.cua_backend import CuaDriverBackend
        from tools.computer_use.cua_backend_input import _matching_rows

        original = {i: UIElement(i, "button", label, bounds) for i, (label, bounds) in enumerate(
            [("A", self.LEFT), ("B", self.RIGHT), ("Row6", (0, 0, 0, 0))])}
        current = {**original, 1: UIElement(1, "button", "Delete", self.RIGHT)}
        matches = _matching_rows(original, current, None)
        assert set(matches) == {0, 2}
        backend = CuaDriverBackend()
        backend._set_active_target({"pid": 9, "window_id": 1})
        backend._invalidated_indices = original.keys() - matches.keys()
        assert backend.click(element=1).code == "stale_element"
        for start, end in [(0, 1), (1, 0)]:
            assert backend.drag(from_element=start, to_element=end).code == "stale_element"
        backend._set_active_target({"pid": 9, "window_id": 1})
        assert not backend._invalidated_indices

    def test_unpositioned_control_keeps_the_driver_element_action(self):
        """A row with no on-screen bounds (scrolled out) is acted on by the driver itself, never at a point: it goes
        with the capture token and no re-read, as before (live on cua-driver 0.76.3: ax_fg path)."""
        backend = self._backend([("Button", "Row6", (0, 0, 0, 0))])
        backend.capture(mode="ax")
        assert backend.click(element=0, delivery_mode="foreground").ok
        [(_, sent)] = self._inputs(backend)
        assert sent["element_token"] == "s1:0" and len(self.reads) == 1

    # cua-driver 0.82.1 replies. Each one is sent before any input.
    REFUSED = {
        "destroyed": {"code": "stale_element_token", "effect": "none"},
        "superseded": {"status": "refused", "refusal": {"code": "stale_element_token", "message": "element_token is stale"}},
    }

    def _driver_answers(self, structured):
        """A captured backend whose driver answers the first click with an error carrying *structured*."""
        rows = [("Button", "Open", self.LEFT), ("Button", "Open", self.RIGHT)]
        backend = self._backend(*[rows] * 6)
        driver, answers = backend._session.call_tool.side_effect, [structured]
        backend._session.call_tool.side_effect = lambda name, args: (
            {"data": "No click was sent.", "isError": True, "structuredContent": answers.pop()}
            if name == "click" and answers else driver(name, args))
        backend.capture(mode="ax")
        return backend

    @pytest.mark.parametrize("batch", [False, True])
    @pytest.mark.parametrize("case", REFUSED)
    def test_driver_target_refusal_requires_a_new_capture(self, case, batch):
        import json
        from tools.computer_use.tool import _dispatch
        backend = self._driver_answers(self.REFUSED[case])
        click = {"action": "click", "element": 0}
        out = json.loads(_dispatch(backend, "run_steps", {
            "delivery_mode": "foreground", "steps": [click, {"action": "type", "text": "x"}]}) if batch
            else _dispatch(backend, "click", {**click, "delivery_mode": "foreground"}))
        assert out["verdict"]["decision"] == "verify_fresh_state" and "recommended" not in out["verdict"]
        if batch:
            assert (out["completed"], out["failed_step"]) == (0, 1)
        receipt = out["steps"][0] if batch else out
        assert receipt["code"] == "stale_element" and receipt["message"] == "No click was sent."
        assert receipt["meta"] == self.REFUSED[case]  # the driver's own reason stays readable
        # Another control may be there now: the old index and the old point stay unusable until a new capture.
        assert not backend.click(element=0, delivery_mode="foreground").ok
        assert not backend.click(x=398, y=551, delivery_mode="foreground").ok
        assert [name for name, _ in self._inputs(backend)] == ["click"]
        backend.capture(mode="ax")
        assert backend.click(element=0, delivery_mode="foreground").ok

    @pytest.mark.parametrize("structured, recommended", [
        ({"code": "element_bounds_unavailable", "effect": "none", "reason": "menu_closed"}, None),
        ({"code": "background_unavailable", "effect": "refused", "escalation": {"recommended": "foreground"}}, "foreground"),
        ({"status": "refused", "refusal": {"code": "invalid_arguments", "message": "unknown argument"}}, None),
        (None, None),
    ])
    def test_other_driver_errors_keep_the_ladder_and_the_target(self, structured, recommended):
        import json
        from tools.computer_use.tool import _dispatch
        backend = self._driver_answers(structured)
        out = json.loads(_dispatch(backend, "click", {"element": 0}))
        assert out["verdict"]["decision"] == "escalate" and out["verdict"].get("recommended") == recommended
        assert out.get("code") == (structured or {}).get("code")
        assert backend.click(element=0).ok
