"""N3: adaptive capture selection — the follow-up capture's mode adapts to the preceding action,
statelessly (the mode derives from res.action; no registry, no cross-call state). When enabled
(opt-in: computer_use.capture_after_adaptive, default off), follow-ups after `type` and
`set_value` return accessibility elements without an image — this can help check an exposed
value; the field value or a visual change may be missing from the tree, so an explicit som or
vision capture should be requested when needed. Every other action — and any unknown or absent
action — keeps the configured default (deny-by-default). No schema change: the model's explicit
capture mode parameter is untouched. The native result names are pinned through the REAL parser
(_action_result_from): the public `type` action returns action="type_text" down the backend
chain, and the adaptive table carries both names."""

import base64
import json
import struct
import uuid
import zlib
from unittest.mock import patch

import tools.computer_use.tool as cu_tool
from tools.computer_use.backend import CaptureResult, UIElement
from tools.computer_use.cua_backend_parse import _action_result_from


def _el(index, role, label):
    return UIElement(index=index, role=role, label=label, bounds=(0, 0, 1, 1), app="kate")


def _real_png_b64() -> str:
    """A minimal VALID 64x64 PNG (a real decodable image, above the provider minimum)."""
    def chunk(tag, data):
        c = tag + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)
    w = h = 64                                   # above the provider minimum: has_image is true
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    raw = zlib.compress(b"".join(b"\x00" + b"\xff\x00\x00" * w for _ in range(h)))
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", raw) + chunk(b"IEND", b""))
    return base64.b64encode(png).decode()


_PNG = _real_png_b64()


class _ModeLoggingBackend:
    """A backend that logs every capture's mode and returns a scripted per-mode result. The
    action methods here return their ActionResults through the REAL parser; the names used are
    the ones THIS backend chain returns (the public `type` action returns action="type_text" —
    the name the follow-up looks up). Not every native backend returns these exact names (keys
    can come back as `hotkey` or `press_key`), so this fixture pins the lookup contract for the
    names it uses, not an exhaustive native-name census."""

    def __init__(self):
        self.log = []
        self._active_pid, self._active_window_id = None, None

    def start(self): pass
    def stop(self): pass
    def is_available(self): return True

    def capture(self, mode="som", app=None, **kw):
        self.log.append(mode)
        if mode == "ax":
            return CaptureResult(mode="ax", width=0, height=0, png_b64="",
                                 elements=[_el(1, "AXTextField", "fresh text")], app=None)
        return CaptureResult(mode=mode, width=100, height=100, png_b64=_PNG,
                             elements=[_el(1, "AXButton", "Save")], app=None)

    def click(self, **kw):
        return _action_result_from("click", True, "confirmed", {}, {})

    def type_text(self, text, **kw):
        return _action_result_from("type_text", True, "typed", {"effect": "typed"}, {})  # the REAL native name

    def set_value(self, element, value, **kw):
        return _action_result_from("set_value", True, "set", {}, {})

    def scroll(self, **kw):
        return _action_result_from("scroll", True, "scrolled", {}, {})

    def key(self, keys, **kw):
        return _action_result_from("key", True, "pressed", {}, {})

    def drag(self, **kw):
        return _action_result_from("drag", True, "dragged", {}, {})

    def focus_app(self, app, raise_window=False):
        return _action_result_from("focus_app", True, "focused", {"effect": "focused"}, {})

    def list_apps(self):
        return []


ON = {"capture_after_adaptive": True}      # the flag is opt-in (default off)


def _run(calls, monkeypatch, config=None):
    from approval import gate
    monkeypatch.setattr(gate, "is_approved", lambda key, pattern="": True)
    monkeypatch.setattr(gate, "_yolo_active", lambda: True)

    cfg = {"computer_use": dict(config or {})}

    class _Cfg:
        @staticmethod
        def load_config():
            return cfg

    import hermes_cli.config as hcfg
    b = _ModeLoggingBackend()
    outs = []
    sid = f"n3-{uuid.uuid4().hex}"
    with patch.object(cu_tool, "_new_backend", lambda mode: b), \
         patch.object(hcfg, "load_config", _Cfg.load_config):
        for args in calls:
            outs.append(cu_tool.handle_computer_use(args, session_id=sid))
    return outs, b


def _q(out):
    return json.loads(out) if isinstance(out, str) else out


class TestAdaptiveModeSelection:
    def test_type_followup_reads_elements_only_via_the_native_name(self, monkeypatch):
        """The REAL parser pin: the public type action returns action='type_text' down the
        backend chain — the follow-up must still select ax through that native name."""
        outs, b = _run([
            {"action": "type", "text": "hello", "capture_after": True},
        ], monkeypatch, config=ON)
        assert b.log == ["ax"]
        assert _q(outs[0])["mode"] == "ax"

    def test_set_value_followup_reads_elements_only(self, monkeypatch):
        _outs, b = _run([
            {"action": "set_value", "element": 1, "value": "x", "capture_after": True},
        ], monkeypatch, config=ON)
        assert b.log == ["ax"]

    def test_click_followup_keeps_the_default(self, monkeypatch):
        _outs, b = _run([
            {"action": "click", "element": 1, "capture_after": True},
        ], monkeypatch, config=ON)
        assert b.log == ["som"]                     # deny-by-default: the current behavior unchanged

    def test_scroll_key_and_drag_followups_keep_the_default(self, monkeypatch):
        _outs, b = _run([
            {"action": "scroll", "direction": "down", "capture_after": True},
            {"action": "key", "keys": "ctrl-s", "capture_after": True},
            {"action": "drag", "from_element": 1, "to_element": 2, "capture_after": True},
        ], monkeypatch, config=ON)
        assert b.log == ["som", "som", "som"]       # drag pinned through the REAL parser too

    def test_unknown_and_absent_actions_keep_the_default(self, monkeypatch):
        assert cu_tool._capture_after_mode(action="mystery_action") == "som"
        assert cu_tool._capture_after_mode(action=None) == "som"
        assert cu_tool._capture_after_mode() == "som"

    def test_unknown_and_absent_actions_follow_a_configured_non_som_mode(self, monkeypatch):
        import hermes_cli.config as hcfg
        cfg = {"computer_use": {"capture_after_mode": "vision"}}
        with patch.object(hcfg, "load_config", lambda: cfg):
            assert cu_tool._capture_after_mode(action="mystery_action") == "vision"
            assert cu_tool._capture_after_mode(action=None) == "vision"

    def test_the_flag_is_off_by_default(self, monkeypatch):
        _outs, b = _run([
            {"action": "type", "text": "hello", "capture_after": True},
        ], monkeypatch)                             # NO config: the opt-in default is off
        assert b.log == ["som"]

    def test_adaptive_off_respects_a_mode_override(self, monkeypatch):
        _outs, b = _run([
            {"action": "click", "element": 1, "capture_after": True},
        ], monkeypatch, config={"capture_after_adaptive": False, "capture_after_mode": "vision"})
        assert b.log == ["vision"]

    def test_an_explicitly_configured_mode_wins_over_the_table(self, monkeypatch):
        """The REVERSED precedence (the round-1 review's finding 4): an explicitly configured
        NON-DEFAULT capture_after_mode wins for EVERY action, the text actions included — the
        adaptive table fills in only while the configured mode is the default. The per-call form
        (an F4b per-call override) wins the same way when that merge lands."""
        _outs, b = _run([
            {"action": "type", "text": "hi", "capture_after": True},
        ], monkeypatch, config={**ON, "capture_after_mode": "vision"})
        assert b.log == ["vision"]

    def test_a_bad_adaptive_value_parses_to_off(self, monkeypatch):
        _outs, b = _run([
            {"action": "type", "text": "hello", "capture_after": True},
        ], monkeypatch, config={"capture_after_adaptive": "garbage"})
        assert b.log == ["som"]

    def test_the_real_boolean_contract(self, monkeypatch):
        """Only a literal True enables the limb — integers and truthy strings stay off."""
        _outs, b = _run([
            {"action": "type", "text": "hello", "capture_after": True},
        ], monkeypatch, config={"capture_after_adaptive": 1})
        assert b.log == ["som"]
        _outs, b = _run([
            {"action": "type", "text": "hello", "capture_after": True},
        ], monkeypatch, config={"capture_after_adaptive": "true"})
        assert b.log == ["som"]

    def test_a_config_load_failure_falls_back_to_uniform_som(self, monkeypatch):
        import hermes_cli.config as hcfg
        b = _ModeLoggingBackend()
        from approval import gate
        monkeypatch.setattr(gate, "is_approved", lambda key, pattern="": True)
        monkeypatch.setattr(gate, "_yolo_active", lambda: True)
        sid = f"n3-{uuid.uuid4().hex}"
        with patch.object(cu_tool, "_new_backend", lambda mode: b), \
             patch.object(hcfg, "load_config", lambda: (_ for _ in ()).throw(RuntimeError("cfg boom"))):
            cu_tool.handle_computer_use(
                {"action": "type", "text": "x", "capture_after": True}, session_id=sid)
        assert b.log == ["som"]                     # the documented fallback: uniform som

    def test_an_unhashable_action_keeps_the_configured_mode(self, monkeypatch):
        import hermes_cli.config as hcfg
        cfg = {"computer_use": {"capture_after_mode": "vision"}}
        with patch.object(hcfg, "load_config", lambda: cfg):
            assert cu_tool._capture_after_mode(action=["not", "hashable"]) == "vision"


class TestAdaptiveFollowupShape:
    def test_the_ax_followup_carries_elements_and_the_action_payload(self, monkeypatch):
        outs, _b = _run([
            {"action": "type", "text": "hello", "capture_after": True},
        ], monkeypatch, config=ON)
        payload = _q(outs[0])
        assert payload["mode"] == "ax"
        assert payload["elements"][0]["label"] == "fresh text"
        assert payload["action"] == "type_text" and payload["effect"] == "typed"   # the real native name

    def test_the_ax_followup_with_a_populated_png_stays_off_the_image_paths(self, monkeypatch):
        """A native AX capture can fetch and decode pixels — a populated png_b64 on an ax frame
        must NOT route it through the image paths (no aux call, no digest, no multimodal)."""
        b = _ModeLoggingBackend()
        ax_with_png = CaptureResult(mode="ax", width=100, height=100, png_b64=_PNG,
                                     elements=[_el(1, "AXTextField", "v")], app=None)
        b.capture = lambda mode="som", app=None, **kw: (b.log.append(mode) or ax_with_png)
        from approval import gate
        monkeypatch.setattr(gate, "is_approved", lambda key, pattern="": True)
        monkeypatch.setattr(gate, "_yolo_active", lambda: True)
        sid = f"n3-{uuid.uuid4().hex}"
        aux_calls = []
        import hermes_cli.config as hcfg
        with patch.object(cu_tool, "_new_backend", lambda mode: b), \
             patch.object(hcfg, "load_config", lambda: {"computer_use": dict(ON)}), \
             patch.object(cu_tool, "_route_capture_through_aux_vision",
                          lambda *a, **k: aux_calls.append(1) or None):
            cu_tool.handle_computer_use(
                {"action": "type", "text": "x", "capture_after": True}, session_id=sid)
        assert b.log == ["ax"]
        assert aux_calls == []                      # no auxiliary call for the ax frame

    def test_the_ax_spill_path_works(self, monkeypatch):
        """A large ax frame spills like any capture: 100 inline, the rest to the elements file."""
        b = _ModeLoggingBackend()
        many = [_el(i, "AXButton", f"b{i}") for i in range(1, 151)]
        ax_many = CaptureResult(mode="ax", width=0, height=0, png_b64="",
                                elements=many, app=None)
        b.capture = lambda mode="som", app=None, **kw: (b.log.append(mode) or ax_many)
        from approval import gate
        monkeypatch.setattr(gate, "is_approved", lambda key, pattern="": True)
        monkeypatch.setattr(gate, "_yolo_active", lambda: True)
        import hermes_cli.config as hcfg
        sid = f"n3-{uuid.uuid4().hex}"
        with patch.object(cu_tool, "_new_backend", lambda mode: b), \
             patch.object(hcfg, "load_config", lambda: {"computer_use": dict(ON)}):
            out = cu_tool.handle_computer_use(
                {"action": "type", "text": "x", "capture_after": True}, session_id=sid)
        assert b.log == ["ax"]                      # the REQUEST was ax (not merely the result's label)
        payload = _q(out)
        assert payload["mode"] == "ax" and len(payload["elements"]) == 100
        assert payload["total_elements"] == 150

    def test_the_dedup_state_across_an_ax_followup_seeded_session(self, monkeypatch):
        """The seeded session (the round-1 review's probe): som -> ax -> som with the SAME valid
        PNG. The first som delivers; the ax frame NEITHER SEEDS NOR CLEARS the previous image's
        digest; the second som is suppressed as unchanged (streak advancing). PRESERVED behavior."""
        outs, b = _run([
            {"action": "capture", "mode": "som"},                       # seeds the digest
            {"action": "type", "text": "x", "capture_after": True},     # ax: must not touch it
            {"action": "capture", "mode": "som"},                       # same png -> unchanged
        ], monkeypatch, config=ON)
        assert b.log == ["som", "ax", "som"]
        first, _ax, third = _q(outs[0]), _q(outs[1]), _q(outs[2])
        assert first.get("screen_unchanged") is None                    # delivered
        assert _ax["mode"] == "ax" and _ax.get("screen_unchanged") is None
        assert third.get("screen_unchanged") is True                    # the digest survived the ax frame

    def test_the_dedup_state_across_an_ax_followup_empty_session(self, monkeypatch):
        """The empty session: the ax follow-up runs with NO prior digest; the later som capture
        of that screen is delivered (not suppressed) — the ax frame recorded nothing. The claim
        is scoped to this route (the aux-unavailable text delivery), not unconditional."""
        outs, b = _run([
            {"action": "type", "text": "x", "capture_after": True},     # ax, nothing seeded
            {"action": "capture", "mode": "som"},                       # delivered: nothing to match
        ], monkeypatch, config=ON)
        assert b.log == ["ax", "som"]
        second = _q(outs[1])
        assert second.get("screen_unchanged") is None                   # delivered, not suppressed

    def test_a_som_followup_still_dedups_normally(self, monkeypatch):
        """The default (som) path is untouched by N3: two identical som follow-ups keep the
        existing unchanged-frame behavior."""
        outs, b = _run([
            {"action": "click", "element": 1, "capture_after": True},
            {"action": "click", "element": 1, "capture_after": True},
        ], monkeypatch, config=ON)
        assert b.log == ["som", "som"]
        assert _q(outs[1]).get("screen_unchanged") is True

    def test_the_mode_choice_is_stateless(self, monkeypatch):
        """No cross-call state: the mode derives from res.action alone — mixed actions in one
        session each get their own mode, in either order."""
        _outs, b = _run([
            {"action": "click", "element": 1, "capture_after": True},
            {"action": "type", "text": "x", "capture_after": True},
            {"action": "click", "element": 1, "capture_after": True},
        ], monkeypatch, config=ON)
        assert b.log == ["som", "ax", "som"]        # the second click's png matches the first -> unchanged,
        # but the MODE sequence is the contract: som, ax, som — stateless per action


class TestAdaptiveSurface:
    def test_the_explicit_capture_mode_is_untouched(self, monkeypatch):
        """The model's explicit capture mode parameter is NOT adapted — only follow-ups are."""
        _outs, b = _run([
            {"action": "type", "text": "hello", "capture_after": True},
            {"action": "capture", "mode": "vision"},
        ], monkeypatch, config=ON)
        assert b.log == ["ax", "vision"]

    def test_a_requested_followup_after_successful_focus_keeps_the_configured_mode(self, monkeypatch):
        """A successful focus_app can request a follow-up like any action: with the adaptive flag
        on it still gets the CONFIGURED mode (focus is not a text-delivery action). Pinned through
        the real parser with a successful focus result."""
        outs, b = _run([
            {"action": "focus_app", "app": "kate", "capture_after": True},
        ], monkeypatch, config=ON)
        assert _q(outs[0]).get("ok") is True
        assert b.log == ["som"]                     # the configured mode, not the adaptive table
        assert cu_tool._capture_after_mode(action="focus_app") == "som"

    def test_no_schema_change(self):
        """N3 adds no schema properties: the prompt-cache-frozen surface is untouched."""
        from tools.computer_use.schema import _PROPERTIES
        assert "capture_after_adaptive" not in _PROPERTIES
        assert "capture_after_mode" not in _PROPERTIES
        enum = _PROPERTIES["action"]["enum"]
        assert "type" in enum and "set_value" in enum and "capture" in enum

    def test_the_setting_defaults_off_via_the_tool_fallback(self):
        from hermes_cli.config_defaults import DEFAULT_CONFIG
        cu = DEFAULT_CONFIG.get("computer_use") or {}
        assert cu.get("capture_after_mode") == "som"
        # capture_after_adaptive is intentionally NOT registered in
        # config_defaults (the FILE_LINES cap on that file is at its limit):
        # tools/computer_use/tool.py supplies the opt-in default itself via
        # `cfg.get("capture_after_adaptive", False) is True`.
        assert "capture_after_adaptive" not in cu
