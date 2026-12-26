"""Computer-use backend that drives the desktop through localdive atomic tools.

Hermes's configured main model stays the planner in ``main_model`` mode: this
backend only captures, grounds, and executes. ``run_task`` is refused unless
``computer_use.localdive.mode`` is ``delegate``.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

from tools.computer_use.backend import ActionResult, CaptureResult, ComputerUseBackend, UIElement
from tools.computer_use.localdive_client import LocalDiveMcpClient, LocalDiveTransport, LocalDiveUnavailable
from tools.computer_use.localdive_config import LocalDiveSettings, load_localdive_settings
from tools.computer_use.ollama_unload import OllamaUnloadError, unload_ollama_models
from tools.computer_use.vram_guard import VramGuardError, check_vram_guard

logger = logging.getLogger(__name__)

# Actions that may load the local eyes model.
_GROUNDING_TOOLS = frozenset({"locate", "click", "point", "run_task"})


class LocalDiveBackend(ComputerUseBackend):
    """Maps the computer_use ABC onto localdive MCP tools."""

    def __init__(
        self,
        *,
        permission_mode: str = "standard",
        settings: LocalDiveSettings | None = None,
        client: LocalDiveTransport | None = None,
        vram_probe: Callable[[], Optional[int]] | None = None,
        busy_fetch: Callable[[str, float], Any] | None = None,
        unload_post: Callable[[str, dict, float], None] | None = None,
    ) -> None:
        self.permission_mode = permission_mode
        self.settings = settings or load_localdive_settings()
        self._client = client
        self._vram_probe = vram_probe
        self._busy_fetch = busy_fetch
        self._unload_post = unload_post
        self._started = False
        self._elements: list[UIElement] = []
        self._last_app = ""
        self._last_target: dict[str, Any] = {}

    def start(self) -> None:
        if not self.settings.enabled:
            raise LocalDiveUnavailable(
                "localdive is disabled. Set computer_use.localdive.enabled: true and "
                "computer_use.backend: localdive.",
                code="localdive_disabled",
            )
        client = self._ensure_client()
        if not client.available():
            raise LocalDiveUnavailable(
                "localdive is not installed or not on PATH. Install localdive, then retry.",
            )
        client.start()
        self._started = True

    def stop(self) -> None:
        client = self._client
        self._started = False
        if client is not None:
            try:
                client.stop()
            except Exception:
                logger.debug("localdive mcp stop failed", exc_info=True)
        self._unload()

    def is_available(self) -> bool:
        if not self.settings.enabled:
            return False
        client = self._client
        if client is not None:
            return client.available()
        from tools.computer_use.localdive_client import resolve_command
        return resolve_command(self.settings.command) is not None

    def capture(self, mode: str = "som", app: Optional[str] = None, pid: Optional[int] = None,
                window_id: Optional[int] = None) -> CaptureResult:
        del pid, window_id  # localdive captures the front window / configured monitor
        shot = self._call("screenshot", {})
        controls = self._call("controls", {}) if mode in {"som", "ax"} else {"controls": []}
        elements = _elements_from_controls(controls)
        self._elements = elements
        self._last_app = str(controls.get("app") or app or "")
        png = shot.get("png_base64") if mode != "ax" else None
        note = str(controls.get("note") or "")
        return CaptureResult(
            mode=mode,
            width=int(shot.get("width") or 0),
            height=int(shot.get("height") or 0),
            png_b64=png if isinstance(png, str) else None,
            elements=elements if mode != "vision" else [],
            app=self._last_app,
            window_title=str(controls.get("window") or ""),
            png_bytes_len=len(png) if isinstance(png, str) else 0,
            image_mime_type="image/png" if png else None,
            note=note,
        )

    def click(self, *, element: Optional[int] = None, x: Optional[int] = None, y: Optional[int] = None,
              button: str = "left", click_count: int = 1, modifiers: Optional[list[str]] = None,
              delivery_mode: Optional[str] = None, bring_to_front: bool = False,
              target: Optional[str] = None) -> ActionResult:
        del modifiers, delivery_mode, bring_to_front
        self._fence()
        args: dict[str, Any] = {"button": button or "left", "double": click_count > 1}
        if target:
            args["target"] = target
        elif element is not None:
            label = self._label_for(element)
            if not label:
                return ActionResult(ok=False, action="click", code="unknown_element",
                                    message=f"No captured control matches element {element}. Capture again.")
            args["target"] = label
        elif x is not None and y is not None:
            args["x"], args["y"] = int(x), int(y)
        else:
            return ActionResult(ok=False, action="click", code="missing_target",
                                message="click needs an element, a target description, or x and y.")
        return self._action("click", "click", args)

    def drag(self, **kw: Any) -> ActionResult:
        del kw
        return ActionResult(ok=False, action="drag", code="unsupported_action",
                            message="localdive does not expose drag; use click, scroll, and type.")

    def scroll(self, *, direction: str, amount: int = 3, element: Optional[int] = None,
               x: Optional[int] = None, y: Optional[int] = None, modifiers: Optional[list[str]] = None,
               delivery_mode: Optional[str] = None, bring_to_front: bool = False) -> ActionResult:
        del x, y, modifiers, delivery_mode, bring_to_front
        self._fence()
        args: dict[str, Any] = {"direction": direction, "amount": max(1, int(amount))}
        if element is not None:
            label = self._label_for(element)
            if label:
                args["target"] = label
        return self._action("scroll", "scroll", args)

    def type_text(self, text: str, *, delivery_mode: Optional[str] = None,
                  bring_to_front: bool = False) -> ActionResult:
        del delivery_mode, bring_to_front
        self._fence()
        return self._action("type", "type_text", {"text": text})

    def key(self, keys: str, *, delivery_mode: Optional[str] = None, bring_to_front: bool = False) -> ActionResult:
        del delivery_mode, bring_to_front
        self._fence()
        chord = [part for part in str(keys).replace(" ", "").split("+") if part]
        return self._action("key", "press_keys", {"keys": chord or [keys]})

    def list_apps(self) -> list[dict[str, Any]]:
        controls = self._call("controls", {})
        app = str(controls.get("app") or "")
        return [{"name": app, "windows": 1}] if app else []

    def focus_app(self, app: str, raise_window: bool = False) -> ActionResult:
        del raise_window
        self._fence()
        return self._action("focus_app", "open", {"what": app})

    def set_value(self, value: str, element: Optional[int] = None) -> ActionResult:
        self._fence()
        args: dict[str, Any] = {"text": value}
        if element is not None:
            label = self._label_for(element)
            if label:
                args["target"] = label
        return self._action("set_value", "type_text", args)

    def locate(self, target: str) -> ActionResult:
        result = self._call("locate", {"target": target})
        return _result_from_payload("locate", result)

    def point(self, target: str, note: str = "") -> ActionResult:
        # The standalone MCP server has no overlay. Fall back to locate so the
        # planner still gets coordinates without requiring localdive up.
        pointed = self._call("point", {"target": target, "note": note})
        if pointed.get("ok"):
            return _result_from_payload("point", pointed)
        located = self._call("locate", {"target": target})
        located = {**located, "overlay": False, "note": pointed.get("error") or pointed.get("fix") or ""}
        return _result_from_payload("point", located)

    def open_target(self, what: str) -> ActionResult:
        self._fence()
        return self._action("open", "open", {"what": what})

    def status(self) -> ActionResult:
        return _result_from_payload("status", self._call("status", {}))

    def run_task(self, goal: str, *, mode: str = "do", app: Optional[str] = None) -> ActionResult:
        if not self.settings.delegate:
            return ActionResult(
                ok=False, action="run_task", code="delegate_disabled",
                message="run_task is available only when computer_use.localdive.mode is delegate. "
                        "In main_model mode the configured Hermes model plans each atomic action.",
            )
        self._fence()
        args: dict[str, Any] = {"goal": goal, "mode": mode or "do"}
        if app:
            args["app"] = app
        result = self._action("run_task", "run_task", args)
        self._unload()
        return result

    def _ensure_client(self) -> LocalDiveTransport:
        if self._client is None:
            # Hermes approval already ran. confirm_actions keeps localdive's own
            # risky-action questions; the MCP client accepts them only after that gate.
            # confirm_actions false starts the server with --allow-risky.
            self._client = LocalDiveMcpClient(
                self.settings.command, allow_risky=not self.settings.confirm_actions,
            )
        return self._client

    def _call(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if tool in _GROUNDING_TOOLS:
            try:
                self._guard()
            except VramGuardError as exc:
                return {"ok": False, "error": str(exc), "code": exc.code}
        try:
            if not self._started:
                self.start()
            payload = self._ensure_client().call(tool, arguments)
        except LocalDiveUnavailable as exc:
            return {"ok": False, "error": str(exc), "code": exc.code}
        except VramGuardError:
            raise
        except Exception as exc:
            return {"ok": False, "error": f"localdive {tool} failed: {exc}", "code": "localdive_error"}
        if not isinstance(payload, dict):
            return {"ok": False, "error": f"localdive {tool} returned a non-object", "code": "localdive_error"}
        return payload

    def _action(self, action: str, tool: str, arguments: dict[str, Any]) -> ActionResult:
        try:
            payload = self._call(tool, arguments)
        except VramGuardError as exc:
            return ActionResult(ok=False, action=action, code=exc.code, message=str(exc))
        return _result_from_payload(action, payload)

    def _guard(self) -> None:
        check_vram_guard(self.settings.vram_guard, probe=self._vram_probe, fetch=self._busy_fetch)

    def _unload(self) -> None:
        if not self.settings.unload_after_use:
            return
        try:
            unload_ollama_models(
                self.settings.ollama_base_url, self.settings.models_to_unload(), post=self._unload_post,
            )
        except OllamaUnloadError as exc:
            logger.info("localdive ollama unload skipped: %s", exc)

    def _label_for(self, element: int) -> str:
        for item in self._elements:
            if item.index == element:
                return item.label
        return ""

    def _fence(self) -> None:
        fence = self.input_fence
        if fence is not None:
            fence()


def _elements_from_controls(payload: dict[str, Any]) -> list[UIElement]:
    elements: list[UIElement] = []
    for index, raw in enumerate(payload.get("controls") or [], start=1):
        if not isinstance(raw, dict):
            continue
        box = raw.get("box") or [0, 0, 0, 0]
        try:
            bounds = tuple(int(v) for v in list(box)[:4])
        except (TypeError, ValueError):
            bounds = (0, 0, 0, 0)
        if len(bounds) != 4:
            bounds = (0, 0, 0, 0)
        elements.append(UIElement(
            index=index,
            role=str(raw.get("role") or ""),
            label=str(raw.get("name") or raw.get("id") or ""),
            bounds=bounds,  # type: ignore[arg-type]
            app=str(payload.get("app") or ""),
            attributes={"id": raw.get("id"), "state": raw.get("state") or {}},
        ))
    return elements


def _result_from_payload(action: str, payload: dict[str, Any]) -> ActionResult:
    ok = bool(payload.get("ok"))
    message = str(payload.get("summary") or payload.get("error") or payload.get("note") or "")
    return ActionResult(
        ok=ok,
        action=action,
        message=message,
        meta={k: v for k, v in payload.items() if k not in {"png_base64"}},
        code=None if ok else str(payload.get("code") or "localdive_error"),
    )
