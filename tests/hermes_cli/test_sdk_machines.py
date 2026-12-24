"""An SDK computer-use driver selected by ``computer_use.backend`` serves the real tool in-process."""

import json
import os

import hermes_yaml as yaml
import pytest

from hermes_cli import plugins
from hermes_cli.plugin_validate import validate_plugin_dir
from tests.computer_use_fakes import reset_backend
from tests.hermes_cli.plugin_host_support import _home_with_plugins

pytestmark = pytest.mark.platforms("posix")

_DESK = """
import os
from hermes_sdk import Plugin
from hermes_sdk.providers import ActionResult, CaptureResult, ComputerUseBackend, ComputerUseProvider, UIElement

plugin = Plugin()


class Desk(ComputerUseBackend):
    def __init__(self, mode):
        self.mode, self.calls = mode, []

    def start(self):
        self.calls.append("start")

    def stop(self):
        self.calls.append("stop")

    def is_available(self):
        return True

    def capture(self, mode="som", app=None, pid=None, window_id=None):
        self._last_app = app
        self._last_target = {"pid": pid, "window_id": window_id}
        button = UIElement(index=1, role="AXButton", label="Save", bounds=(10, 20, 30, 40), app=str(app))
        return CaptureResult(mode=mode, width=800, height=600, app=f"{app}:{pid}@{os.getpid()}",
                             window_title=self.mode, elements=[button])

    def click(self, *, element=None, x=None, y=None, button="left", click_count=1, modifiers=None,
              delivery_mode=None, bring_to_front=False):
        return ActionResult(ok=True, action="click", message=f"{element}:{button}:{modifiers}", effect="confirmed")

    def drag(self, *, from_element=None, to_element=None, from_xy=None, to_xy=None, button="left",
             modifiers=None, delivery_mode=None, bring_to_front=False):
        return ActionResult(ok=True, action="drag", message=f"{type(from_xy).__name__}{from_xy}")

    def scroll(self, *, direction, amount=3, **kwargs):
        return ActionResult(ok=True, action="scroll")

    def type_text(self, text, **kwargs):
        return ActionResult(ok=True, action="type")

    def key(self, keys, **kwargs):
        return ActionResult(ok=True, action="key")

    def list_apps(self):
        return [{"pid": os.getpid(), "calls": self.calls}]

    def focus_app(self, app, raise_window=False):
        return ActionResult(ok=True, action="focus_app")

    def set_value(self, value, element=None):
        return ActionResult(ok=True, action="set_value")


class Driver(ComputerUseProvider):
    def __init__(self, services):
        self.services = services

    @property
    def name(self):
        return "sdkdesk"

    def create_backend(self, *, permission_mode):
        return Desk(f"{self.services.profile}:{permission_mode}")


plugin.provider(Driver)
"""


@pytest.fixture(params=["in_process"])  # the host refuses drivers: it does not forward ``input_fence``
def desk(tmp_path, monkeypatch, request):
    home = _home_with_plugins(tmp_path, monkeypatch, {"sdkdesk": _DESK}, isolation=request.param)
    folder = home / "plugins" / "sdkdesk"
    (folder / "plugin.yaml").write_text("name: sdkdesk\nversion: 1.0.0\ndescription: Desk driver\n", encoding="utf-8")
    config = yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))
    (home / "config.yaml").write_text(yaml.safe_dump({**config, "computer_use": {"backend": "sdkdesk"}}),
                                      encoding="utf-8")
    from tools.computer_use import tool

    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    tool.set_approval_callback(lambda command, description, **kw: "once")
    reset_backend()
    manager = plugins.get_plugin_manager()
    yield request.param, manager, folder
    reset_backend()
    tool.set_approval_callback(None)
    manager.unload()
    host = getattr(manager, "_plugin_host_instance", None)
    if host is not None:
        host.shutdown()


def test_sdk_driver_answers_the_computer_use_tool_with_typed_results(desk):
    from hermes_cli.plugin_host import is_hosted_object
    from plugins.computer_use import get_active_provider, load_computer_use_provider
    from tools.computer_use.backend import ActionResult, CaptureResult
    from tools.computer_use.tool import check_computer_use_requirements, handle_computer_use

    isolation, manager, folder = desk
    report = validate_plugin_dir(folder, require_sdk=True)
    assert report.ok and not report.warnings, report.to_dict()
    assert check_computer_use_requirements() is True
    shot = json.loads(handle_computer_use({"action": "capture", "mode": "ax", "app": "Notes", "pid": 7},
                                          session_id="s1"))
    driver_pid = os.getpid() if isolation == "in_process" else manager._plugin_host().info["pid"]
    assert (driver_pid == os.getpid()) is (isolation == "in_process")
    assert shot["app"] == f"Notes:7@{driver_pid}" and shot["window_title"] == "default:standard"
    assert "#1 AXButton 'Save' @ (10, 20, 30, 40) [Notes]" in shot["summary"]
    for wrong in ({"app": "Mail"}, {"pid": 8}):
        refused = json.loads(handle_computer_use({"action": "click", "element": 1, **wrong}, session_id="s1"))
        assert refused["code"] == "input_target_mismatch"
    clicked = json.loads(handle_computer_use(
        {"action": "click", "element": 3, "modifiers": ["cmd"], "capture_after": True}, session_id="s1"))
    assert clicked["ok"] is True and clicked["message"] == "3:left:['cmd']" and clicked["effect"] == "confirmed"
    assert clicked["app"] == f"Notes:None@{driver_pid}"
    dragged = json.loads(handle_computer_use(
        {"action": "drag", "from_coordinate": [1, 2], "to_coordinate": [3, 4]}, session_id="s1"))
    assert dragged["message"] == "tuple(1, 2)"
    apps = json.loads(handle_computer_use({"action": "list_apps"}, session_id="s1"))["apps"]
    assert apps == [{"pid": driver_pid, "calls": ["start"]}]

    backend = get_active_provider().create_backend(permission_mode="bounded")
    capture = backend.capture(mode="ax", app="Mail")
    waited = backend.wait(0)
    assert type(capture) is CaptureResult and capture.window_title == "default:bounded"
    assert capture.elements[0].bounds == (10, 20, 30, 40)
    assert type(waited) is ActionResult and waited.message == "waited 0.00s"
    assert is_hosted_object(get_active_provider()) is (isolation == "host")
    assert not is_hosted_object(load_computer_use_provider("cua"))
