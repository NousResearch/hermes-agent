"""The agent built for a session with the user's computer: its tools, its prompt, its resume decision."""
from copy import deepcopy
from types import SimpleNamespace

DEVICE = {"device_id": "testdevice01", "mode": "always", "os": "windows", "os_version": "Windows 11 Pro 23H2",
          "arch": "x64", "hostname": "DESK", "username": "tek", "home": "C:\\Users\\tek", "shell": "Git Bash 2.47.1",
          "shell_available": True, "cwd": "/c/Users/tek", "temp_dir": "/tmp", "computer_use": False, "app_version": "",
          "hardware": {"cpu": "Ryzen 9", "cores": 32, "memory_gb": 254, "gpus": ["RTX 4090 (24 GB)"]}}


def _agent(device, toolsets=("terminal", "file")):
    from tools.user_device.descriptor import user_device_build_scope
    from tools.toolsets import agent_tool_surface
    from tools.schemas import get_tool_definitions
    agent = SimpleNamespace(platform="desktop", model="m", provider="p", session_id="s1", pass_session_id=False,
                            enabled_toolsets=list(toolsets), disabled_toolsets=None)
    defs = get_tool_definitions(enabled_toolsets=list(toolsets), quiet_mode=True)
    with user_device_build_scope(device):
        agent.tools = agent_tool_surface(agent, defs)
    return agent, defs


def _props(tools, name):
    return next(t for t in tools if t["function"]["name"] == name)["function"]["parameters"]["properties"]


def test_device_parameter_is_per_agent_and_never_touches_the_cached_definitions():
    with_device, cached = _agent(DEVICE)
    for name in ("terminal", "read_file", "write_file", "patch", "search_files"):
        prop = _props(with_device.tools, name)["device"]
        assert prop["enum"] == ["agent", "user"] and "(Windows)" in prop["description"]
        assert "device" not in _props(cached, name)
    without, _ = _agent(None)
    assert all("device" not in (t["function"]["parameters"].get("properties") or {}) for t in without.tools)


def test_device_guidance_does_not_infer_the_chat_client_from_the_computer():
    from agent.user_device_prompt import agent_user_device_block

    agent, _ = _agent(DEVICE)
    prompt = agent_user_device_block(agent)
    description = _props(agent.tools, "terminal")["device"]["description"]
    assert "DESK" in prompt and "23H2" not in description
    assert "linked their computer" in prompt and "User's computer" in description
    assert "Hermes Desktop" not in prompt and "Hermes Desktop" not in description


def test_stored_prompt_is_reused_only_for_the_same_device():
    """The resume decision: a stored prompt written for this device is kept (an Ask/Always change too);
    turning the setting on or off, or another computer, rebuilds it."""
    from agent.conversation_loop import _stored_prompt_matches_runtime
    from agent.user_device_prompt import agent_user_device_block
    from tools.user_device.descriptor import device_fingerprint
    on, _ = _agent(DEVICE)
    block = agent_user_device_block(on)
    assert block.startswith("## User's computer") and "Git for Windows" not in block
    assert "Windows x64, Ryzen 9, 32 cores, 254 GB memory, GPU: RTX 4090 (24 GB); hostname DESK" in block
    assert "23H2" not in block
    updated, _ = _agent({**DEVICE, "os_version": "Windows 11 Pro 24H2"})
    assert agent_user_device_block(updated) == block  # an OS update keeps the cached prompt
    older_app, _ = _agent({**DEVICE, "hardware": None})
    assert "- User's computer: Windows x64; hostname DESK" in agent_user_device_block(older_app)
    stored = f"identity\n\n{block}\n\nModel: m\nProvider: p"
    assert _stored_prompt_matches_runtime(on, stored)
    asking, _ = _agent({**DEVICE, "mode": "ask"})
    assert _stored_prompt_matches_runtime(asking, stored)
    off, _ = _agent(None)
    assert not _stored_prompt_matches_runtime(off, stored)
    assert _stored_prompt_matches_runtime(off, "identity\n\nModel: m\nProvider: p")
    for hardware in (None, {**DEVICE["hardware"], "memory_gb": 512, "gpus": []}):
        measured, _ = _agent({**DEVICE, "hardware": hardware})
        assert _stored_prompt_matches_runtime(measured, stored)
        assert device_fingerprint({**DEVICE, "hardware": hardware}) == device_fingerprint(DEVICE)
    mac, _ = _agent({**DEVICE, "arch": "arm64"})
    assert not _stored_prompt_matches_runtime(mac, stored)
    other, _ = _agent({**DEVICE, "device_id": "otherdevice2", "hostname": "LAPTOP"})
    assert not _stored_prompt_matches_runtime(other, stored)
    no_bash, _ = _agent({**DEVICE, "shell_available": False})
    assert "Git for Windows" in agent_user_device_block(no_bash)


def test_computer_use_gets_device_only_when_the_users_computer_has_the_driver():
    """device on computer_use follows descriptor.computer_use, and the tool is offered for the user's computer
    even where this machine's own check leaves it out."""
    toolsets = ("terminal", "computer_use")
    without, _ = _agent(DEVICE, toolsets)
    assert all("device" not in _props([t], "computer_use") for t in without.tools
               if t["function"]["name"] == "computer_use")
    with_driver, _ = _agent({**DEVICE, "computer_use": True}, toolsets)
    assert _props(with_driver.tools, "computer_use")["device"]["enum"] == ["agent", "user"]


def test_session_pin_follows_desktop_computer_use_on_a_headless_host():
    """The same chat can gain and lose a Desktop driver without any registry or toolset change."""
    from agent import tool_snapshot
    from tools.registry import registry
    from tools.toolsets import agent_tool_surface, tool_selection_key

    pins = {}
    store = SimpleNamespace(update_session_tool_names=pins.__setitem__)

    def build(device):
        # Start with the host's terminal only, independent of drivers installed on the test machine.
        agent, host_tools = _agent(device, ("terminal",))
        agent.enabled_toolsets.append("computer_use")
        agent.tools = agent_tool_surface(agent, host_tools)
        agent.valid_tool_names = set(tool_snapshot.agent_tool_names(agent))
        agent._tool_snapshot_generation = registry._generation
        agent._tool_snapshot_selection = tool_selection_key(agent.enabled_toolsets, None)
        agent._session_db = store
        return agent

    mobile = build(None)
    tool_snapshot.persist_agent_tool_names(mobile)
    desktop = build({**DEVICE, "computer_use": True})
    tool_snapshot.restore_agent_tool_prefix(desktop, pins[mobile.session_id])
    assert "computer_use" in desktop.valid_tool_names
    assert _props(desktop.tools, "computer_use")["device"]["enum"] == ["agent", "user"]
    assert "computer_use" in {t["function"]["name"] for t in pins[desktop.session_id]["tools"]}

    detached = build(None)
    tool_snapshot.restore_agent_tool_prefix(detached, pins[desktop.session_id])
    assert "computer_use" not in detached.valid_tool_names
    assert "device" not in _props(detached.tools, "terminal")


def test_restoring_a_pin_keeps_computer_use_on_the_users_computer():
    """A saved description can predate the current wording even with the same tool pin version."""
    from agent.tool_snapshot import restore_agent_tool_prefix, tool_pin_version
    from tools.toolsets import agent_tool_surface

    agent, _ = _agent({**DEVICE, "computer_use": True}, ("computer_use",))
    agent.tools = agent_tool_surface(agent, [])  # no driver on the agent host
    current = deepcopy(_props(agent.tools, "computer_use")["device"])
    assert "no computer-use driver" in current["description"]
    pinned = deepcopy(agent.tools)
    pinned[0]["function"]["description"] = "Pinned computer controls."
    _props(pinned, "computer_use")["device"]["description"] = "Use the user's computer via Hermes Desktop."

    restore_agent_tool_prefix(agent, {"version": tool_pin_version(), "tools": pinned})

    assert agent.tools[0]["function"]["description"] == "Pinned computer controls."
    assert _props(agent.tools, "computer_use")["device"] == current
