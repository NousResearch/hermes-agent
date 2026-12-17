"""The agent built for a session with the user's computer: its tools, its prompt, its resume decision."""
from types import SimpleNamespace

DEVICE = {"device_id": "testdevice01", "mode": "always", "os": "windows", "os_version": "Windows 11 Pro 23H2",
          "arch": "x64", "hostname": "DESK", "username": "tek", "home": "C:\\Users\\tek", "shell": "Git Bash 2.47.1",
          "shell_available": True, "cwd": "/c/Users/tek", "temp_dir": "/tmp", "computer_use": False, "app_version": ""}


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
        assert prop["enum"] == ["agent", "user"] and "Windows 11 Pro 23H2" in prop["description"]
        assert "device" not in _props(cached, name)
    without, _ = _agent(None)
    assert all("device" not in (t["function"]["parameters"].get("properties") or {}) for t in without.tools)


def test_stored_prompt_is_reused_only_for_the_same_device():
    """The resume decision: a stored prompt written for this device is kept (an Ask/Always change too);
    turning the setting on or off, or another computer, rebuilds it."""
    from agent.conversation_loop import _stored_prompt_matches_runtime
    from agent.user_device_prompt import agent_user_device_block
    on, _ = _agent(DEVICE)
    block = agent_user_device_block(on)
    assert block.startswith("## User's computer") and "Git for Windows" not in block
    stored = f"identity\n\n{block}\n\nModel: m\nProvider: p"
    assert _stored_prompt_matches_runtime(on, stored)
    asking, _ = _agent({**DEVICE, "mode": "ask"})
    assert _stored_prompt_matches_runtime(asking, stored)
    off, _ = _agent(None)
    assert not _stored_prompt_matches_runtime(off, stored)
    assert _stored_prompt_matches_runtime(off, "identity\n\nModel: m\nProvider: p")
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


def test_user_device_prompt_and_schema_forbid_speculative_local_probing():
    """Regression for #170369: keep remote agents on device="agent" unless the user explicitly asks
    to act on their own computer, and forbid speculative probing for missing or ambiguous files."""
    from agent.conversation_loop import _stored_prompt_matches_runtime
    from agent.user_device_prompt import agent_user_device_block

    agent, _ = _agent(DEVICE)
    block = agent_user_device_block(agent)
    lower = block.lower()
    assert "when the task needs their local machine" not in lower
    assert "explicitly asks" in lower
    assert "never probe" in lower
    assert "ask the user" in lower

    for name in ("terminal", "read_file", "write_file", "patch", "search_files"):
        desc = _props(agent.tools, name)["device"]["description"].lower()
        assert "explicitly asks" in desc
        assert "never to probe" in desc

    # A stale stored prompt carrying the old loose wording must be rebuilt on resume.
    stale_block = block.replace(
        "Default to your own machine (device=\"agent\"). Use device=\"user\" only when the user explicitly asks "
        "to inspect or act on their own computer, local files, or apps. Never probe device=\"user\" speculatively "
        "to hunt for missing files or resolve an ambiguous location; ask the user first instead. Files, "
        "processes, and installed programs on the two machines are separate. Actions on the user's computer may "
        "wait for the user to approve them.",
        "Use device=\"user\" when the user asks about or wants something done on their own computer, files or "
        "apps, or when the task needs their local machine. Files, processes and installed programs on the two "
        "machines are separate. Actions on the user's computer may wait for the user to approve them.",
    )
    assert stale_block != block
    assert not _stored_prompt_matches_runtime(agent, f"identity\n\n{stale_block}\n\nModel: m\nProvider: p")
