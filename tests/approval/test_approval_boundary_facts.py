"""The approval card's boundary facts: what each says, and how Hermes knows it."""
from types import SimpleNamespace

from approval import gate
from approval import context as approval_context
from approval.boundary import boundary_facts
from approval.gate import _gateway_command_prompt


def test_card_separates_verified_device_from_configured_sandbox():
    docker = boundary_facts("docker", {
        "docker_volumes": ["/home/u/data:/data:ro", "/home/u/out:/out"], "docker_mount_cwd_to_workspace": True,
        "docker_network": False})
    assert docker == {"host": "tool_host", "availability": "configured",
                      "mounts": {"scope": "listed", "source": "configured",
                                 "paths": ["/workspace", "/data (read-only)", "/out", "/root"]},
                      "network": {"policy": "off", "source": "configured"}}
    # Host paths stay off the card; only the container-side scope is shown.
    assert "/home/u" not in repr(docker)
    device = boundary_facts("device")
    assert device["host"] == "device" and device["availability"] == "verified"
    assert boundary_facts("vercel_sandbox")["mounts"] == {"scope": "unknown", "source": "unknown"}
    assert boundary_facts("my_plugin_backend")["availability"] == "unknown"

    prompt = _gateway_command_prompt("rm -rf x", "delete", "k", ["k"], one_shot=False, runs_on="device",
                                     smart_denied=False, boundary=device)
    assert prompt["boundary"] == device and prompt["runs_on"] == "device"


def test_only_availability_is_ever_labelled_verified():
    """Nothing probes a local or device command's files or network: those facts are implied, not checked."""
    for env_type in ("local", "device"):
        facts = boundary_facts(env_type)
        assert facts["availability"] == "verified"
        assert facts["mounts"]["source"] == facts["network"]["source"] == "configured"


def test_windows_drive_letter_volume_keeps_its_target_and_read_only_mode():
    facts = boundary_facts("docker", {"docker_volumes": [r"C:\Users\Alice\data:/data:ro", "D:/out:/out"],
                                      "container_persistent": False})
    assert facts["mounts"]["paths"] == ["/data (read-only)", "/out"]
    assert "Alice" not in repr(facts)


def test_extra_args_network_none_reports_network_off():
    for extra in (["--network=none"], ["--network", "none"], ["--net=none"]):
        assert boundary_facts("docker", {"docker_extra_args": extra})["network"]["policy"] == "off"
    assert boundary_facts("docker", {"docker_extra_args": ["--network=host"]})["network"]["policy"] == "on"
    assert boundary_facts("docker", {})["network"]["policy"] == "on"


def test_persistent_sandbox_dirs_are_listed_instead_of_no_folders():
    """``container_persistent`` (on by default) binds host dirs at /root and /workspace: never an empty list."""
    assert boundary_facts("docker", {})["mounts"]["paths"] == ["/root", "/workspace"]
    # A user volume already owning /workspace keeps it; the cwd bind moves aside.
    claimed = boundary_facts("docker", {"docker_volumes": ["/srv:/workspace"], "docker_mount_cwd_to_workspace": True})
    assert claimed["mounts"]["paths"] == ["/host-cwd", "/workspace", "/root"]
    assert boundary_facts("docker", {"container_persistent": False})["mounts"]["paths"] == []


def test_docker_settings_never_describe_another_container_backend():
    for env_type in ("podman", "singularity"):
        facts = boundary_facts(env_type, {"docker_volumes": ["/a:/a"], "docker_network": False})
        assert facts["mounts"] == {"scope": "unknown", "source": "unknown"}
        assert facts["network"] == {"policy": "unknown", "source": "unknown"}


def test_cli_prompt_never_reads_terminal_config_for_the_card(monkeypatch):
    """The facts are built only when a gateway card is drawn, not for every guarded command."""
    reads = []
    monkeypatch.setattr(gate, "_boundary_for", lambda *a: reads.append(a) or {})
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    monkeypatch.setenv("HERMES_SESSION_KEY", "boundary-lazy")
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "manual")
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)
    asked = []
    result = gate.check_dangerous_command("rm -rf ./build", "docker", has_host_access=True,
                                          approval_callback=lambda *a, **k: asked.append(a) or "deny")
    assert asked and result["approved"] is False
    assert reads == []


def test_managed_worker_forwards_boundary_and_owner_admits_it(monkeypatch):
    """Worker → owner: the approval frame keeps ``boundary``, and the owner's allowlist accepts it."""
    from agent.managed_worker import WorkerControls
    from gateway.session_managed_worker import _prompt_frame

    monkeypatch.setattr(gate, "ack_gateway_approval", lambda *a: None)
    sent = []
    worker_side = SimpleNamespace(route="r", channel=SimpleNamespace(
        send=lambda kind, **payload: sent.append({"type": kind, **payload})))
    boundary = boundary_facts("docker", {"docker_network": False})
    WorkerControls.approval(worker_side, {"request_id": "p1", "command": "rm x", "description": "d",
                                          "runs_on": "docker", "boundary": boundary, "pattern_key": "k"})
    [frame] = sent
    assert frame["data"]["boundary"] == boundary and "pattern_key" not in frame["data"]

    registered = []
    authority = SimpleNamespace(
        sessions={"s": SimpleNamespace(controls=SimpleNamespace(pending={}, remote_responders={}), route="r")},
        register_approval=lambda sid, gen, route, data: registered.append(data))
    assert _prompt_frame(authority, SimpleNamespace(session_id="s"), {"generation": 1},
                         SimpleNamespace(respond=None), frame)
    assert registered[0]["boundary"] == boundary
