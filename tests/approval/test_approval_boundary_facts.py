"""The approval card's boundary facts: what each says, and how Hermes knows it."""
from approval.boundary import boundary_facts
from approval.gate import _gateway_command_prompt


def test_card_separates_verified_device_from_configured_sandbox():
    docker = boundary_facts("docker", {
        "docker_volumes": ["/home/u/data:/data:ro", "/home/u/out:/out"], "docker_mount_cwd_to_workspace": True,
        "docker_network": False})
    assert docker == {"host": "tool_host", "availability": "configured",
                      "mounts": {"scope": "listed", "source": "configured",
                                 "paths": ["/workspace", "/data (read-only)", "/out"]},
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
