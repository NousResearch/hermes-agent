"""The approval card's boundary facts: what each says, and how Hermes knows it."""
from types import SimpleNamespace

from approval import gate
from approval import context as approval_context
from approval.boundary import boundary_facts
from approval.gate import _gateway_command_prompt

_AUTO = "/root/.hermes/"


def _configured(facts: dict) -> list[str]:
    """The card's mount list without the read-only credential/skills/cache dirs the backend adds itself."""
    return [p for p in facts["mounts"]["paths"] if not p.startswith(_AUTO)]


def test_card_separates_verified_device_from_configured_sandbox():
    docker = boundary_facts("docker", {
        "docker_volumes": ["/home/u/data:/data:ro", "/home/u/out:/out"], "docker_mount_cwd_to_workspace": True,
        "docker_network": False})
    assert _configured(docker) == ["/workspace", "/data (read-only)", "/out", "/root"]
    docker["mounts"].pop("paths")
    docker["mounts"].pop("automatic_count")
    assert docker == {"host": "tool_host", "availability": "configured",
                      "mounts": {"scope": "listed", "source": "configured"},
                      "network": {"policy": "off", "source": "configured"}}
    # Host paths stay off the card; only the container-side scope is shown.
    assert "/home/u" not in repr(docker)
    device = boundary_facts("device")
    assert device["host"] == "device" and device["availability"] == "verified"
    assert boundary_facts("vercel_sandbox")["mounts"] == {"scope": "unknown", "source": "unknown"}
    assert boundary_facts("my_plugin_backend")["availability"] == "unknown"

    prompt = _gateway_command_prompt("rm -rf x", "delete", "k", ["k"], one_shot=False, allow_permanent=True,
                                     runs_on="device", smart_denied=False, boundary=device)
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
    assert _configured(facts) == ["/data (read-only)", "/out"]
    assert "Alice" not in repr(facts)


def test_extra_args_network_none_reports_network_off():
    for extra in (["--network=none"], ["--network", "none"], ["--net=none"]):
        assert boundary_facts("docker", {"docker_extra_args": extra})["network"]["policy"] == "off"
    assert boundary_facts("docker", {})["network"]["policy"] == "on"


def test_extra_args_binds_are_listed_and_host_network_is_not_bridged():
    facts = boundary_facts("docker", {"container_persistent": False, "docker_extra_args": [
        "-v", "/:/host", "--volume=/home/u/ro:/ro:ro", "-v/srv:/srv",
        "--mount", "type=bind,source=/home/u/m,target=/m,readonly", "--mount=type=tmpfs,target=/scratch"]})
    assert _configured(facts) == ["/host", "/ro (read-only)", "/srv", "/m (read-only)"]
    assert "/home/u" not in repr(facts)
    # A bind at /workspace keeps the persistent sandbox's own dir from being listed twice.
    claimed = boundary_facts("docker", {"docker_extra_args": ["-v", "/srv:/workspace"]})
    assert _configured(claimed) == ["/workspace", "/root"]
    for extra in (["--net", "host"], ["--network=host"]):
        assert boundary_facts("docker", {"docker_extra_args": extra})["network"] == {
            "policy": "unrestricted", "source": "configured"}
    assert boundary_facts("docker", {"docker_extra_args": ["--network", "mynet"]})["network"]["policy"] == "on"


def test_extra_args_the_card_cannot_list_make_that_fact_unknown():
    for extra in (["--privileged"], ["--volumes-from", "other"], ["--device", "/dev/sda"], ["-v", "anon"],
                  ["--mount", "type=bind,source=/x"]):
        facts = boundary_facts("docker", {"docker_extra_args": extra})
        assert facts["mounts"] == {"scope": "unknown", "source": "unknown"}, extra
        assert facts["network"] == {"policy": "on", "source": "configured"}, extra
    for extra in (["--network", "container:db"], ["--network"]):
        facts = boundary_facts("docker", {"docker_extra_args": extra})
        assert facts["network"] == {"policy": "unknown", "source": "unknown"}, extra
        assert facts["mounts"]["source"] == "configured", extra


def test_unreadable_config_reports_unknown_instead_of_defaults(monkeypatch):
    unread = boundary_facts("docker", None, has_host_access=True)
    assert unread["mounts"] == {"scope": "unknown", "source": "unknown", "host_access": True}
    assert unread["network"] == {"policy": "unknown", "source": "unknown"}
    from tools import terminal_tool

    def broken():
        raise ValueError("bad terminal config")
    monkeypatch.setattr(terminal_tool, "_get_env_config", broken)
    facts = gate._boundary_for("docker", False)
    assert facts["mounts"] == {"scope": "unknown", "source": "unknown"}
    assert facts["network"] == {"policy": "unknown", "source": "unknown"}


class _Route:
    def __init__(self, connected: bool, withdrawn: bool = False):
        self.withdrawn, self._connected = withdrawn, connected

    def connected(self) -> bool:
        return self._connected


def test_device_card_checks_the_call_route_live():
    """The dispatch checks the route before an authorize that may wait minutes: the card re-checks it."""
    from tools.user_device.routes import CallGrant, current_call
    assert gate._boundary_for("device", False)["availability"] == "unknown"  # no device call at all
    for route, expected in ((_Route(True), "verified"), (_Route(False), "unavailable"),
                            (_Route(True, withdrawn=True), "unavailable")):
        token = current_call.set(CallGrant("g", route=route))
        try:
            assert gate._boundary_for("device", False)["availability"] == expected
        finally:
            current_call.reset(token)


def test_persistent_sandbox_dirs_are_listed_instead_of_no_folders():
    """``container_persistent`` (on by default) binds host dirs at /root and /workspace: never an empty list."""
    assert _configured(boundary_facts("docker", {})) == ["/root", "/workspace"]
    # A user volume already owning /workspace keeps it; the cwd bind moves aside to the first free slot.
    claimed = boundary_facts("docker", {"docker_volumes": ["/srv:/workspace"], "docker_mount_cwd_to_workspace": True})
    assert _configured(claimed) == ["/host-cwd", "/workspace", "/root"]
    both = boundary_facts("docker", {"docker_volumes": ["/srv:/workspace", "/opt:/host-cwd"],
                                     "docker_mount_cwd_to_workspace": True, "container_persistent": False})
    assert _configured(both) == ["/host-cwd-2", "/workspace", "/host-cwd"]


def test_automatic_read_only_mounts_are_disclosed_without_host_paths():
    """The backend binds skills, skill credential files and (persistent) cache dirs read-only on its
    own, so a card with no configured volumes still lists them, by container path only."""
    from hermes_constants import get_hermes_home
    from terminal_backends import credential_files

    home = get_hermes_home()
    (home / "skills").mkdir(parents=True, exist_ok=True)
    (home / "gcloud.json").write_text("{}")
    assert credential_files.register_credential_file("gcloud.json")
    try:
        ephemeral = boundary_facts("docker", {"container_persistent": False})
        assert ephemeral["mounts"]["paths"] == ["/root/.hermes/gcloud.json (read-only)",
                                                "/root/.hermes/skills (read-only)"]
        persistent = boundary_facts("docker", {})["mounts"]["paths"]
        assert "/root/.hermes/cache/documents (read-only)" in persistent
        assert persistent[:2] == ["/root", "/workspace"]
        # The desktop card shows 12 mounts at most: writable and explicit binds must lead the list
        # so the automatic read-only caches can never push them off it.
        bound = boundary_facts("docker", {"docker_extra_args": ["-v", "/srv:/data", "--mount",
                                                                 "type=bind,src=/opt,dst=/opt"]})
        paths = bound["mounts"]["paths"]
        assert len([p for p in paths if p.startswith(_AUTO)]) > 10
        assert paths[:4] == ["/data", "/opt", "/root", "/workspace"]
        assert all(p.startswith(_AUTO) for p in paths[4:])
    finally:
        credential_files.clear_credential_files()
    assert str(home) not in repr(ephemeral) + repr(persistent)


def test_explicit_and_writable_mounts_lead_and_only_the_automatic_tail_is_counted():
    """More configured mounts than any card cap: every one stays ahead of the automatic read-only
    entries, and ``automatic_count`` names exactly that tail, the only part a card may fold."""
    from hermes_constants import get_hermes_home
    from terminal_backends import credential_files

    (get_hermes_home() / "skills").mkdir(parents=True, exist_ok=True)
    volumes = [f"/srv/ro{i}:/ro{i}:ro" for i in range(12)] + ["/srv/out:/out"]
    mounts = boundary_facts("docker", {"docker_volumes": volumes})["mounts"]
    paths, automatic = mounts["paths"], mounts["automatic_count"]
    explicit = [f"/ro{i} (read-only)" for i in range(12)] + ["/out", "/root", "/workspace"]
    assert automatic > 0 and paths[:-automatic] == explicit
    assert all(p.startswith(_AUTO) and p.endswith(" (read-only)") for p in paths[-automatic:])
    assert boundary_facts("docker", {"container_persistent": False})["mounts"]["automatic_count"] == len(
        credential_files.readonly_mount_targets(include_caches=False))


def _pinned(config: dict, host_dir) -> list[str]:
    from approval.boundary import host_cwd
    with host_cwd(host_dir):
        return _configured(boundary_facts("docker", config))


def test_card_lists_the_cwd_bind_the_backend_plans_for_the_pinned_dir(tmp_path, monkeypatch):
    """The card takes the cwd bind from the backend's own planner: a volume already binding the dir
    adds no second mount, a missing or refused dir is not bound, and a free one lands where the
    backend puts it. Without a pin it lists the bind the flag would make (never fewer mounts)."""
    from terminal_backends import docker as docker_backend
    monkeypatch.setattr(docker_backend, "host_cwd_mount_refusal", lambda d: "home" if d.endswith("home") else None)
    project, home = tmp_path / "project", tmp_path / "home"
    project.mkdir(), home.mkdir()
    on = {"docker_mount_cwd_to_workspace": True, "container_persistent": False}
    own = {**on, "docker_volumes": [f"{project}:/workspace"]}
    assert _pinned(own, str(project)) == ["/workspace"]  # the backend's existing_mount: one bind
    assert _configured(boundary_facts("docker", own)) == ["/host-cwd", "/workspace"]  # unpinned: over, never under
    assert _pinned({**on, "docker_volumes": ["/srv:/workspace"]}, str(project)) == ["/host-cwd", "/workspace"]
    assert _pinned(on, str(project)) == ["/workspace"]
    for unbound in (str(home), str(tmp_path / "gone"), None):
        assert _pinned(on, unbound) == [], unbound
    # Persistent: the sandbox's own /workspace comes back when the cwd bind does not take it.
    assert _pinned({**on, "container_persistent": True}, str(home)) == ["/root", "/workspace"]


def test_docker_backend_binds_what_the_shared_plan_says(tmp_path, monkeypatch):
    """``_mount_args`` builds its binds from the same plan the card reads (no daemon needed)."""
    from terminal_backends import docker as docker_backend
    from terminal_backends.docker import DockerEnvironment, plan_docker_mounts
    monkeypatch.setattr(docker_backend, "get_sandbox_dir", lambda: tmp_path / "sandboxes")
    project = tmp_path / "project"
    project.mkdir()
    for volumes in ([], [f"{project}:/workspace"], ["/srv:/workspace"], ["/srv:/workspace", "/o:/host-cwd"]):
        env = object.__new__(DockerEnvironment)
        env._persistent = False
        volume_args, _writable = DockerEnvironment._mount_args(env, volumes, str(project), True, "t")
        plan = plan_docker_mounts(volumes, str(project), True)
        bound = {volume_args[i + 1].rsplit(":", 1)[-1] for i in range(0, len(volume_args), 2)}
        assert (plan.bind_target in bound) if plan.bind_target else plan.existing_mount in bound
        assert env.host_cwd_mount == (plan.bind_target or plan.existing_mount)


_LAYOUTS = ([], ["/srv:/workspace"], ["/srv:/workspace", "/o:/host-cwd"], ["/srv:/workspace:ro", "/o:/host-cwd:ro"],
            ["/srv:/data"])


def test_unpinned_assumed_bind_is_the_backends_bind_for_a_fresh_dir(tmp_path, monkeypatch):
    """Parity: the unpinned card's assumed cwd bind is exactly what the backend plans for a fresh,
    unrefused host dir (one owner of the target rule, ``plan_docker_mounts``), and the card lists the
    same mounts either way; without the flag nothing is assumed."""
    from terminal_backends import docker as docker_backend
    from terminal_backends.docker import plan_docker_mounts
    monkeypatch.setattr(docker_backend, "host_cwd_mount_refusal", lambda d: None)
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    for volumes in _LAYOUTS:
        assumed = plan_docker_mounts(volumes, None, True, assume_cwd_bind=True)
        real = plan_docker_mounts(volumes, str(fresh), True)
        assert (assumed.bind_target, assumed.mount_workspace) == (real.bind_target, real.mount_workspace), volumes
        assert plan_docker_mounts(volumes, None, False, assume_cwd_bind=True).bind_target is None
        for persistent in (True, False):
            config = {"docker_volumes": volumes, "docker_mount_cwd_to_workspace": True, "container_persistent": persistent}
            assert _configured(boundary_facts("docker", config)) == _pinned(config, str(fresh)), (volumes, persistent)


def test_persistent_dirs_are_matched_by_raw_path_not_display_text():
    """A writable mount at the literal directory ``/root (read-only)`` is not ``/root``: the sandbox's
    own persistent /root is still disclosed, and the writable target is not marked read-only."""
    paths = _configured(boundary_facts("docker", {"docker_volumes": ["/srv:/root (read-only)"]}))
    assert paths == ["/root (read-only)", "/root", "/workspace"]
    # A real read-only bind at /root still owns it (no second /root).
    assert _configured(boundary_facts("docker", {"docker_volumes": ["/srv:/root:ro"]})) == [
        "/root (read-only)", "/workspace"]


def test_no_automatic_mounts_counts_zero_and_lists_everything(monkeypatch):
    """Control: with no automatic read-only mounts the count is 0 (a known empty tail), not absent."""
    from terminal_backends import credential_files
    monkeypatch.setattr(credential_files, "readonly_mount_targets", lambda **_: [])
    volumes = [f"/srv/v{i}:/v{i}" for i in range(14)]
    mounts = boundary_facts("docker", {"docker_volumes": volumes, "container_persistent": False})["mounts"]
    assert mounts["automatic_count"] == 0 and mounts["paths"] == [f"/v{i}" for i in range(14)]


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

    monkeypatch.setattr(gate, "observe_gateway_settle", lambda *a: True)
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


def test_gateway_card_for_a_dropped_device_route_says_unavailable(monkeypatch):
    """The real command gate draws the card after the dispatch's check: a route gone since then is not verified."""
    from tools.user_device.routes import CallGrant, current_call
    for k in ("HERMES_CRON_SESSION", "HERMES_YOLO_MODE", "HERMES_INTERACTIVE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.setenv("HERMES_SESSION_KEY", "boundary-device")
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: {"mode": "manual", "timeout": 60})
    monkeypatch.setitem(gate._gateway_notify_cbs, "boundary-device", lambda data: None)
    cards = []
    monkeypatch.setattr(gate, "_await_gateway_decision", lambda key, cb, data, **kw: cards.append(data) or {
        "choice": "deny", "resolved": True})
    token = current_call.set(CallGrant("g", route=_Route(False)))
    try:
        result = gate.check_dangerous_command("rm -rf ./build", "device")
    finally:
        current_call.reset(token)
    assert result["approved"] is False
    [card] = cards
    assert card["runs_on"] == "device" and card["boundary"]["availability"] == "unavailable"


def test_consent_identity_is_the_raw_mounts_not_their_display():
    """A writable target literally named "/x (read-only)" renders like the read-only /x, yet they are
    different boundaries: consent keys on (target, read-only), never the display string, and carries
    no host source. Control: the same raw mounts give the same key."""
    from approval.boundary import host_cwd, mounts_key
    writable = {"docker_volumes": ["/home/u/a:/x (read-only)"], "container_persistent": False}
    readonly = {"docker_volumes": ["/home/u/a:/x:ro"], "container_persistent": False}
    with host_cwd(None):
        assert _configured(boundary_facts("docker", writable)) == _configured(boundary_facts("docker", readonly))
        assert mounts_key("docker", writable) != mounts_key("docker", readonly)
        assert mounts_key("docker", writable) == mounts_key("docker", dict(writable))
        assert "/home/u/a" not in repr(mounts_key("docker", writable))
