"""Discovery must recognize the Linux installer's commands only for the owning install."""

import json
import os
import subprocess
import time

import pytest


def _properties(home, argv):
    from hermes_cli.gateway_runtime_service_identity import SYSTEMD_IDENTITY_PROPERTIES

    props = dict.fromkeys(SYSTEMD_IDENTITY_PROPERTIES, "")
    props.update(
        LoadState="loaded", ActiveState="inactive", User=str(os.getuid()), DynamicUser="no",  # windows-footgun: ok — Linux-only tests
        Environment=f'"HERMES_HOME={home}"',
        ExecStart=f"{{ path={argv[0]} ; argv[]={' '.join(argv)} ; ignore_errors=no ; }}",
    )
    return props


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("case,expected", [
    ("user", "user"), ("system", "system"), ("linked", "system"), ("both", "service_scope_conflict"),
    ("neither", None), ("wrong_profile", "profile_mismatch"), ("wrong_account", "service_account_mismatch"),
    ("expired", "deadline"), ("timeout", "deadline"),
    *((case, "service_identity_unverified") for case in (
        "duplicate", "missing", "exit", "bad_json", "bad_type", "multiple", "ignore_errors", "bad_arg",
        "split", "stale", "executable", "python", "checkout", "pin", "code", "extra", "verb",
    )),
])
def test_inline_bootstrap_needs_matching_home_and_loaded_arguments(tmp_path, monkeypatch, case, expected):
    from hermes_cli import _launchers, gateway, gateway_runtime_service as service, service_manager

    root = tmp_path / "checkout"
    home = tmp_path / "own home/.hermes/profiles/qa"
    foreign = tmp_path / "other/.hermes/profiles/qa"
    if case == "linked":
        real = tmp_path / "real/.hermes/profiles/qa"
        real.mkdir(parents=True)
        home.parent.mkdir(parents=True)
        home.symlink_to(real, target_is_directory=True)
    monkeypatch.setattr(gateway, "PROJECT_ROOT", root)
    monkeypatch.setattr(_launchers, "resolve_store_python", lambda root: None)
    monkeypatch.setattr(service_manager, "_s6_running", lambda: False)
    monkeypatch.setattr(service, "_exists", lambda path: True)
    monkeypatch.setattr(gateway, "_systemctl_cmd", lambda system: ["systemctl", "--system" if system else "--user"])
    argv = _launchers.installation_command(
        tmp_path / "other" if case == "checkout" else root,
        ["--profile", "peer" if case == "wrong_profile" else "qa", "gateway", "stop" if case == "verb" else "run"],
        python=str(tmp_path / "python3") if case == "python" else gateway.get_python_path(),
        home=foreign if case == "pin" else home,
    )
    if case == "code":
        argv[3] += "; pass"
    if case == "extra":
        argv.append("--unexpected")
    deadline = time.monotonic() + 10

    def run(cmd, budget):
        assert budget == deadline
        scope = "user" if "--user" in cmd else "system"
        owns = case == "both" or (case != "neither" and scope == ("system" if case in ("system", "linked") else "user"))
        if "show" in cmd:
            props = _properties(home if owns else foreign, argv)
            if case == "wrong_account":
                props["User"] = str(os.getuid() + 1)  # windows-footgun: ok — Linux-only test
            text = "\n".join(f"{k}={v}" for k, v in props.items())
            if case == "duplicate" and owns:
                text = "ExecStart={ path=/bin/echo ; argv[]=/bin/echo extra ; ignore_errors=no ; }\n" + text
            return subprocess.CompletedProcess(cmd, 0, text, "")
        if "show-environment" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "", "")
        assert cmd[0] == "busctl" and cmd[-1] == "ExecStart"
        assert "/org/freedesktop/systemd1/unit/hermes_2dgateway_2dqa_2eservice" in cmd
        assert owns and case != "wrong_account"  # Skip unrelated services before any extra query.
        if case == "missing":
            raise FileNotFoundError("busctl")
        if case == "expired":
            raise TimeoutError
        if case == "timeout":
            raise subprocess.TimeoutExpired(cmd, 1)
        bound = argv.copy()
        if case == "split":
            bound[3:4] = bound[3].split(" ", 1)
            assert _properties(home, bound) == _properties(home, argv)
        if case == "stale":
            bound.append("--quiet")
        if case == "bad_arg":
            bound[3] = None
        record = ["/bin/other" if case == "executable" else argv[0], bound, case == "ignore_errors", *([0] * 7)]
        reply = {"type": "x" if case == "bad_type" else "a(sasbttttuii)",
                 "data": [record] * (2 if case == "multiple" else 1)}
        return subprocess.CompletedProcess(cmd, int(case == "exit"), "{" if case == "bad_json" else json.dumps(reply), "")

    monkeypatch.setattr(service, "_run", run)
    try:
        result = service.discover_existing_gateway_service(home, deadline=deadline)
    except service.RuntimeStartError as exc:
        actual = exc.reason
    except TimeoutError:
        actual = "deadline"
    else:
        actual = None if result is None else ("user" if "--user" in result.start_argv else "system")
    assert actual == expected


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("directory", [".hermes/bin", "libexec"])
def test_managed_gateway_uses_own_published_launcher(tmp_path, monkeypatch, directory):
    from hermes_cli import gateway
    from hermes_cli.gateway_runtime_service_identity import Unverified, verify_systemd

    root = tmp_path / "checkout"
    home = tmp_path / ".hermes"
    monkeypatch.setattr(gateway, "PROJECT_ROOT", root)
    foreign = tmp_path / "other" / directory / "hermes"
    foreign.parent.mkdir(parents=True)
    foreign.touch()
    local = root / directory / "hermes"
    if directory == ".hermes/bin":
        # PM can publish the bin directory through a link. The final file must be its own.
        target = tmp_path / "published"
        target.mkdir()
        local.parent.parent.mkdir(parents=True)
        local.parent.symlink_to(target, target_is_directory=True)
    else:
        local.parent.mkdir(parents=True)

    def verify(executable, *arguments):
        argv = [str(executable), *(arguments or ("gateway", "run"))]
        verify_systemd(_properties(home, [str(executable), "gateway", "run"]), "", home,
                       system=False, read_exec_argv=lambda: argv)

    with pytest.raises(Unverified):
        verify(foreign)
    with pytest.raises(Unverified):
        verify(local)
    local.touch()
    verify(local)
    for arguments in (("gateway run",), ("gateway", "stop")):
        with pytest.raises(Unverified):
            verify(local, *arguments)
    with pytest.raises(Unverified):
        verify_systemd(_properties(home, [str(local), "gateway", "run"]), "", home, system=False)
    with pytest.raises(Unverified):
        verify(tmp_path / "other/bin/hermes")
    local.unlink()
    local.symlink_to(foreign)
    with pytest.raises(Unverified):
        verify(local)


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("directory", [".hermes/bin", "libexec"])
def test_reject_redirected_launcher_directory(tmp_path, monkeypatch, directory):
    from hermes_cli import gateway
    from hermes_cli.gateway_runtime_service_identity import Unverified, verify_systemd

    root = tmp_path / "checkout"
    home = tmp_path / ".hermes"
    monkeypatch.setattr(gateway, "PROJECT_ROOT", root)
    foreign = tmp_path / "other" / directory / "hermes"
    foreign.parent.mkdir(parents=True)
    foreign.touch()
    local = root / directory / "hermes"
    local.parent.parent.mkdir(parents=True)
    local.parent.symlink_to(foreign.parent, target_is_directory=True)
    argv = [str(local), "gateway", "run"]
    with pytest.raises(Unverified):
        verify_systemd(_properties(home, argv), "", home, system=False, read_exec_argv=lambda: argv)


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("case,accepted", [
    ("own", True), ("libexec", True), ("publication", True),
    ("other_checkout", False), ("linked_file", False), ("other_publication", False),
])
def test_launcher_path_can_reach_the_checkout_through_a_link(tmp_path, monkeypatch, case, accepted):
    """The system installer keeps the account's spelling of its home, and ``/home`` can link to ``/var/home``."""
    from hermes_cli import _launchers, gateway
    from hermes_cli.gateway_runtime_service_identity import Unverified, verify_systemd

    real, spelled = tmp_path / "var/home", tmp_path / "home"
    foreign = real / "other/.hermes/bin/hermes"
    foreign.parent.mkdir(parents=True)
    foreign.touch()
    spelled.symlink_to(real, target_is_directory=True)
    monkeypatch.setattr(gateway, "PROJECT_ROOT", real / "checkout")
    monkeypatch.setattr(_launchers, "resolve_store_python", lambda root: tmp_path / "python3")
    argv = _launchers.installation_command(
        spelled / ("other" if case == "other_checkout" else "checkout"), ["gateway", "run"])
    if case == "libexec":  # the Docker image's directory
        argv[0] = str(spelled / "checkout/libexec/hermes")
    launcher = real / argv[0].removeprefix(f"{spelled}/")
    if case in ("publication", "other_publication"):
        # Links to the published directory can have a link above them too.
        published = spelled / "published"
        if case == "publication":
            published.mkdir()
            (published / "hermes").touch()
        else:
            (tmp_path / "alias").symlink_to(foreign.parents[1], target_is_directory=True)
            published = tmp_path / "alias/bin"
        launcher.parent.parent.mkdir(parents=True)
        launcher.parent.symlink_to(published, target_is_directory=True)
    elif case != "other_checkout":
        launcher.parent.mkdir(parents=True)
        launcher.symlink_to(foreign) if case == "linked_file" else launcher.touch()

    def verify():
        home = tmp_path / ".hermes"
        verify_systemd(_properties(home, argv), "", home, system=False, read_exec_argv=lambda: argv)

    if accepted:
        verify()
    else:
        with pytest.raises(Unverified):
            verify()


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("case", ["case", "exe", "file_link", "dir_link", "other_publication"])
def test_managed_names_cannot_fall_back_to_legacy_matching(tmp_path, monkeypatch, case):
    from hermes_cli import gateway
    from hermes_cli.gateway_runtime_service_identity import Unverified, verify_systemd

    root = tmp_path / "checkout"
    home = tmp_path / ".hermes"
    monkeypatch.setattr(gateway, "PROJECT_ROOT", root)
    foreign = tmp_path / "other/.hermes/bin"
    foreign.parent.mkdir(parents=True)
    if case == "other_publication":
        output = tmp_path / "published"
        output.mkdir()
        foreign.symlink_to(output, target_is_directory=True)
    else:
        foreign.mkdir()
    command = foreign / {"case": "Hermes", "exe": "hermes.exe"}.get(case, "hermes")
    command.touch()
    if case == "file_link":
        alias = tmp_path / "hermes"
        alias.symlink_to(command)
        command = alias
    elif case in ("dir_link", "other_publication"):
        alias = root / (".hermes/bin" if case == "other_publication" else "bin")
        alias.parent.mkdir(parents=True)
        alias.symlink_to(foreign, target_is_directory=True)
        command = alias / "hermes"
    argv = [str(command), "gateway", "run"]
    with pytest.raises(Unverified):
        verify_systemd(_properties(home, argv), "", home, system=False, read_exec_argv=lambda: argv)


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("bus", ["no_busctl", "no_json_option"])
@pytest.mark.parametrize("command,expected", [
    ("own", "user"), ("foreign", "service_identity_unverified"), ("stop", "service_identity_unverified"),
    ("inline", "service_identity_unverified"),
])
def test_managed_launcher_does_not_depend_on_busctl_json(tmp_path, monkeypatch, bus, command, expected):
    """systemd before 240 has no ``busctl --json``. An installed gateway there must still start."""
    from hermes_cli import _launchers, gateway, gateway_runtime_service as service, service_manager

    root, home = tmp_path / "checkout", tmp_path / ".hermes"
    for owner in (root, tmp_path / "other"):
        (owner / ".hermes/bin").mkdir(parents=True)
        (owner / ".hermes/bin/hermes").touch()
    monkeypatch.setattr(gateway, "PROJECT_ROOT", root)
    monkeypatch.setattr(service_manager, "_s6_running", lambda: False)
    monkeypatch.setattr(service, "_exists", lambda path: True)
    monkeypatch.setattr(gateway, "_systemctl_cmd", lambda system: ["systemctl", "--system" if system else "--user"])
    if command == "inline":
        argv = _launchers.runtime_command(root, python=gateway.get_python_path(), home=home) + ["gateway", "run"]
    else:
        owner = tmp_path / "other" if command == "foreign" else root
        argv = [str(owner / ".hermes/bin/hermes"), "gateway", "stop" if command == "stop" else "run"]

    def run(cmd, budget):
        if "show" in cmd:
            props = _properties(home if "--user" in cmd else tmp_path / "elsewhere/.hermes", argv)
            return subprocess.CompletedProcess(cmd, 0, "\n".join(f"{k}={v}" for k, v in props.items()), "")
        if "show-environment" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if bus == "no_busctl":
            raise FileNotFoundError("busctl")
        return subprocess.CompletedProcess(cmd, 1, "", "busctl: unrecognized option '--json=short'")

    monkeypatch.setattr(service, "_run", run)
    try:
        result = service.discover_existing_gateway_service(home, deadline=time.monotonic() + 10)
    except service.RuntimeStartError as exc:
        actual = exc.reason
    else:
        actual = "user" if result and "--user" in result.start_argv else result
    assert actual == expected


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("recorded,accepted", [("env/python3", True), ("env/python", True), ("peer/python3", False)])
def test_interpreter_names_match_only_within_one_environment(tmp_path, monkeypatch, recorded, accepted):
    from hermes_cli import _launchers, gateway
    from hermes_cli.gateway_runtime_service_identity import Unverified, verify_systemd

    base = tmp_path / "base-python"
    base.touch()
    for name in ("env/python", "env/python3", "peer/python3"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).symlink_to(base)
    home = tmp_path / ".hermes"
    monkeypatch.setattr(gateway, "PROJECT_ROOT", tmp_path / "checkout")
    monkeypatch.setattr(gateway, "get_python_path", lambda: str(tmp_path / "env/python"))
    argv = _launchers.runtime_command(
        tmp_path / "checkout", python=str(tmp_path / recorded), home=home) + ["gateway", "run"]

    def verify():
        verify_systemd(_properties(home, argv), "", home, system=False, read_exec_argv=lambda: argv)

    if accepted:
        verify()
    else:
        with pytest.raises(Unverified):
            verify()
