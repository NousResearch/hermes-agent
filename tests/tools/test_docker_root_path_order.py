"""Root-context scripts in the Docker image resolve commands from system directories only.

PID 1, the cont-init scripts, the static s6 services, the main wrapper and root ``docker exec``
all start as root, while ``/opt/data`` (and its ``.local/bin``) belongs to the unprivileged
hermes user. So: the image ``PATH`` lists only root-owned directories; every root script names
an absolute interpreter, pins its own ``PATH`` and calls the drop tools by absolute path; and the
hermes user's ``~/.local/bin`` is handed, right after the venv bin as the image ``PATH`` used to list it,
only to commands that already run as hermes.

The behavioral cases run each script with a directory of planted commands first on the
inherited ``PATH`` and assert that none of them run.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.tools.docker_root_script_harness import (
    HERMES_LOCAL_BIN,
    SYSTEM_PATH,
    calls,
    dropped_command,
    records,
    redirect_root_tools,
    write_fake_getent,
    write_fake_id,
    write_recorders,
)

ROOT = Path(__file__).resolve().parents[2]
DOCKER = ROOT / "docker"
SYSTEM_DIRS = ("/usr/local/sbin", "/usr/local/bin", "/usr/sbin", "/usr/bin", "/sbin", "/bin")
VENV_BIN = "/opt/hermes/.venv/bin"
# A hermes subcommand name no host binary shares (ppp ships a `chat` in /usr/bin).
SUBCOMMAND = "x-hermes-subcommand"

# Every name a root-context script runs, or that with-contenv / the drop could resolve.
PLANTED = (
    "sh", "bash", "dash", "env", "id", "s6-setuidgid", "s6-svscan", "s6-envdir", "with-contenv",
    "sleep", "chown", "chmod", "chgrp", "mkdir", "basename", "dirname", "find", "grep", "stat",
    "cat", "cp", "rm", "touch", "tr", "cut", "head", "od", "sed", "getent", "usermod", "groupmod",
    "groupadd", "python", "python3", "hermes",
)
# Tools the scripts may run for real-world side effects; recorded instead of run.
RECORDED = ("chown", "chmod", "chgrp", "usermod", "groupmod", "groupadd", "s6-setuidgid", "s6-svscan", "sleep")


def _image_path() -> list[str]:
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    values = re.findall(r'^ENV PATH="([^"]+)"', text, flags=re.MULTILINE)
    assert values, "Dockerfile sets no ENV PATH"
    return values[-1].replace("${PATH}", ":".join(SYSTEM_DIRS)).split(":")


def test_image_path_lists_no_data_volume_dir() -> None:
    entries = _image_path()
    assert not [e for e in entries if e == "/opt/data" or e.startswith("/opt/data/")], entries
    assert entries[:2] == ["/opt/hermes/bin", "/opt/hermes/.venv/bin"], entries


def _root_scripts() -> list[Path]:
    out = sorted((DOCKER / "cont-init.d").iterdir())
    for svc in sorted((DOCKER / "s6-rc.d").iterdir()):
        out += [p for p in (svc / "run", svc / "finish") if p.is_file()]
    names = ("stage2-hook.sh", "main-wrapper.sh", "entrypoint-dispatch.sh", "entrypoint.sh",
             "hermes-exec-shim.sh", "tini-shim.sh")
    return out + [DOCKER / n for n in names]


def test_root_scripts_name_an_absolute_interpreter() -> None:
    bad = []
    for p in _root_scripts():
        text = p.read_text(encoding="utf-8")
        words = text.splitlines()[0].removeprefix("#!").split()
        if not words or not words[0].startswith("/"):
            bad.append(f"{p.relative_to(ROOT)}: {text.splitlines()[0]}")
        # with-contenv execs its argument through the container PATH: it must be absolute too.
        bad += [f"{p.relative_to(ROOT)}: with-contenv {arg}"
                for arg in re.findall(r"(?m)(?:^#!|exec\s+)/command/with-contenv\s+(\S+)", text) if not arg.startswith("/")]
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    generated = re.findall(r"printf '#!/command/with-contenv ([^\\\s]+)", dockerfile)
    assert generated, "Dockerfile no longer generates the 01-hermes-setup cont-init"
    bad += [f"Dockerfile 01-hermes-setup: {g}" for g in generated if not g.startswith("/")]
    assert not bad, "\n".join(bad)


def _sh() -> str:
    if not Path("/bin/sh").exists() or shutil.which("sh") is None:
        pytest.skip("sh not available")
    return "/bin/sh"


class _Harness:
    """A planted-command dir for the inherited PATH plus recorders for the redirected tools."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp = tmp_path
        self.planted_log = tmp_path / "planted.log"
        self.log = tmp_path / "calls.log"
        self.planted = write_recorders(tmp_path / "planted", self.planted_log, dict.fromkeys(PLANTED, ""))
        self.fake = write_recorders(tmp_path / "fake", self.log, dict.fromkeys(RECORDED, ""))
        write_fake_id(self.fake)
        self.home = tmp_path / "home"
        self.home.mkdir()
        # The image PATH shape (hermes dirs first) behind a planted dir standing in for a volume dir.
        self.inherited = f"{self.planted}:/opt/hermes/bin:/opt/hermes/.venv/bin:{self.fake}:/usr/bin:/bin"

    def run(self, script: Path, *args: str, rewrite: dict[str, str] | None = None,
            env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        text = redirect_root_tools(script.read_text(encoding="utf-8"), self.fake)
        for old, new in (rewrite or {}).items():
            assert text.count(old) == 1, (script, old)
            text = text.replace(old, new)
        copy = self.tmp / f"{script.parent.name}-{script.name}"
        copy.write_text(text, encoding="utf-8")
        base = {
            "PATH": self.inherited,
            "HOME": str(self.home),
            "HERMES_HOME": str(self.home),
            "XDG_RUNTIME_DIR": str(self.tmp / "xdg"),
            "LANG": "C.UTF-8",
        }
        return subprocess.run([_sh(), str(copy), *args], capture_output=True, text=True,
                              env={**base, **(env or {})}, timeout=60, check=False,
                              stdin=subprocess.DEVNULL, cwd=self.home)

    def planted_runs(self) -> list[list[str]]:
        return records(self.planted_log)

    def drops(self) -> list[tuple[str | None, list[str]]]:
        out = []
        for args in calls(self.log, "s6-setuidgid"):
            assert args[:1] == ["hermes"], args
            out.append(dropped_command(args))
        return out


def _hermes_path(inherited: str) -> str:
    """``inherited`` with ~/.local/bin back where the image PATH used to list it: right after the
    venv bin, or first when the venv bin is absent."""
    entries = inherited.split(":")
    at = entries.index(VENV_BIN) + 1 if VENV_BIN in entries else 0
    return ":".join([*entries[:at], HERMES_LOCAL_BIN, *entries[at:]])


def _assert_hermes_path(child_path: str | None, inherited: str) -> None:
    """The dropped child gets the inherited PATH with ~/.local/bin right after the venv bin."""
    assert child_path is not None, "the dropped child got no PATH of its own"
    assert child_path == _hermes_path(inherited), child_path


def _supervise_tree(tmp_path: Path) -> Path:
    svc_root = tmp_path / "servicedirs"
    sup = svc_root / "dashboard" / "supervise"
    sup.mkdir(parents=True)
    os.mkfifo(sup / "control", 0o600)
    for f in ("lock", "status"):
        (sup / f).write_bytes(b"")
    return svc_root


# (script, args, extra env, {exact text: replacement}, expected dropped argv0 basename or None)
def _cases(tmp_path: Path) -> dict[str, tuple]:
    home = tmp_path / "home"
    return {
        "015-supervise-perms": (DOCKER / "cont-init.d" / "015-supervise-perms", (), {},
                                {"SVC_ROOT=/run/s6-rc/servicedirs": f"SVC_ROOT={_supervise_tree(tmp_path)}"},
                                None),
        "02-reconcile-profiles": (DOCKER / "cont-init.d" / "02-reconcile-profiles", (), {},
                                  {"GATEWAY_SCANDIR=/run/hermes-service": f"GATEWAY_SCANDIR={tmp_path / 'scan'}"},
                                  "python"),
        "dashboard-run": (DOCKER / "s6-rc.d" / "dashboard" / "run", (), {"HERMES_DASHBOARD": "1"},
                          {"\ncd /opt/data\n": f"\ncd {home}\n"}, "hermes"),
        "dashboard-finish": (DOCKER / "s6-rc.d" / "dashboard" / "finish", ("0",), {}, {}, None),
        "main-hermes-run": (DOCKER / "s6-rc.d" / "main-hermes" / "run", (), {}, {}, "sleep"),
        "profile-gateways-run": (DOCKER / "s6-rc.d" / "profile-gateways" / "run", (), {}, {}, "s6-svscan"),
        "main-wrapper-default": (DOCKER / "main-wrapper.sh", (), {}, {"\ncd /opt/data\n": f"\ncd {home}\n"},
                                 "hermes"),
        "main-wrapper-executable": (DOCKER / "main-wrapper.sh", ("sleep", "1"), {},
                                    {"\ncd /opt/data\n": f"\ncd {home}\n"}, "sleep"),
        "main-wrapper-subcommand": (DOCKER / "main-wrapper.sh", (SUBCOMMAND, "-q", "hi"), {},
                                    {"\ncd /opt/data\n": f"\ncd {home}\n"}, "hermes"),
    }


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("case", [
    "015-supervise-perms", "02-reconcile-profiles", "dashboard-run", "dashboard-finish", "main-hermes-run",
    "profile-gateways-run", "main-wrapper-default", "main-wrapper-executable", "main-wrapper-subcommand",
])
def test_root_script_never_runs_a_command_from_the_inherited_path(tmp_path: Path, case: str) -> None:
    h = _Harness(tmp_path)
    script, args, env, rewrite, dropped = _cases(tmp_path)[case]

    proc = h.run(script, *args, rewrite=rewrite, env=env)

    assert h.planted_runs() == [], f"root context ran planted commands: {h.planted_runs()}\n{proc.stderr}"
    # The dashboard finish script reports a disabled dashboard as a permanent failure (125).
    assert proc.returncode == (125 if case == "dashboard-finish" else 0), proc.stderr
    drops = h.drops()
    if dropped is None:
        assert drops == []
        return
    if case == "02-reconcile-profiles":
        # Only the reconciler gets the user's PATH, not the owner-side chmod.
        assert drops.pop(0) == (None, ["/bin/chmod", "0755", str(tmp_path / "scan")])
    assert len(drops) == 1, drops
    child_path, child = drops[0]
    assert Path(child[0]).name == dropped, child
    if case == "main-hermes-run":
        # The no-op main service sleeps, as hermes, by absolute path.
        assert child[0].startswith("/") and child[1:] == ["infinity"], child
        return
    _assert_hermes_path(child_path, h.inherited)


@pytest.mark.platforms("linux")
def test_stage2_hook_never_runs_a_command_from_the_inherited_path(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    # The hook reads the hermes account and the build UID from the system: both point into
    # tmp_path here, so a host with a real hermes account keeps that home untouched.
    write_fake_getent(h.fake, h.home)
    build_uid = tmp_path / "build-uid"
    build_uid.write_text("10000\n", encoding="utf-8")
    remap_record = h.home / ".hermes-uid-remap"
    remap_record.write_text("4242\n", encoding="utf-8")

    proc = h.run(DOCKER / "stage2-hook.sh", env={"HERMES_UID": "4242", "HERMES_GID": "4242"},
                 rewrite={"cat /etc/hermes/build-uid": f"cat {build_uid}",
                          "mktemp -d /tmp/hermes-uid-remap.XXXXXX": f"mktemp -d {tmp_path}/uid-remap.XXXXXX"})

    assert h.planted_runs() == [], f"root context ran planted commands: {h.planted_runs()}\n{proc.stderr}"
    assert proc.returncode == 0, proc.stderr
    # The fake id still reports the build UID, so the hook drops the re-own record of the home
    # the stubbed account names.
    assert not remap_record.exists(), "the hook did not read the hermes home through the stub"
    assert "[stage2] Setup complete" in proc.stdout, proc.stdout
    assert calls(h.log, "usermod") and calls(h.log, "groupmod"), "the UID/GID remap did not run"
    drops = h.drops()
    assert drops, "stage2 ran nothing as hermes"
    for child_path, _child in drops:
        _assert_hermes_path(child_path, h.inherited)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("uid", ["0", "10000"])
def test_exec_shim_decides_and_drops_without_the_inherited_path(tmp_path: Path, uid: str) -> None:
    h = _Harness(tmp_path)
    real = write_recorders(tmp_path / "venv", h.log, {"hermes": ""}) / "hermes"

    proc = h.run(DOCKER / "hermes-exec-shim.sh", "--version", env={"FAKE_UID": uid},
                 rewrite={"REAL=/opt/hermes/.venv/bin/hermes": f"REAL={real}"})

    assert h.planted_runs() == [], f"the shim ran planted commands: {h.planted_runs()}\n{proc.stderr}"
    assert proc.returncode == 0, proc.stderr
    inherited = h.inherited
    if uid == "0":
        (child_path, child), = h.drops()
        assert child == [str(real), "--version"]
        _assert_hermes_path(child_path, inherited)
    else:
        assert h.drops() == []
        assert calls(h.log, "hermes") == [["--version"]]


# Arguments a shell would split, glob, expand or drop if any hop lost the quoting.
TRICKY_ARGS = ("", "a b", "it's", "$HOME", "*", "--flag=x y", " lead", "tab\there", "line\nbreak")


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("first", [SUBCOMMAND, "sleep"])
def test_main_wrapper_hands_the_dropped_child_its_argv_unchanged(tmp_path: Path, first: str) -> None:
    h = _Harness(tmp_path)
    (h.home / "glob-bait").write_text("", encoding="utf-8")

    proc = h.run(DOCKER / "main-wrapper.sh", first, *TRICKY_ARGS,
                 rewrite={"\ncd /opt/data\n": f"\ncd {h.home}\n"})

    assert proc.returncode == 0, proc.stderr
    (child_path, child), = h.drops()
    # A subcommand runs through hermes; an executable on the PATH runs directly.
    expected = ["hermes", first, *TRICKY_ARGS] if first == SUBCOMMAND else [first, *TRICKY_ARGS]
    assert child == expected
    _assert_hermes_path(child_path, h.inherited)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("uid", ["0", "10000"])
def test_exec_shim_hands_hermes_its_argv_unchanged(tmp_path: Path, uid: str) -> None:
    h = _Harness(tmp_path)
    real = write_recorders(tmp_path / "venv", h.log, {"hermes": ""}) / "hermes"
    (h.home / "glob-bait").write_text("", encoding="utf-8")

    proc = h.run(DOCKER / "hermes-exec-shim.sh", *TRICKY_ARGS, env={"FAKE_UID": uid},
                 rewrite={"REAL=/opt/hermes/.venv/bin/hermes": f"REAL={real}"})

    assert proc.returncode == 0, proc.stderr
    if uid == "0":
        (_child_path, child), = h.drops()
        assert child == [str(real), *TRICKY_ARGS]
    else:
        assert h.drops() == []
        assert calls(h.log, "hermes") == [list(TRICKY_ARGS)]


def _login_path(tmp_path: Path, uid: str) -> list[str]:
    h = _Harness(tmp_path)
    text = redirect_root_tools((DOCKER / "profile-hermes-path.sh").read_text(encoding="utf-8"), h.fake)
    profile = tmp_path / "hermes.sh"
    profile.write_text(text, encoding="utf-8")
    login_path = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
    proc = subprocess.run(
        [_sh(), "-c", f'PATH="{h.planted}:{login_path}"; . "{profile}"; printf "%s" "$PATH"'],
        capture_output=True, text=True, env={"FAKE_UID": uid, "PATH": "/usr/bin:/bin"},
        timeout=30, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert h.planted_runs() == [], h.planted_runs()
    return proc.stdout.split(":")


@pytest.mark.platforms("posix")
def test_login_profile_keeps_the_hermes_local_bin_away_from_root(tmp_path: Path) -> None:
    entries = _login_path(tmp_path, "0")
    assert entries[:2] == ["/opt/hermes/bin", "/opt/hermes/.venv/bin"], entries
    assert HERMES_LOCAL_BIN not in entries, entries


@pytest.mark.platforms("posix")
def test_login_profile_puts_the_hermes_local_bin_after_the_venv_bin_for_hermes(tmp_path: Path) -> None:
    entries = _login_path(tmp_path, "10000")
    assert entries[:3] == ["/opt/hermes/bin", VENV_BIN, HERMES_LOCAL_BIN], entries
    assert entries.count(HERMES_LOCAL_BIN) == 1, entries


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("uid", ["0", "10000"])
@pytest.mark.parametrize("image_dirs", ["/opt/hermes/bin:/opt/hermes/.venv/bin:", ""])
def test_supervised_gateway_gets_the_hermes_local_bin_after_the_venv_bin(
        tmp_path: Path, image_dirs: str, uid: str) -> None:
    """with-contenv restores the image PATH (no data-volume dir); the run script decides and drops
    with absolute tools, and the gateway, which runs as hermes, finds ~/.local/bin tools ahead of
    the system dirs, as before."""
    from hermes_cli.service_manager import S6ServiceManager

    h = _Harness(tmp_path)
    # Stands in for the hermes user's ~/.local/bin: its id / s6-setuidgid must never run.
    local_bin = write_recorders(tmp_path / "local-bin", h.planted_log, {"id": "0", "s6-setuidgid": ""})
    image_bin = tmp_path / "image-bin"
    image_bin.mkdir()
    gateway_log = tmp_path / "gateway.log"
    gateway = image_bin / "hermes"
    gateway.write_text(f'#!/bin/sh\nprintf "%s\\n" "$PATH" "$*" > "{gateway_log}"\n', encoding="utf-8")
    gateway.chmod(0o755)
    text = S6ServiceManager._render_run_script("default", {})
    assert text.count("\ncd /opt/data\n") == 1
    text = redirect_root_tools(text.replace("\ncd /opt/data\n", "\n"), h.fake).replace(HERMES_LOCAL_BIN, str(local_bin))
    script = tmp_path / "gateway-run"
    script.write_text(text, encoding="utf-8")
    image_path = f"{image_dirs}{image_bin}:{SYSTEM_PATH}"
    expected_path = _hermes_path(image_path).replace(HERMES_LOCAL_BIN, str(local_bin))

    proc = subprocess.run([_sh(), str(script)], capture_output=True, text=True, timeout=30, check=False,
                          cwd=h.home, env={"PATH": image_path, "FAKE_UID": uid, "HOME": str(h.home)})

    assert proc.returncode == 0, proc.stderr
    assert h.planted_runs() == [], h.planted_runs()
    if uid == "0":
        (child_path, child), = h.drops()
        assert child == ["hermes", "gateway", "run", "--replace"], child
        assert child_path == expected_path, child_path
    else:
        assert h.drops() == []
        assert gateway_log.read_text(encoding="utf-8") == f"{expected_path}\ngateway run --replace\n"


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("uid", ["0", "10000"])
def test_supervised_gateway_runs_the_hermes_from_a_path_override(tmp_path: Path, uid: str) -> None:
    """A PATH passed to register_profile_gateway is the gateway's PATH, as given: its hermes runs,
    while the user check and the drop still use the absolute tools."""
    from hermes_cli.service_manager import S6ServiceManager

    h = _Harness(tmp_path)
    _forwarding_drop(h.fake)
    override_log = tmp_path / "override.log"
    override_bin = write_recorders(tmp_path / "override-bin", h.planted_log, {"id": "0", "s6-setuidgid": ""})
    (override_bin / "hermes").write_text(
        f'#!/bin/sh\nprintf "%s\\n" "$PATH" "$*" > "{override_log}"\n', encoding="utf-8")
    (override_bin / "hermes").chmod(0o755)
    image_bin = write_recorders(tmp_path / "image-bin", h.planted_log, {"hermes": ""})
    override = f"{override_bin}:{SYSTEM_PATH}"
    text = S6ServiceManager._render_run_script("default", {"PATH": override})
    assert text.count("\ncd /opt/data\n") == 1
    text = redirect_root_tools(text.replace("\ncd /opt/data\n", "\n"), h.fake)
    script = tmp_path / "gateway-run"
    script.write_text(text, encoding="utf-8")

    proc = subprocess.run([_sh(), str(script)], capture_output=True, text=True, timeout=30, check=False,
                          cwd=h.home, env={"PATH": f"{image_bin}:{SYSTEM_PATH}", "FAKE_UID": uid,
                                           "HOME": str(h.home)})

    assert proc.returncode == 0, proc.stderr
    assert h.planted_runs() == [], h.planted_runs()
    assert override_log.read_text(encoding="utf-8") == f"{override}\ngateway run --replace\n"


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("uid", ["0", "10000"])
def test_supervised_gateway_path_override_survives_the_image_shim(tmp_path: Path, uid: str) -> None:
    """An override whose ``hermes`` is the image shim still reaches the real binary as given."""
    from hermes_cli.service_manager import S6ServiceManager

    h = _Harness(tmp_path)
    drop = h.fake / "s6-setuidgid"  # the real drop leaves the child running as hermes
    drop.write_text('#!/bin/sh\n[ "$1" = hermes ] || exit 99\nshift\nexport FAKE_UID=10000\nexec "$@"\n',
                    encoding="utf-8")
    log = tmp_path / "real.log"
    real = tmp_path / "venv-hermes"
    real.write_text(f'#!/bin/sh\nprintf "%s\\n" "$PATH" > "{log}"\n', encoding="utf-8")
    real.chmod(0o755)
    image_bin = tmp_path / "image-bin"
    image_bin.mkdir()
    shim = redirect_root_tools((DOCKER / "hermes-exec-shim.sh").read_text(encoding="utf-8"), h.fake)
    (image_bin / "hermes").write_text(shim.replace("REAL=/opt/hermes/.venv/bin/hermes", f"REAL={real}"),
                                      encoding="utf-8")
    (image_bin / "hermes").chmod(0o755)
    override = f"{image_bin}:{SYSTEM_PATH}"
    text = S6ServiceManager._render_run_script("default", {"PATH": override})
    script = tmp_path / "gateway-run"
    script.write_text(redirect_root_tools(text.replace("\ncd /opt/data\n", "\n"), h.fake), encoding="utf-8")

    proc = subprocess.run([_sh(), str(script)], capture_output=True, text=True, timeout=30, check=False,
                          cwd=h.home, env={"PATH": f"{h.fake}:{SYSTEM_PATH}", "FAKE_UID": uid, "HOME": str(h.home)})

    assert proc.returncode == 0, proc.stderr
    assert log.read_text(encoding="utf-8") == f"{override}\n"


@pytest.mark.platforms("posix")
def test_main_wrapper_puts_the_hermes_local_bin_first_without_a_venv_bin(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    inherited = f"{h.planted}:{h.fake}:/usr/bin:/bin"

    proc = h.run(DOCKER / "main-wrapper.sh", rewrite={"\ncd /opt/data\n": f"\ncd {h.home}\n"},
                 env={"PATH": inherited})

    assert proc.returncode == 0, proc.stderr
    (child_path, _child), = h.drops()
    assert child_path == f"{HERMES_LOCAL_BIN}:{inherited}", child_path


def _forwarding_drop(bindir: Path) -> None:
    """``s6-setuidgid`` that checks the user and runs the rest of its argv, as the real one does
    after the drop."""
    drop = bindir / "s6-setuidgid"
    drop.write_text('#!/bin/sh\n[ "$1" = hermes ] || exit 99\nshift\nexec "$@"\n', encoding="utf-8")
    drop.chmod(0o755)


# A command path with "=" in it; the child's environment must not reach stdout in its place.
EQUALS_CMD = "cmd=marker"
ENV_SENTINEL = ("ROOT_PATH_ORDER_SENTINEL", "inert-value")


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("uid", ["0", "10000"])
def test_main_wrapper_runs_a_command_whose_path_contains_an_equals_sign(tmp_path: Path, uid: str) -> None:
    h = _Harness(tmp_path)
    _forwarding_drop(h.fake)
    cmd = write_recorders(tmp_path / "cmds", h.log, {EQUALS_CMD: "CMD_RAN"}) / EQUALS_CMD

    proc = h.run(DOCKER / "main-wrapper.sh", str(cmd), "a b", rewrite={"\ncd /opt/data\n": f"\ncd {h.home}\n"},
                 env={"FAKE_UID": uid, ENV_SENTINEL[0]: ENV_SENTINEL[1]})

    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == "CMD_RAN\n", proc.stdout
    assert calls(h.log, EQUALS_CMD) == [["a b"]]


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("uid", ["0", "10000"])
def test_stage2_drop_helpers_run_a_command_whose_path_contains_an_equals_sign(tmp_path: Path, uid: str) -> None:
    h = _Harness(tmp_path)
    _forwarding_drop(h.fake)
    cmd = write_recorders(tmp_path / "cmds", h.log, {EQUALS_CMD: "CMD_RAN"}) / EQUALS_CMD
    text = redirect_root_tools((DOCKER / "stage2-hook.sh").read_text(encoding="utf-8"), h.fake)
    helpers_end = text.index("\n", text.index("\nas_hermes() ") + 1)
    script = tmp_path / "helpers.sh"
    script.write_text(f'{text[:helpers_end]}\nas_hermes "$1" one\ndrop_to_hermes "$1" two\n', encoding="utf-8")

    proc = subprocess.run([_sh(), str(script), str(cmd)], capture_output=True, text=True, timeout=30, check=False,
                          env={"PATH": h.inherited, "FAKE_UID": uid, ENV_SENTINEL[0]: ENV_SENTINEL[1]})

    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == "CMD_RAN\nCMD_RAN\n", proc.stdout
    assert calls(h.log, EQUALS_CMD) == [["one"], ["two"]]


@pytest.mark.platforms("posix")
def test_main_wrapper_runs_a_cmd_only_the_hermes_path_lists_directly(tmp_path: Path) -> None:
    """A CMD named only on the image or hermes dirs (``python3``, a profile alias) is looked up on
    the PATH it runs with, not the pinned root PATH, so it is not re-routed as a hermes subcommand."""
    h = _Harness(tmp_path)
    image_bin = write_recorders(tmp_path / "image-bin", tmp_path / "image.log", {"x-image-tool": ""})
    inherited = f"{image_bin}:{h.inherited}"

    proc = h.run(DOCKER / "main-wrapper.sh", "x-image-tool", "a",
                 rewrite={"\ncd /opt/data\n": f"\ncd {h.home}\n"}, env={"PATH": inherited})

    assert proc.returncode == 0, proc.stderr
    (child_path, child), = h.drops()
    assert child == ["x-image-tool", "a"], child
    _assert_hermes_path(child_path, inherited)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("case", ["main-wrapper", "dashboard-run", "exec-shim"])
def test_non_root_start_hands_hermes_the_hermes_path(tmp_path: Path, case: str) -> None:
    """Under the supported ``--user 10000`` start nothing drops, and the pinned root PATH lists no
    hermes dir: the script itself must hand its command the hermes PATH."""
    h = _Harness(tmp_path)
    log = tmp_path / "hermes.log"
    image_bin = tmp_path / "image-bin"
    image_bin.mkdir()
    real = image_bin / "hermes"
    real.write_text(f'#!/bin/sh\nprintf "%s\\n" "$PATH" "$*" > "{log}"\n', encoding="utf-8")
    real.chmod(0o755)
    inherited = f"{image_bin}:{VENV_BIN}:{h.fake}:/usr/bin:/bin"
    home = {"\ncd /opt/data\n": f"\ncd {h.home}\n"}
    script, args, env, rewrite, argv = {
        "main-wrapper": (DOCKER / "main-wrapper.sh", (), {}, home, ""),
        "dashboard-run": (DOCKER / "s6-rc.d" / "dashboard" / "run", (), {"HERMES_DASHBOARD": "1"}, home,
                          "dashboard --host 0.0.0.0 --port 9119 --no-open --external-supervisor"),
        "exec-shim": (DOCKER / "hermes-exec-shim.sh", ("--version",), {},
                      {"REAL=/opt/hermes/.venv/bin/hermes": f"REAL={real}"}, "--version"),
    }[case]

    proc = h.run(script, *args, rewrite=rewrite, env={**env, "PATH": inherited, "FAKE_UID": "10000"})

    assert proc.returncode == 0, proc.stderr
    assert h.drops() == []
    assert log.read_text(encoding="utf-8") == f"{_hermes_path(inherited)}\n{argv}\n"
