"""One home, one cold policy read and the raw marker writer."""

from dataclasses import dataclass, field

from hermes_upgrade.lib.writers import config
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.scoped_write import stage

KEY = "_default_plugins_installed"
CONFIG = "config.yaml"
UNREADABLE = "config.yaml: cannot be read as settings; the release keeps this home owed. Left as it is."
MANAGED = "The administrator's config.yaml cannot be read as settings; default plugins not recorded."
BUNDLE = "No verified bundled plugin inventory for this selection; default plugins not recorded."
VETO = "The lazy-install switch may be set for the update process; default plugins not recorded."


@dataclass
class Memory:
    raw: bytes | None = None
    settings: dict | None = None  # None: policy denies or is unknown
    env: dict = field(default_factory=dict)
    error: str | None = None  # an owed home: reported, nothing recorded


State = PassState[Memory]


# Copied from hermes-agent v1.0.2 hermes_constants.py:1120-1154; changes: inject Machine and HomeView.
# v1.0.2 hermes_platform/host/runtime.py:60-79; config_backend.py:196-210.
def secure(state: State) -> bool:
    machine, home = state.machine, state.home
    env = machine.hermes_env
    marker = (env("HERMES_MANAGED") or "").strip().lower() or None
    if marker is None and home.exists(".managed"):
        try:
            marker = home.read_bytes(".managed").decode(errors="replace").strip().lower()
        except OSError:
            marker = ""
    if marker not in (None, "brew", "homebrew", "false", "0", "no", "off"):
        return False
    if any(env(k) for k in ("HERMES_CONTAINER", "HERMES_SKIP_CHMOD", "KUBERNETES_SERVICE_HOST")):
        return False
    if any(machine.host_file(k) is not None for k in ("docker-marker", "podman-marker")):
        return False
    group = machine.host_file("init-cgroup") or b""
    if any(k in group for k in (b"docker", b"podman", b"/lxc/", b"kubepods", b"containerd", b"crio")):
        return False
    mounts = machine.host_file("self-mountinfo") or b""
    return not any(
        len(parts := line.split()) >= 5
        and parts[4] == b"/"
        and any(k in line for k in (b"kubepods", b"containerd", b"crio"))
        for line in mounts.splitlines()
    )


# Copied from hermes-agent v1.0.2 hermes_cli/default_plugins.py:148-163; changes: writer images and overlay.
# A failed write is scoped to this home and phase, as `_install_phase` catches it per home
# (default_plugins.py:442-455): only this write's stage is dropped; the image staged before it (the
# previous phase's, or an earlier pass's) is put back by passes/scoped_write.py, and the failure is
# reported (SK03).
def record(work: dict, state: State, marker: list[str], first: dict) -> bool:
    memory, machine = state.extra, state.machine
    if memory.raw is None:
        image = config.save(
            state.target,
            {KEY: marker, **first},
            raw=True,
            platform=machine.platform,
            secure=secure(state),
            umask=machine.umask,
        )
    else:
        image = config.update(
            state.target,
            memory.raw,
            KEY,
            marker,
            platform=machine.platform,
            old=state.home.info(state.key).mode,
            secure=secure(state),
        )
    if (exc := stage(state.home, state.key, image.data, image.mode)) is not None:
        state.hold(
            "plugin-defaults",
            f"{CONFIG}: cannot be written ({type(exc).__name__}); default plugins not yet recorded "
            "are left for Hermes to record.",
        )
        return False
    memory.raw = image.data
    work[KEY] = marker
    return True
