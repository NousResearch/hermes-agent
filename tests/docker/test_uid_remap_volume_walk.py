"""A remapped UID (PUID / HERMES_UID) must not cost a walk of the whole data volume on every boot.

The image's passwd always starts hermes at UID 10000, so every container start with PUID set remaps
it. ``usermod -u`` re-owned every file under the hermes passwd home, which is /opt/data, each time:
on a big volume that walk was the whole startup (~35 min on a TrueNAS ixVolume). The old UID's
files are now re-owned until a walk to the new UID completes, which the volume records explicitly;
the data root's own owner is never taken as proof the walk ran.
"""
from __future__ import annotations

import subprocess
import uuid
from collections.abc import Iterator

import pytest

_REMAP = ("PUID=1000", "PGID=1000")
_OWNERS = ("stat -c '%n %u' /opt/data /opt/data/config.yaml /opt/data/projects/notes.txt "
           "/opt/data/projects/host.txt; getent passwd hermes | cut -d: -f6")


@pytest.fixture
def volume() -> Iterator[str]:
    name = f"hermes-test-uid-walk-{uuid.uuid4().hex[:10]}"
    yield name
    # A timed-out `docker run` leaves its container running with the volume mounted: remove those first.
    users = subprocess.run(["docker", "ps", "-aq", "--filter", f"volume={name}"],
                           capture_output=True, text=True, timeout=30, check=False).stdout.split()
    if users:
        subprocess.run(["docker", "rm", "-f", "-v", *users], capture_output=True, timeout=60, check=False)
    subprocess.run(["docker", "volume", "rm", "-f", name], capture_output=True, timeout=60, check=False)


def _run(image: str, volume: str, *args: str, env: tuple[str, ...] = (), root_shell: bool = False) -> list[str]:
    """One container start over *volume*; the CMD runs once cont-init (the UID remap) is done.
    Returns the CMD's output lines (the boot's own ``[stage2]`` lines share stdout and come first)."""
    cmd = ["docker", "run", "--rm", "-v", f"{volume}:/opt/data"]
    for item in env:
        cmd += ["-e", item]
    if root_shell:  # plant fixtures as root, outside the boot path
        cmd += ["--entrypoint", "sh"]
    r = subprocess.run([*cmd, image, *args], capture_output=True, text=True, timeout=300, check=False)
    assert r.returncode == 0, f"{r.stdout[-2000:]}\n{r.stderr[-2000:]}"
    return [line for line in r.stdout.splitlines() if not line.startswith("[")]


def _plant(image: str, volume: str, path: str, uid: int, root_uid: int | None = None) -> None:
    """A file owned by *uid* (mode 0600, as a restored backup keeps it); *root_uid* re-owns the data root."""
    root = f" && chown {root_uid} /opt/data" if root_uid is not None else ""
    _run(image, volume, "-c", f"mkdir -p /opt/data/projects && echo x > {path} && chmod 600 {path} && chown {uid} {path}{root}",
         root_shell=True)


def _writable(image: str, volume: str, path: str) -> list[str]:
    """The runtime user's view of *path*: its owner, and whether it can append to it."""
    return _run(image, volume, "sh", "-c", f"stat -c %u {path}; (echo y >> {path}) 2>/dev/null && echo writable || echo denied",
                env=_REMAP)[-2:]


def test_first_remapped_boot_reowns_the_default_uid_files(built_image: str, volume: str) -> None:
    _run(built_image, volume, "true")  # a volume first run under the image's default UID
    _plant(built_image, volume, "/opt/data/projects/notes.txt", 10000)
    _plant(built_image, volume, "/opt/data/projects/host.txt", 1234)  # a host user's file

    out = _run(built_image, volume, "sh", "-c", _OWNERS, env=_REMAP)

    assert out[-5:] == ["/opt/data 1000", "/opt/data/config.yaml 1000", "/opt/data/projects/notes.txt 1000",
                       "/opt/data/projects/host.txt 1234", "/opt/data"], out


def test_later_remapped_boot_does_not_walk_the_volume(built_image: str, volume: str) -> None:
    _run(built_image, volume, "true", env=_REMAP)  # the volume is on UID 1000 from here on
    _plant(built_image, volume, "/opt/data/projects/stray.txt", 10000)  # only a walk would re-own it

    out = _run(built_image, volume, "stat", "-c", "%u", "/opt/data/projects/stray.txt", env=_REMAP)

    assert out[-1:] == ["10000"], out


def test_a_host_owned_root_does_not_hide_the_default_uid_files_below_it(built_image: str, volume: str) -> None:
    """A host directory already owned by PUID, holding a restore made under the image's default UID:
    the root looks migrated, nothing below it is. A walk stopped part-way leaves the same picture."""
    _plant(built_image, volume, "/opt/data/projects/old", 10000, root_uid=1000)

    assert _writable(built_image, volume, "/opt/data/projects/old") == ["1000", "writable"]


def test_a_boot_under_another_uid_makes_the_next_remapped_boot_walk_again(built_image: str, volume: str) -> None:
    _run(built_image, volume, "true", env=_REMAP)  # the re-own to 1000 is recorded
    _run(built_image, volume, "true")  # a boot under the default UID
    _plant(built_image, volume, "/opt/data/projects/since.txt", 10000, root_uid=1000)

    assert _writable(built_image, volume, "/opt/data/projects/since.txt") == ["1000", "writable"]
