"""Runtime smoke tests for Docker top-level state-file ownership repair.

Build the real image and verify the actual runtime behavior:

  1. Root-owned top-level state files (auth.json, state.db, gateway.lock,
     gateway_state.json) are chowned to hermes on boot
  2. Non-allowlisted host-owned files are NOT touched (targeted, not
     blanket find -user root sweep)
  3. Symlinked allowlisted files are NOT chowned through the symlink
     (path_has_symlink_component guard)
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import subprocess

import pytest

from tests.docker.conftest import (
    docker_exec,
    docker_exec_sh,
    restart_container,
    start_container,
    wait_for_container_ready,
)
from tests.waiting import wait_until


# The files the stage2 hook should repair (mirrors the allowlist in
# stage2-hook.sh). We test a representative subset.
ALLOWLISTED_FILES = ("auth.json", "state.db", "gateway.lock", "gateway_state.json")


def test_root_owned_state_files_repaired_on_boot(
    built_image: str, container_name: str,
) -> None:
    """Root-owned top-level state files must be chowned to hermes on boot."""
    start_container(built_image, container_name)

    # Create root-owned state files to simulate docker exec (root) writes
    for f in ALLOWLISTED_FILES:
        docker_exec(
            container_name, "touch", f"/opt/data/{f}",
            user="root", timeout=5,
        )

    # Verify they're root-owned
    r = docker_exec_sh(
        container_name,
        " ".join(f'stat -c %U /opt/data/{f}' for f in ALLOWLISTED_FILES),
        timeout=5,
    )
    for line in r.stdout.split():
        assert line == "root", f"expected root-owned, got: {line}"

    # Restart - stage2 should repair ownership
    restart_container(container_name)

    # Verify files are now hermes-owned
    r = docker_exec_sh(
        container_name,
        " ".join(f'stat -c %U /opt/data/{f}' for f in ALLOWLISTED_FILES),
        timeout=5,
    )
    for line in r.stdout.split():
        assert line == "hermes", (
            f"expected hermes-owned after restart, got: {line}"
        )


def test_root_written_install_state_repaired_on_boot(
    built_image: str, container_name: str,
) -> None:
    """A Hermes command run as root takes the dependency install lock root-owned; the supervised
    services (uid hermes) must still be able to take it after the next boot (#159960)."""
    start_container(built_image, container_name)
    take_lock = (
        "import shutil, sys; from pathlib import Path; "
        "from hermes_cli.runtime_state import install_lock_paths, runtime_lock; "
        "from pm.environments import install_state_dir; root = Path('/opt/hermes')\n"
        "state = install_state_dir(root)\n"
        "if sys.argv[1:] == ['fresh']: shutil.rmtree(state, ignore_errors=True); assert not state.exists()\n"
        "with runtime_lock(root, timeout=10) as held: assert held\n"
        "print(install_lock_paths(state)[1])"
    )
    # As a root `docker exec`/`docker run --entrypoint` Hermes command finds a fresh install state.
    r = docker_exec(container_name, "/opt/hermes/.venv/bin/python", "-c", take_lock, "fresh",
                    user="root", timeout=60)
    assert r.returncode == 0, r.stderr
    lock = r.stdout.strip().splitlines()[-1]
    assert docker_exec_sh(container_name, f"stat -c %U {lock}", timeout=5).stdout.strip() == "root"

    restart_container(container_name)

    r = docker_exec(container_name, "/opt/hermes/.venv/bin/python", "-c", take_lock, timeout=60)
    assert r.returncode == 0, f"hermes cannot take the install lock after a reboot: {r.stderr}"


def test_root_written_uv_cache_repaired_on_boot(
    built_image: str, container_name: str,
) -> None:
    """A root dependency build leaves PM's uv cache root-owned; uv run as hermes must still be
    able to create its lock and temporary files there after the next boot."""
    start_container(built_image, container_name)
    r = docker_exec_sh(container_name, "mkdir -p /opt/data/cache/uv/wheels-v5 && "
                       "touch /opt/data/cache/uv/.lock && chown -R root:root /opt/data/cache/uv && "
                       "chmod 0755 /opt/data/cache/uv /opt/data/cache/uv/wheels-v5 && "
                       "chmod 0644 /opt/data/cache/uv/.lock",
                       user="root", timeout=10)
    assert r.returncode == 0, r.stderr

    restart_container(container_name)

    r = docker_exec_sh(container_name, "touch /opt/data/cache/uv/.tmp-probe /opt/data/cache/uv/wheels-v5/x "
                       "&& : >> /opt/data/cache/uv/.lock", timeout=10)
    assert r.returncode == 0, f"hermes cannot write the uv cache after a reboot: {r.stderr}"


# One finished package in each PM tree: an unpacked wheel in uv's cache, a package in an environment.
_PACKAGES = ("/opt/data/cache/uv/archive-v0/probe",
             "/opt/data/installs/probe/environments/g/venv/lib/python3/site-packages/probe")
_NESTED = tuple(f"{package}/sub/mod.py" for package in _PACKAGES)


def _root_sh(container_name: str, command: str) -> None:
    r = docker_exec_sh(container_name, command, user="root", timeout=10)
    assert r.returncode == 0, r.stderr


def _plant_packages(container_name: str) -> None:
    """Both packages, owned hermes:hermes from the top of their trees down."""
    for package in _PACKAGES:
        r = docker_exec_sh(container_name, f"mkdir -p {package}/sub && touch {package}/sub/mod.py", timeout=10)
        assert r.returncode == 0, r.stderr
    assert _owners(container_name, *_PACKAGES, *_NESTED) == ["hermes:hermes"] * 4


def _owners(container_name: str, *paths: str) -> list[str]:
    return docker_exec_sh(container_name, f"stat -c %U:%G {' '.join(paths)}", timeout=10).stdout.split()


def _wait_for_hermes_owner(container_name: str, *paths: str) -> None:
    wait_until(lambda: _owners(container_name, *paths) == ["hermes:hermes"] * len(paths),
               timeout=60, interval=0.25, what=f"hermes to own {', '.join(paths)}")


@pytest.mark.parametrize("owner", ["root:root", "hermes:root", "root:hermes"], ids=["root", "group", "user"])
def test_misowned_file_inside_a_hermes_owned_package_repaired(
    built_image: str, container_name: str, owner: str,
) -> None:
    """The package directory's own owner is no proof for its contents: a nested file with another
    user or group is re-owned too, and a link among them is re-owned itself, never its target."""
    start_container(built_image, container_name)
    _plant_packages(container_name)
    links = [f"{package}/sub/link" for package in _PACKAGES]
    _root_sh(container_name, "touch /opt/data/host.txt && " + " && ".join(
        f"ln -s /opt/data/host.txt {link}" for link in links))
    _root_sh(container_name, f"chown -h {owner} {' '.join([*_NESTED, *links])}")

    restart_container(container_name)

    _wait_for_hermes_owner(container_name, *_NESTED, *links)
    assert _owners(container_name, "/opt/data/host.txt") == ["root:root"]


@pytest.mark.parametrize("owner", ["root:root", "hermes:root"], ids=["root", "group"])
def test_misowned_package_repaired_before_services_start(
    built_image: str, container_name: str, owner: str,
) -> None:
    start_container(built_image, container_name)
    _plant_packages(container_name)
    _root_sh(container_name, f"chown -R {owner} {' '.join(_PACKAGES)}")

    restart_container(container_name)

    assert _owners(container_name, *_PACKAGES, *_NESTED) == ["hermes:hermes"] * 4


@pytest.mark.parametrize("location", ["environments", "pm-runtime/generations"], ids=["dependency", "runtime"])
def test_reclaims_generation_with_root_owned_directory_inside_package(
    built_image: str, container_name: str, location: str,
) -> None:
    """The background walk is too late for the generation collector."""
    start_container(built_image, container_name)
    prepare = """
import sys
from pathlib import Path
from pm.environments import install_state_dir
old = install_state_dir(Path("/opt/hermes")) / sys.argv[1] / "obsolete-test"
(old / "venv/lib/python3/site-packages/probe").mkdir(parents=True)
(old / ".lease-managed").touch()
print(old)
"""
    made = docker_exec(container_name, "/opt/hermes/.venv/bin/python", "-c", prepare, location, timeout=20)
    assert made.returncode == 0, made.stderr
    old = made.stdout.strip().splitlines()[-1]
    assert old.startswith("/opt/data/installs/") and old.endswith(f"/{location}/obsolete-test")
    nested = f"{old}/venv/lib/python3/site-packages/probe/__pycache__"
    _root_sh(container_name, f"mkdir '{nested}' && touch '{nested}/probe.pyc'")

    restart_container(container_name)

    _root_sh(container_name, f"test ! -e '{old}'")


def test_boot_does_not_wait_for_the_full_dependency_tree_walk(built_image: str, container_name: str) -> None:
    """On a NAS the full walk took 58 minutes. A disk that slow is stood in for by a `find` that
    stops when it reaches the packages' contents: the start completes, and the repair follows."""
    start_container(built_image, container_name)
    _plant_packages(container_name)
    _root_sh(container_name, f"chown root:root {' '.join(_NESTED)}")
    _root_sh(container_name, "mv /usr/bin/find /usr/bin/find.real && cat > /usr/bin/find <<'EOF'\n"
             "#!/bin/sh\n"
             "case \"$PWD $*\" in *-prune*) ;; */cache/uv*|*/installs*)\n"
             "  while [ ! -e /var/tmp/disk-ready ]; do sleep 0.2; done ;;\n"
             "esac\n"
             "exec /usr/bin/find.real \"$@\"\n"
             "EOF\n"
             "chmod 755 /usr/bin/find")

    restart_container(container_name)  # raises if cont-init does not finish

    assert _owners(container_name, *_NESTED) == ["root:root"] * 2
    _root_sh(container_name, "touch /var/tmp/disk-ready")
    _wait_for_hermes_owner(container_name, *_NESTED)


def test_non_allowlisted_host_file_not_touched(
    built_image: str, container_name: str,
) -> None:
    """A non-allowlisted host-owned file must NOT be chowned, even if
    root-owned. Regression guard for #19788 / #19795: a bind-mounted
    $HERMES_HOME may contain host-owned files Hermes does not manage."""
    start_container(built_image, container_name)

    # Create a non-allowlisted file as root
    docker_exec(
        container_name, "touch", "/opt/data/host_secret.json",
        user="root", timeout=5,
    )
    # Make it root-owned explicitly (it already is, but be sure)
    docker_exec(
        container_name, "chown", "root:root", "/opt/data/host_secret.json",
        user="root", timeout=5,
    )

    # Restart
    restart_container(container_name)

    # The file must STILL be root-owned (not touched by stage2)
    r = docker_exec_sh(
        container_name,
        "stat -c %U /opt/data/host_secret.json",
        timeout=5,
    )
    assert r.stdout.strip() == "root", (
        f"non-allowlisted host file was chowned by stage2 (should be "
        f"preserved): {r.stdout.strip()}"
    )


def test_symlinked_allowlisted_file_not_chowned(
    built_image: str, container_name: str,
) -> None:
    """A symlinked allowlisted file (e.g. auth.json -> /tmp/outside.json)
    must NOT be chowned through the symlink.

    The path_has_symlink_component guard in stage2-hook.sh must detect
    the symlink and refuse the chown, printing a warning instead. The
    symlink target must remain untouched and the symlink itself must
    still be a symlink after restart.
    """
    tmp = tempfile.mkdtemp()
    host_data: Path | None = None
    tmp_path = Path(tmp)
    try:
        host_data = tmp_path / "data"
        host_data.mkdir()

        # Pre-create a symlink: auth.json -> /opt/data/.symlink-target
        # The target must exist so [ -e ] on the symlink returns true and
        # the chown loop enters the refuse_symlinked_path guard. We create
        # the target inside the bind mount so it persists across containers.
        subprocess.run(
            ["docker", "run", "--rm",
             "-v", f"{host_data}:/opt/data",
             "--entrypoint", "sh", built_image,
             "-c", "touch /opt/data/.symlink-target && ln -s /opt/data/.symlink-target /opt/data/auth.json"],
            check=True, capture_output=True, timeout=30,
        )

        # Boot the container with the bind mount
        subprocess.run(
            ["docker", "run", "-d", "--name", container_name,
             "-v", f"{host_data}:/opt/data",
             built_image, "sleep", "infinity"],
            check=True, capture_output=True, timeout=60,
        )
        # Wait for cont-init to finish (first boot runs stage2)
        wait_for_container_ready(container_name)

        # The symlink must still exist (not replaced by a regular file)
        r = docker_exec_sh(
            container_name,
            "test -L /opt/data/auth.json && echo SYMLINK || echo NOT_SYMLINK",
            timeout=5,
        )
        assert "SYMLINK" in r.stdout, (
            f"auth.json symlink was replaced by a regular file: {r.stdout}"
        )

        # The refusal warning goes to stdout (docker logs), not
        # container-boot.log (which is written by container_boot.py).
        r = subprocess.run(
            ["docker", "logs", container_name],
            capture_output=True, text=True, timeout=10,
            check=False,
        )
        combined = r.stdout + r.stderr
        assert "refusing" in combined and "auth.json" in combined, (
            f"expected symlink refusal warning for auth.json in docker logs: {combined}"
        )
    finally:
        # Clean up root/hermes-owned files left by stage2 chown
        if host_data is not None:
            subprocess.run(
                ["docker", "rm", "-f", "-v", container_name],
                capture_output=True, timeout=10,
                check=False,
            )
            subprocess.run(
                ["docker", "run", "--rm",
                 "-v", f"{host_data}:/clean",
                 "--entrypoint", "sh", built_image,
                 "-c", "chown -R 0:0 /clean 2>/dev/null; rm -rf /clean/* /clean/.* 2>/dev/null; chown 0:0 /clean; true"],
                capture_output=True, timeout=15,
                check=False,
            )
            try:
                host_data.rmdir()
                tmp_path.rmdir()
            except OSError:
                pass
