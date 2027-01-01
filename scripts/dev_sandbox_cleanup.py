"""Release a disposable development home's gateway before removing its files."""

import sys
from pathlib import Path

from gateway.status import is_gateway_runtime_lock_active
from hermes_cli.gateway import stop_profile_gateway
from hermes_cli.gateway_profile_lifecycle import owned_gateway_pid
from hermes_constants import get_process_hermes_home


def release_gateway(home: Path) -> bool:
    # A seeded home can contain another gateway's PID. Never stop a shared
    # host or sweep for orphans when ownership cannot be established.
    lock = home / "gateway.lock"
    if home.is_symlink() or lock.is_symlink() or get_process_hermes_home().resolve() != home.resolve():
        return False
    if not is_gateway_runtime_lock_active(lock):
        return True
    pid = owned_gateway_pid()
    if pid is not None:
        stop_profile_gateway(expected_pid=pid)
    return not is_gateway_runtime_lock_active(lock)


if __name__ == "__main__":
    sys.exit(0 if release_gateway(Path(sys.argv[1])) else 1)
