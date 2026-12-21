"""0.23.2 leaves an unconfigured network store's journal alone."""

from .since_0_21_3 import pending, run

# Copied from hermes-agent v0.23.2 hermes_state_wal.py:195-199; changes: use Machine.mount_type.
NETWORK_MOUNTS = frozenset({"nfs", "nfs4", "cifs", "smb", "smb2", "smb3", "sshfs", "fuse.sshfs"})

__all__ = ("NETWORK_MOUNTS", "pending", "run")
