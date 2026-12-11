"""Shared extraction for the importer and the tests."""

import tarfile
from io import BytesIO
from pathlib import Path

DATA = Path(__file__).with_name("data")


def unpack(tar: bytes, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise ValueError(f"not an empty destination: {dest}")
    with tarfile.open(fileobj=BytesIO(tar), mode="r:") as archive:
        for member in archive:
            path = Path(member.name)
            if not path.is_relative_to("home") or ".." in path.parts or member.islnk():
                raise ValueError(f"unexpected stage member: {member.name}")
        archive.extractall(dest, filter="data")
        # The data filter discards directory permissions. Restore only safe bits,
        # after extraction, never following a link outside the destination.
        for member in archive:
            if member.isdir():
                directory = (dest / member.name).resolve(strict=True)
                if not directory.is_relative_to(dest.resolve()):
                    raise ValueError(f"escaping directory: {member.name}")
                directory.chmod(member.mode & 0o755)
    return dest / "home"
