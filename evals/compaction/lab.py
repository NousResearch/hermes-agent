"""Keep a private, append-only notebook next to compaction eval runs."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path

from hermes_cli.profile_transfer_receive import publish_new


def _regular(path: Path) -> Path:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected a regular file: {path}")
    return path


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with _regular(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest(entry: Path) -> dict[str, str]:
    evidence = entry / "evidence"
    if entry.is_symlink() or evidence.is_symlink():
        raise ValueError(f"linked directory: {entry}")
    files = [entry / "finding.md", *sorted(evidence.iterdir())]
    if len(files) == 1:
        raise ValueError(f"no evidence: {entry}")
    return {p.relative_to(entry).as_posix(): _digest(p) for p in files}


def _copy(source: Path, target: Path) -> None:
    with _regular(source).open("rb") as src, target.open("xb") as dst:
        shutil.copyfileobj(src, dst)


def save(root: Path, name: str, note: Path, files: list[Path]) -> Path:
    """Publish the note and only the explicitly selected evidence, together."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,95}", name):
        raise ValueError(f"invalid run id: {name}")
    if root.is_symlink():
        raise ValueError(f"linked findings directory: {root}")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = root / name
    with tempfile.TemporaryDirectory(dir=root, prefix=".pending-") as temp:
        entry = Path(temp) / name
        evidence = entry / "evidence"
        evidence.mkdir(parents=True)
        finding = entry / "finding.md"
        _copy(note, finding)
        if not finding.read_text(encoding="utf-8").strip():
            raise ValueError("empty finding")
        for source in files:
            _copy(source, evidence / source.name)
        manifest = json.dumps(_manifest(entry), indent=2)
        (entry / "manifest.json").write_text(manifest + "\n", encoding="utf-8")
        publish_new(entry, target, lambda: FileExistsError(target))
    return target


def verify(root: Path) -> list[Path]:
    """Recompute from disk, never resolve paths supplied by a manifest."""
    if root.is_symlink():
        raise ValueError(f"linked findings directory: {root}")
    notes = []
    for entry in sorted(root.iterdir()):
        if entry.name.startswith(".pending-") or entry.name == "README.md":
            continue
        actual = _manifest(entry)
        manifest = entry / "manifest.json"
        if actual != json.loads(_regular(manifest).read_text(encoding="utf-8")):
            raise ValueError(f"changed finding or evidence: {entry}")
        notes.append(entry / "finding.md")
    if not notes:
        raise ValueError("no published findings")
    return notes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lab", type=Path, help="private lab outside the checkout")
    commands = parser.add_subparsers(dest="action", required=True)
    add = commands.add_parser("save")
    add.add_argument("name")
    add.add_argument("note", type=Path)
    add.add_argument("files", nargs="+", type=Path)
    commands.add_parser("verify")
    args = parser.parse_args()
    root = args.lab / "Findings"
    try:
        if args.action == "save":
            print(save(root, args.name, args.note, args.files))
        else:
            for path in verify(root):
                print(path)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
