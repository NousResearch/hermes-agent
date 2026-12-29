"""Scan one model file, or everything a model folder ships: weights, configs, templates and code."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Iterator
from pathlib import Path

from hermes_cli.model_file_scan.findings import FileScan, Severity, printable
from hermes_cli.model_file_scan.gguf import scan_gguf
from hermes_cli.model_file_scan.locate import source_of
from hermes_cli.model_file_scan.pickles import scan_checkpoint
from hermes_cli.model_file_scan.text_rules import check_text

_MAX_TEXT = 16 << 20
_CHECKPOINTS = (".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle")
_PROGRAMS = (".exe", ".dll", ".scr", ".com", ".msi", ".bat", ".cmd", ".ps1", ".vbs", ".js", ".jar",
             ".lnk", ".sh", ".so", ".dylib", ".command")
_UNREAD_WEIGHTS = (".safetensors", ".onnx", ".h5", ".keras", ".npz", ".npy", ".joblib", ".msgpack")
_CONFIGS = ("config.json", "tokenizer_config.json", "processor_config.json", "preprocessor_config.json",
            "generation_config.json", "chat_template.json")
_HASH_CHUNK = 8 << 20


def _scan_program(path: Path) -> FileScan:
    scan = FileScan(path)
    scan.add(Severity.WARNING, "program", "a program or script; model weights do not need one")
    return scan


def _scan_python(path: Path) -> FileScan:
    scan = FileScan(path)
    scan.add(Severity.WARNING, "custom-code",
             "custom Python, which runs if a loader is given trust_remote_code; read it before allowing that")
    return scan


def _scan_unread(path: Path) -> FileScan:
    return FileScan(path, skipped=[f"contents: this scan has no check for {path.suffix.lower()} files"])


def _read_text(scan: FileScan) -> str | None:
    if scan.path.stat().st_size > _MAX_TEXT:
        scan.skipped.append(f"contents: larger than {_MAX_TEXT >> 20} MB")
        return None
    return scan.path.read_text(encoding="utf-8-sig", errors="replace")


def _scan_text(path: Path) -> FileScan:
    scan = FileScan(path)
    if (text := _read_text(scan)) is not None:
        check_text(scan, text, "the file")
    return scan


def json_templates(data: object) -> dict[str, str]:
    """The chat templates of a tokenizer or processor config: one string, or a list of named ones."""
    value = data.get("chat_template") if isinstance(data, dict) else None
    if isinstance(value, str):
        return {"chat_template": value}
    if isinstance(value, dict):
        return {str(name): text for name, text in value.items() if isinstance(text, str)}
    entries = [e for e in value if isinstance(e, dict)] if isinstance(value, list) else []
    return {str(e.get("name")): e["template"] for e in entries if isinstance(e.get("template"), str)}


def _objects(data: object) -> Iterator[dict]:
    """Every object nested in parsed JSON."""
    stack = [data]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            yield node
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)


def _scan_config(path: Path) -> FileScan:
    scan = FileScan(path)
    text = _read_text(scan)
    if text is None:
        return scan
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        scan.add(Severity.WARNING, "malformed", "not valid JSON")
        scan.skipped.append("contents: not valid JSON")
        return scan
    for obj in _objects(data):
        if obj.get("auto_map"):
            scan.add(Severity.WARNING, "custom-code",
                     "points the loader at custom Python (auto_map), which needs trust_remote_code to run",
                     printable(json.dumps(obj["auto_map"])))
        if obj.get("trust_remote_code"):
            scan.add(Severity.WARNING, "custom-code", "asks for trust_remote_code")
    for name, template in json_templates(data).items():
        scan.templates[name] = template
        check_text(scan, template, f"the chat template ({printable(name, 60)})")
    return scan


def _scanner_for(path: Path) -> Callable[[Path], FileScan] | None:
    name, suffix = path.name.lower(), path.suffix.lower()
    if suffix == ".gguf":
        return scan_gguf
    if suffix in _CHECKPOINTS:
        return scan_checkpoint
    if suffix == ".py":
        return _scan_python
    if suffix in _PROGRAMS:
        return _scan_program
    if name in _CONFIGS:
        return _scan_config
    if suffix == ".jinja" or name.split(".", 1)[0] == "modelfile":
        return _scan_text
    return _scan_unread if suffix in _UNREAD_WEIGHTS else None


def _files(root: Path) -> Iterator[Path]:
    """Files under ``root`` in a stable order; linked folders are not followed."""
    for folder, subfolders, names in os.walk(root):
        subfolders.sort()
        yield from (Path(folder, name) for name in sorted(names))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(_HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _scan_file(path: Path, scanner: Callable[[Path], FileScan], with_hash: bool) -> FileScan:
    try:
        scan = scanner(path)
        if with_hash:
            scan.sha256 = file_sha256(path)
    except OSError as exc:
        scan = FileScan(path, skipped=[f"the whole file: it cannot be read ({printable(exc.strerror or 'I/O error')})"])
    scan.source = source_of(path)
    return scan


def scan_path(path: Path, *, with_hash: bool = True) -> list[FileScan]:
    """Scan ``path``, a file or a folder. A folder yields only the kinds of file a check exists for,
    plus other weight formats, which are listed as not checked."""
    if not path.is_dir():
        return [_scan_file(path, _scanner_for(path) or _scan_unread, with_hash)]
    return [_scan_file(file, scanner, with_hash) for file in _files(path) if (scanner := _scanner_for(file))]
