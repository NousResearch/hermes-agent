"""Pinned HyperFlare assets. Only a download job may expand a Hub repository into files."""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import urllib.request
import zipfile
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.error import HTTPError

from hermes_cli.local_runtime.binaries import runtimes_root

_INSTALL = threading.Lock()


def runtime_root():
    return runtimes_root() / "hyperflare"


def asset_root():
    # Outside models/, including the stock assets and GGUF scan paths.
    return runtime_root() / "assets"


def folder(model):
    revision = model["variants"][0]["files"][0]["revision"]
    return asset_root() / model["id"] / revision


def engine_dir(package):
    return asset_root() / "engines" / package["version"]


def _path(root, relative):
    # Both the remote manifest and the local cache are untrusted inputs.
    parts = relative.split("/")
    if any(not re.fullmatch(r"[\w.-]+", p) or p.endswith(".") or
           re.fullmatch(r"(?i)(con|prn|aux|nul|com\d|lpt\d)(\..*)?", p) for p in parts):
        raise ValueError(f"Unsafe HyperFlare path {relative!r}")
    path = root / relative
    if not path.resolve().is_relative_to(root.resolve()) or path.is_symlink():
        raise ValueError("HyperFlare path escapes its download directory")
    return path


def authorize(request):
    """Never forward the optional Hub token to a redirect, CDN or engine host."""
    token = os.environ.get("HF_TOKEN")
    if token and request.full_url.startswith("https://huggingface.co/"):
        request.add_unredirected_header("Authorization", "Bearer " + token)


def _listing(model):
    primary = model["variants"][0]["files"][0]
    url = f"https://huggingface.co/api/models/{model['repo']}/tree/{primary['revision']}?recursive=1"
    request = urllib.request.Request(url)
    authorize(request)
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            rows = json.load(response)
    except HTTPError as exc:
        if exc.code in (401, 403):
            raise RuntimeError(f"Hugging Face denied access to {model['repo']} (HTTP {exc.code}). "
                               "This checkpoint requires an authorized HF_TOKEN.") from exc
        if exc.code == 429:
            raise RuntimeError("Hugging Face rate limit reached (HTTP 429). Retry later.") from exc
        raise
    return sorted((r["path"], r["size"], r.get("lfs", {}).get("oid")) for r in rows
                  if r["type"] == "file" and not r["path"].endswith((".md", ".gitattributes")))


def _validated(model, rows):
    info = model["hyperflare"]["checkpoint"]
    manifest = "".join(f"{p}\t{size}\t{digest}\n" for p, size, digest in rows)
    if (len(rows) != info["files"] or sum(r[1] for r in rows) != info["bytes"]
            or hashlib.sha256(manifest.encode()).hexdigest() != info["manifest_sha256"]):
        raise ValueError(f"Checkpoint manifest mismatch for {model['id']}")
    required, *extras = model["variants"][0]["files"]
    if [required["path"], required["size_bytes"], required["sha256"]] not in [list(r) for r in rows]:
        raise ValueError("Missing pinned model core")
    result = []
    seen = set()
    root = folder(model)

    def add(src, path, size, digest):
        if (path.casefold() in seen or not re.fullmatch(r"[a-f0-9]{64}", digest)
                or not isinstance(size, int) or size < 0):
            raise ValueError("Invalid or duplicate HyperFlare file")
        seen.add(path.casefold())
        dest = _path(root, path)
        url = f"https://huggingface.co/{src['repo']}/resolve/{src['revision']}/{path}"
        result.append((url, dest, size, digest))

    # Only single-GPU systems are targeted for now. Check the whole manifest
    # before excluding the TP2 files identified when generating this catalog.
    skip = model["hyperflare"].get("tp2_bytes", 0)
    if skip and sum(size for path, size, _ in rows if "tp2" in path.lower()) != skip:
        raise ValueError("Unexpected TP2 payload size")
    for row in rows:
        if skip and "tp2" in row[0].lower():
            continue
        add(required, *row)
    for item in extras:
        if model["hyperflare"].get("publisher_in_repo") and item["path"] == "publisher.json":
            if (item["path"], item["size_bytes"], item["sha256"]) not in map(tuple, rows):
                raise ValueError("Missing pinned publisher")
            continue
        add(item, item["path"], item["size_bytes"], item["sha256"])
    return result


def _resolve_manifest(model, transfer):
    rows = _listing(model)
    if all(digest for _, _, digest in rows):
        return rows
    # Ordinary Git blobs have no SHA256 in the listing. Hash them in isolation
    # before accepting the full manifest or writing any checkpoint files.
    info = model["hyperflare"]["checkpoint"]
    if len(rows) != info["files"] or sum(r[1] for r in rows) != info["bytes"]:
        raise ValueError("Unexpected HyperFlare repository size")
    primary = model["variants"][0]["files"][0]
    result = []
    with TemporaryDirectory() as tmp:
        for path, size, digest in rows:
            if not digest:
                dest = _path(Path(tmp), path)
                url = f"https://huggingface.co/{model['repo']}/resolve/{primary['revision']}/{path}"
                transfer([(url, dest, size, "")])
                with dest.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
            result.append((path, size, digest))
    return result


def checkpoint_files(model, *, transfer=None):
    # Keep the verified manifest alongside the revision folder, outside the repo tree.
    cache = folder(model).with_suffix(".json")
    if cache.is_file():
        try:
            return _validated(model, json.loads(cache.read_bytes()))
        except (ValueError, TypeError, OSError, IndexError, AttributeError, KeyError):
            pass  # Rebuild a damaged cache only on an explicit download.
    if transfer is None:
        return []
    rows = _resolve_manifest(model, transfer)
    plan = _validated(model, rows)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=cache.parent, mode="w", delete=False, encoding="utf8") as f:
        json.dump(rows, f)
    Path(f.name).replace(cache)
    return plan


def ready(model, package):
    exe = engine_dir(package) / package["artifacts"][0]["exe"]
    if not exe.is_file():
        return False
    files = checkpoint_files(model)
    return bool(files) and all(p.is_file() and p.stat().st_size == n for _, p, n, _ in files)


def download_size(model, package):
    _, *extras = model["variants"][0]["files"]
    engine = package["artifacts"][0]
    info = model["hyperflare"]["checkpoint"]
    size = info["bytes"] - model["hyperflare"].get("tp2_bytes", 0)
    if not model["hyperflare"].get("publisher_in_repo"):
        size += sum(f["size_bytes"] for f in extras)
    # An engine-only upgrade can reuse an already staged checkpoint.
    for _, path, length, _ in checkpoint_files(model):
        if path.is_file() and path.stat().st_size == length:
            size -= length
    if not (engine_dir(package) / engine["exe"]).is_file():
        size += engine["size"]
    return size


def _verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected HyperFlare checksum for {path.name}")


def download(model, package, transfer):
    files = checkpoint_files(model, transfer=transfer)
    target = engine_dir(package)
    artifact = package["artifacts"][0]
    with _INSTALL:
        if not (target / artifact["exe"]).is_file():
            archive = target.with_suffix(target.suffix + ".zip")
            archive.parent.mkdir(parents=True, exist_ok=True)
            transfer([(artifact["url"], archive, artifact["size"], artifact["sha256"])])
            _verify(archive, artifact["sha256"])
            with TemporaryDirectory(dir=target.parent) as tmp:
                extracted = Path(tmp) / "engine"
                with zipfile.ZipFile(archive) as z:
                    z.extractall(extracted)
                _verify(extracted / artifact["exe"], artifact["exe_sha256"])
                extracted.rename(target)
    transfer(files)
    if not ready(model, package):
        raise RuntimeError("Incomplete HyperFlare download")
