"""Fetch a catalog pin into a fresh staging path, never the installed tree."""

from __future__ import annotations

import gzip
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
from urllib.parse import urlsplit
import zlib

import httpx


logger = logging.getLogger(__name__)
_SOURCE = re.compile(r"https://github\.com/([A-Za-z0-9-]+)/([A-Za-z0-9_.-]+)/?")
_NETWORK = re.compile(
    r"timed out|connection (?:reset|refused|aborted)|could not resolve (?:host|proxy)|"
    r"failed to connect|network is unreachable|early eof|http/2 stream|"
    r"rpc failed; curl (?:18|28|52|56|92)\b|requested url returned error: (?:429|5\d\d)", re.I)
_DENIED = re.compile(r"authentication failed|permission denied|repository not found|"
                     r"certificate|ssl verification|\b(?:401|403|404)\b", re.I)
_PACKED = 384 * 1024 * 1024
_UNPACKED = 768 * 1024 * 1024
_MEMBERS = 30000
_BLOCK = 65536


class ArchiveError(Exception):
    """A fatal policy or integrity violation, not a reason to try another source."""


class EndpointError(Exception):
    """A transport failure for which another endpoint can be tried."""


def _download(client, url, repo, sha, output, deadline, *, redirect=True):
    with client.stream("GET", url) as response:
        if response.is_redirect:
            target = response.headers.get("location", "")
            parsed = urlsplit(target)
            if (not redirect or parsed.scheme != "https" or parsed.netloc != "codeload.github.com"
                    or parsed.path not in (f"/{repo}/legacy.tar.gz/{sha}", f"/{repo}/tar.gz/{sha}")
                    or parsed.query or parsed.fragment):
                raise ArchiveError("unexpected archive redirect")
            return _download(client, target, repo, sha, output, deadline, redirect=False)
        if response.status_code != 200:
            raise EndpointError(f"HTTP {response.status_code}")
        for chunk in response.iter_raw(_BLOCK):
            if time.monotonic() > deadline:
                raise EndpointError("download deadline exceeded")
            if output.tell() + len(chunk) > _PACKED:
                raise ArchiveError("compressed archive exceeds limit")
            output.write(chunk)


def _extract(packed, staged: Path, sha: str, subdir: str | None):
    packed.seek(0)
    with tempfile.TemporaryFile() as plain:
        with gzip.GzipFile(fileobj=packed, mode="rb") as compressed:
            while chunk := compressed.read(_BLOCK):
                if plain.tell() + len(chunk) > _UNPACKED:
                    raise ArchiveError("unpacked archive exceeds limit")
                plain.write(chunk)
        if plain.tell() < 1024 or plain.tell() % 512:
            raise ArchiveError("truncated tar archive")
        plain.seek(-1024, 2)
        if plain.read() != bytes(1024):
            raise ArchiveError("missing tar end markers")
        plain.seek(0)
        with tarfile.open(fileobj=plain, mode="r:") as archive:
            if archive.pax_headers.get("comment") != sha:
                raise ArchiveError("missing or mismatched Git archive commit")
            staged.mkdir(mode=0o700)
            root = None
            found = False
            for number, member in enumerate(archive, 1):
                if number > _MEMBERS or member.size < 0 or member.issparse():
                    raise ArchiveError("invalid archive size, sparse file or too many entries")
                parts = member.name.rstrip("/").split("/")
                if (len(parts) > 100 or "\\" in member.name or ":" in member.name
                        or any(part in ("", ".", "..") or part.rstrip(" .").lower() == ".git"
                               or part.endswith((".", " ")) for part in parts)):
                    raise ArchiveError("unsafe archive path")
                root = root or parts[0]
                if parts[0] != root or (len(parts) == 1 and not member.isdir()):
                    raise ArchiveError("unexpected archive root")
                relative = "/".join(parts[1:])
                if subdir and relative != subdir and not relative.startswith(subdir + "/"):
                    continue
                if member.isdir():
                    continue
                if member.type not in (tarfile.REGTYPE, tarfile.AREGTYPE):
                    raise ArchiveError("links and special files are not supported")
                destination = staged.joinpath(*parts[1:])
                if not destination.resolve().is_relative_to(staged.resolve()):
                    raise ArchiveError("archive path escapes staging")
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as source, destination.open("xb") as output:
                    shutil.copyfileobj(source, output, _BLOCK)
                    if output.tell() != member.size:
                        raise ArchiveError("incomplete archive member")
                destination.chmod(0o755 if member.mode & 0o111 else 0o644)
                found = True
            if not found:
                raise ArchiveError("no plugin files at the requested path")


def _archive(staged, repo, sha, subdir):
    errors = []
    endpoints = (
        ("codeload", f"https://codeload.github.com/{repo}/tar.gz/{sha}"),
        ("GitHub API", f"https://api.github.com/repos/{repo}/tarball/{sha}"),
    )
    with httpx.Client(timeout=httpx.Timeout(20, connect=8), follow_redirects=False,
                      headers={"Accept-Encoding": "identity", "User-Agent": "hermes-plugin-update"}) as client:
        for label, url in endpoints:
            with tempfile.TemporaryFile() as packed:
                try:
                    _download(client, url, repo, sha, packed, time.monotonic() + 300)
                except (httpx.HTTPError, EndpointError) as error:
                    reason = str(error) if isinstance(error, EndpointError) else type(error).__name__
                    errors.append(f"{label}: {reason}")
                    continue
                _extract(packed, staged, sha, subdir)
                logger.info("Staged catalog pin %s via %s", sha[:12], label)
                return sha
    raise ArchiveError("; ".join(errors))


def stage_catalog_pin(staged: Path, git_url: str, sha: str, subdir: str | None) -> str:
    from hermes_cli import plugins_cmd as pc

    mode = os.environ.get("HERMES_PLUGIN_TRANSPORT", "auto").lower()
    if mode not in ("auto", "git", "archive"):
        raise pc.PluginOperationError("HERMES_PLUGIN_TRANSPORT must be auto, git or archive.")
    match = _SOURCE.fullmatch(git_url)
    name = match[2].removesuffix(".git") if match else ""
    eligible = match and name not in ("", ".", "..") and re.fullmatch(r"[0-9a-f]{40}", sha)
    if mode == "archive" and not eligible:
        raise pc.PluginOperationError("Archive mode requires a public HTTPS GitHub source and full commit SHA.")
    if os.path.lexists(staged):
        raise pc.PluginOperationError("Catalog staging path is not empty.")
    previous = ""
    if mode != "archive":
        try:
            return pc._clone_plugin_repo(staged, git_url, sha, subdir)
        except pc.PluginOperationError as error:
            detail = str(error).split("Details: ")[-1]
            timed_out = isinstance(error.__cause__, subprocess.TimeoutExpired)
            network = timed_out or (_NETWORK.search(detail) and not _DENIED.search(detail))
            if mode == "git" or not eligible or error.failure_class != "clone_failed" or not network:
                raise
            previous = "Git timed out. " if timed_out else "Git network failure. "
            logger.warning("%sTrying a pinned GitHub archive for %s.", previous, sha[:12])
    try:
        if staged.exists():
            shutil.rmtree(staged)
        return _archive(staged, f"{match[1]}/{name}", sha, subdir)
    except (ArchiveError, tarfile.TarError, OSError, ValueError, EOFError, zlib.error, httpx.HTTPError) as error:
        reason = str(error) if isinstance(error, ArchiveError) else type(error).__name__
        raise pc.PluginOperationError(
            f"{previous}GitHub archive update failed ({reason}). Check access to codeload.github.com "
            "and api.github.com or use HERMES_PLUGIN_TRANSPORT=git. Pinned archive: "
            f"https://codeload.github.com/{match[1]}/{name}/tar.gz/{sha}", failure_class="clone_failed") from None
