"""The browser_exec workspace files a person approves before the harness loads them (#157913).

The harness imports the workspace ``agent_helpers.py`` into its helpers namespace and loads the
workspace ``.env`` into its environment before it runs the code, so both are shown in full for
approval or the call is refused. A :class:`WorkspaceSnapshot` holds the bytes that were shown, renders
them as the approval shows them, and tells whether the workspace still holds exactly those bytes.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from agent.redact import redact_sensitive_text


class UnshowableWorkspaceFile(Exception):
    """A workspace file the harness would load cannot be shown in full for approval."""


# What the harness loads from its workspace before the code, and what it does with each file.
_LOADED_FILES = (("agent_helpers.py", "imported before the code"),
                 (".env", "loaded into the harness environment"))
_LISTING_MAX_BYTES = 256 * 1024
_ENV_IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_PEM_BEGIN, _PEM_END = "-----BEGIN ", "-----END "


@dataclass(frozen=True)
class LoadedFile:
    """One file the harness loads from its workspace, as read before approval."""

    path: Path
    role: str
    raw: Optional[bytes]  # None when the file is absent

    def listing(self) -> str:
        """The file decoded the way the harness reads it (Python source with its coding cookie; ``.env`` as
        ``_load_env_file`` parses it), or "" when absent."""
        if self.raw is None:
            return ""
        try:
            text = (importlib.util.decode_source(self.raw) if self.path.suffix == ".py"
                    else _env_listing(self.raw.decode("utf-8-sig")))
        except (SyntaxError, UnicodeDecodeError, LookupError) as exc:
            raise UnshowableWorkspaceFile(f"{self.path} cannot be decoded ({exc})") from exc
        return f"\n\n# --- {self.path} ({self.role}) ---\n{text}"


@dataclass(frozen=True)
class WorkspaceSnapshot:
    """The bytes of every workspace file the harness loads, read once for the approval."""

    files: tuple[LoadedFile, ...]

    @classmethod
    def read(cls, workspace: Optional[str]) -> WorkspaceSnapshot:
        """Read the loaded files of ``workspace``; raises :class:`UnshowableWorkspaceFile` when one cannot be shown."""
        if not workspace:
            raise UnshowableWorkspaceFile("no browser workspace could be prepared, so the harness would load "
                                          "the files of its default workspace")
        paths = ((Path(workspace).expanduser() / name, role) for name, role in _LOADED_FILES)
        return cls(tuple(LoadedFile(path, role, _read_loaded_file(path)) for path, role in paths))

    def listing(self) -> str:
        """The workspace files, as the harness will read them, for the approval to show."""
        return "".join(file.listing() for file in self.files)

    def digests(self) -> dict[str, Optional[str]]:
        """The sha256 of each file's approved bytes by file name (None when absent): the harness launcher checks
        the bytes the harness reads against them (``tools/browser_use_shot.harness_command``)."""
        return {file.path.name: None if file.raw is None else hashlib.sha256(file.raw).hexdigest()
                for file in self.files}

    def unchanged_in(self, workspace: Optional[str]) -> bool:
        """Whether ``workspace`` still holds these files byte for byte (absent ones still absent)."""
        return WorkspaceSnapshot.read(workspace) == self


def _env_listing(text: str) -> str:
    """A workspace ``.env`` as the harness parses it (``browser_harness.helpers._load_env_file``): one
    ``KEY=value`` per line it would set, comments and lines without ``=`` dropped. Each line is redacted on its
    own, so masking a secret value cannot swallow a neighbouring line; the listing also goes to the smart
    approver's model and onto a chat card, and these values were never shown to either.

    The harness reads one line at a time, so a ``NAME=`` line inside a multi-line value (an unclosed quote, a PEM
    block) is a variable it sets. That line is a key's padded base64 tail or a live variable, and its text can't
    tell which (``Https_Proxy`` is live to urllib, ``QWJ0==`` reads as a name): it can be neither shown nor
    hidden, so the listing refuses."""
    shown, seen = [], set()
    quote = None  # the quote a value opened on an earlier line and has not closed yet
    pem = False  # inside a PEM block a line opened and no line has closed yet
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        in_value = quote is not None or pem
        # The harness skips a comment line, so a quote or PEM marker on one opens or closes nothing.
        if line.startswith("#"):
            continue
        if quote is not None and quote in line:
            quote = None
        if _PEM_BEGIN in line or _PEM_END in line:
            pem = line.rfind(_PEM_BEGIN) > line.rfind(_PEM_END)
        if not line or "=" not in line:
            continue
        if in_value:
            raise UnshowableWorkspaceFile(f"line {number} of the workspace .env is inside a multi-line value, and the "
                                          "harness, which reads .env one line at a time, would set it as a variable")
        key, value = (part.strip() for part in line.split("=", 1))
        # The quote opens a multi-line value only if it does not recur on the line: `"v" # c` and `"v";` close
        # where they open, as the closer above accepts the quote anywhere on a line.
        if value[:1] in ("'", '"') and value[0] not in value[1:]:
            quote = value[0]
        name, assignment = key, f"{key}={value.strip(chr(34)).strip(chr(39))}"
        # Where the redactor finds a secret it can mask part of a value the harness sets whole (` #x` is not a
        # comment there) or the name itself (a token left of `=`): show none of the value, and the name masked.
        # A name that is no identifier is shown as `***`: the redactor leaves a key body unmasked when its line
        # holds no PEM end marker (a JSON private_key line's name runs up to the key's base64 padding).
        if redact_sensitive_text(assignment, force=True, secret_file=True) != assignment:
            name = redact_sensitive_text(key, force=True, secret_file=True)
            name = name if _ENV_IDENTIFIER_RE.fullmatch(name) else "***"
            assignment = f"{name}=***"
        # The harness keeps the first value (os.environ.setdefault), so a later line changes nothing.
        shown.append(f"# ignored, an earlier line sets {name}: {assignment}" if key in seen else assignment)
        seen.add(key)
    return "\n".join(shown)


def _read_loaded_file(path: Path) -> Optional[bytes]:
    """A loaded file's bytes (None when absent): read without blocking or following a FIFO, capped, never
    truncated."""
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0))
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise UnshowableWorkspaceFile(f"{path} cannot be read ({exc.strerror})") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise UnshowableWorkspaceFile(f"{path} is not a regular file")
        raw = b""
        while len(raw) <= _LISTING_MAX_BYTES and (chunk := os.read(fd, 65536)):
            raw += chunk
    except OSError as exc:
        raise UnshowableWorkspaceFile(f"{path} cannot be read ({exc.strerror})") from exc
    finally:
        os.close(fd)
    if len(raw) > _LISTING_MAX_BYTES:
        raise UnshowableWorkspaceFile(f"{path} is larger than {_LISTING_MAX_BYTES // 1024} KB")
    return raw
