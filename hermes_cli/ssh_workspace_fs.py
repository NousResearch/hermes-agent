"""Filesystem adapter for Desktop workspaces executed over SSH."""

from __future__ import annotations

import base64
import binascii
import json
import posixpath
import shlex
import subprocess
import threading
import uuid
from dataclasses import dataclass
from typing import Any, Iterator

from hermes_cli._subprocess_compat import windows_hide_flags
from terminal_backends.ssh import SSHEnvironment


class SshWorkspaceFsError(RuntimeError):
    """A filesystem error reported by the SSH execution target."""

    def __init__(self, code: str, message: str | None = None):
        super().__init__(message or code)
        self.code = code


@dataclass(frozen=True)
class _SshFsConfig:
    host: str
    user: str
    port: int
    key_path: str
    cwd: str
    timeout: int


# ``_CACHE_LOCK`` guards only the dicts and is never held across a dial or cleanup, so one
# unreachable host cannot stall file requests on every other SSH profile. A dial or cleanup holds
# its profile's lock plus that endpoint's lock: profiles on one user@host:port share a control
# socket, and one profile's cleanup would otherwise unlink the socket another profile's dial just
# created. At most one endpoint lock is held at a time, always inside the profile's lock.
_CACHE_LOCK = threading.Lock()
_BACKENDS: dict[str, tuple[_SshFsConfig, SshWorkspaceFs]] = {}
_DIAL_LOCKS: dict[str, threading.Lock] = {}
_ENDPOINT_LOCKS: dict[tuple[str, str, int], threading.Lock] = {}


def _lock_for(locks: dict, key) -> threading.Lock:
    with _CACHE_LOCK:
        return locks.setdefault(key, threading.Lock())


def _endpoint(config: _SshFsConfig) -> tuple[str, str, int]:
    """The key ``SSHEnvironment`` derives its control socket from."""
    return config.user, config.host, config.port


class SshWorkspaceFs:
    """Binary-safe workspace operations using the configured SSH transport."""

    def __init__(self, env: SSHEnvironment):
        self._env = env
        self._lock = threading.RLock()
        self._rename_supported: bool | None = None

    def supports_rename(self) -> bool:
        """True when the remote SSH host has Python 3 available for atomic rename.

        Caches only confirmed interpreter presence/absence; transport errors or timeouts
        return False without poisoning future probes once the SSH connection recovers.
        """
        with self._lock:
            if self._rename_supported is not None:
                return self._rename_supported
            result = self._execute(
                "command -v python3 >/dev/null 2>&1 && printf __HERMES_PY3_OK__ || printf __HERMES_PY3_MISSING__",
                timeout=5,
            )
            output = str(result.get("output") or "")
            if "__HERMES_PY3_OK__" in output:
                self._rename_supported = True
                return True
            if "__HERMES_PY3_MISSING__" in output:
                self._rename_supported = False
                return False
            return False

    @property
    def cwd(self) -> str:
        return self.normalize(self._env.cwd)

    def normalize(self, path: str) -> str:
        raw = str(path or "").strip()
        if not raw:
            raise SshWorkspaceFsError("EINVAL", "Path is required")
        if "\0" in raw or raw.lower().startswith("file:"):
            raise SshWorkspaceFsError("EINVAL", "Invalid path")
        if raw == "~":
            raw = self._env._remote_home
        elif raw.startswith("~/"):
            raw = posixpath.join(self._env._remote_home, raw[2:])
        elif not raw.startswith("/"):
            raw = posixpath.join(self._env.cwd, raw)
        # Folding ``..`` can expose a component's trailing whitespace ('/a/.env /x/..'); strip to a
        # fixed point so normalize is idempotent and a path judged once is the path written.
        path = posixpath.normpath(raw)
        while (stripped := path.strip()) != path:
            path = posixpath.normpath(stripped)
        return path

    def _execute(self, command: str, *, stdin_data: str | None = None, timeout: int | None = None) -> dict:
        with self._lock:
            return self._env.execute(
                command,
                cwd=self._env.cwd,
                stdin_data=stdin_data,
                timeout=timeout or self._env.timeout,
            )

    @staticmethod
    def _error_code(output: str, fallback: str = "EIO") -> str:
        marker = "__HERMES_FS_ERROR__:"
        for line in (output or "").splitlines():
            if line.startswith(marker):
                return line[len(marker) :].strip() or fallback
        return fallback

    def list_dir(self, path: str, hidden_names: set[str] | frozenset[str]) -> dict[str, Any]:
        target = self.normalize(path)
        quoted = shlex.quote(target)
        command = f"""
p={quoted}
if [ ! -e "$p" ] && [ ! -L "$p" ]; then printf '__HERMES_FS_ERROR__:ENOENT\\n'; exit 44; fi
if [ ! -d "$p" ]; then printf '__HERMES_FS_ERROR__:ENOTDIR\\n'; exit 45; fi
if [ ! -r "$p" ]; then printf '__HERMES_FS_ERROR__:EACCES\\n'; exit 46; fi
for child in "$p"/* "$p"/.[!.]* "$p"/..?*; do
  [ -e "$child" ] || [ -L "$child" ] || continue
  name=${{child##*/}}
  name64=$(printf '%s' "$name" | base64 | tr -d '\\r\\n')
  path64=$(printf '%s' "$child" | base64 | tr -d '\\r\\n')
  if [ -d "$child" ]; then kind=d; else kind=f; fi
  printf '%s\\t%s\\t%s\\n' "$name64" "$path64" "$kind"
done
"""
        result = self._execute(command)
        if result.get("returncode") != 0:
            return {"entries": [], "error": self._error_code(result.get("output", ""), "read-error")}

        entries = []
        try:
            for line in result.get("output", "").splitlines():
                if not line.strip():
                    continue
                name64, path64, kind = line.split("\t", 2)
                name = base64.b64decode(name64, validate=True).decode("utf-8", errors="replace")
                child_path = base64.b64decode(path64, validate=True).decode("utf-8", errors="replace")
                if name in hidden_names:
                    continue
                entries.append({"name": name, "path": child_path, "isDirectory": kind == "d"})
        except (ValueError, UnicodeError, binascii.Error) as exc:
            raise SshWorkspaceFsError("EIO", "SSH filesystem returned an invalid directory listing") from exc

        entries.sort(key=lambda item: (not item["isDirectory"], item["name"].lower(), item["name"]))
        return {"entries": entries}

    def read_bytes(
        self,
        path: str,
        *,
        max_bytes: int,
        read_limit: int | None = None,
    ) -> tuple[bytes, int, str]:
        target = self.normalize(path)
        quoted = shlex.quote(target)
        read_command = (
            f"set -o pipefail; head -c {int(read_limit)} < \"$p\" | base64"
            if read_limit is not None
            else 'base64 < "$p"'
        )
        command = f"""
p={quoted}
if [ ! -e "$p" ] && [ ! -L "$p" ]; then printf '__HERMES_FS_ERROR__:ENOENT\\n'; exit 44; fi
if [ ! -f "$p" ]; then printf '__HERMES_FS_ERROR__:ENOTREG\\n'; exit 45; fi
size=$(stat -c %s "$p" 2>/dev/null || stat -f %z "$p" 2>/dev/null) || {{ printf '__HERMES_FS_ERROR__:EACCES\\n'; exit 46; }}
if [ "$size" -gt {int(max_bytes)} ]; then printf '__HERMES_FS_ERROR__:EFBIG\\n'; exit 47; fi
printf '__HERMES_FS_SIZE__:%s\\n' "$size"
{{ {read_command}; }} || {{ printf '__HERMES_FS_ERROR__:EACCES\\n'; exit 46; }}
"""
        result = self._execute(command)
        output = result.get("output", "")
        if result.get("returncode") != 0:
            raise SshWorkspaceFsError(self._error_code(output))
        lines = output.splitlines()
        if not lines or not lines[0].startswith("__HERMES_FS_SIZE__:"):
            raise SshWorkspaceFsError("EIO", "SSH filesystem did not return a file size")
        try:
            size = int(lines[0].split(":", 1)[1])
        except ValueError as exc:
            raise SshWorkspaceFsError("EIO", "SSH filesystem returned an invalid file size") from exc
        encoded = "".join(lines[1:])
        try:
            data = base64.b64decode(encoded, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise SshWorkspaceFsError("EIO", "SSH filesystem returned invalid file data") from exc
        return data, size, target

    def _probe_file(self, path: str, *, include_meta: bool = False) -> tuple[str, int, str]:
        """Resolve a remote regular file and return ``(resolved_path, size, raw_meta)`` without reading it."""
        target = self.normalize(path)
        if include_meta:
            field_cmd = (
                "meta=$(stat -c '%s %i %y %z' \"$target\" 2>/dev/null "
                "|| stat -c '%s %i %Y %Z' \"$target\" 2>/dev/null "
                "|| stat -f '%z %i %Fm %Fc' \"$target\" 2>/dev/null "
                "|| stat -f '%z %i %m %c' \"$target\" 2>/dev/null) "
                "|| { printf '__HERMES_FS_ERROR__:EACCES\\n'; exit 46; }\n"
                "printf '__HERMES_FS_META__:%s\\n' \"$meta\""
            )
            marker = "__HERMES_FS_META__:"
        else:
            field_cmd = (
                "size=$(stat -c %s \"$target\" 2>/dev/null || stat -f %z \"$target\" 2>/dev/null) "
                "|| { printf '__HERMES_FS_ERROR__:EACCES\\n'; exit 46; }\n"
                "printf '__HERMES_FS_SIZE__:%s\\n' \"$size\""
            )
            marker = "__HERMES_FS_SIZE__:"
        command = f"""
p={shlex.quote(target)}
target=$(realpath "$p" 2>/dev/null || readlink -f "$p" 2>/dev/null) || {{ printf '__HERMES_FS_ERROR__:ENOENT\\n'; exit 44; }}
if [ ! -e "$target" ]; then printf '__HERMES_FS_ERROR__:ENOENT\\n'; exit 44; fi
if [ ! -f "$target" ]; then printf '__HERMES_FS_ERROR__:ENOTREG\\n'; exit 45; fi
printf '__HERMES_FS_TARGET__:%s\\n' "$(printf '%s' "$target" | base64 | tr -d '\\r\\n')"
{field_cmd}
"""
        result = self._execute(command)
        output = result.get("output", "")
        if result.get("returncode") != 0:
            raise SshWorkspaceFsError(self._error_code(output))
        target_line = next((line for line in output.splitlines() if line.startswith("__HERMES_FS_TARGET__:")), "")
        value_line = next((line for line in output.splitlines() if line.startswith(marker)), "")
        if not target_line or not value_line:
            raise SshWorkspaceFsError("EIO", "SSH filesystem did not return file metadata")
        try:
            resolved = base64.b64decode(target_line.split(":", 1)[1], validate=True).decode("utf-8", errors="strict")
            raw_value = value_line.split(":", 1)[1].strip()
            size = int(raw_value.split(None, 1)[0]) if include_meta else int(raw_value)
        except (IndexError, ValueError, UnicodeError, binascii.Error) as exc:
            raise SshWorkspaceFsError("EIO", "SSH filesystem returned invalid file metadata") from exc
        # Callers vet this path, then read or stream it through normalize; a name it rewrites
        # (``.env `` loses its trailing space) would be vetted as one file and served as another.
        if self.normalize(resolved) != resolved:
            raise SshWorkspaceFsError("EINVAL", "Invalid path")
        return resolved, size, raw_value

    def inspect_file(self, path: str) -> tuple[str, int]:
        """Return a regular file's resolved remote path and size without reading it."""
        resolved, size, _ = self._probe_file(path, include_meta=False)
        return resolved, size

    def stat_file(self, path: str) -> tuple[str, int, str]:
        """Return a regular file's resolved remote path, size, and change stamp without reading it."""
        return self._probe_file(path, include_meta=True)

    def stream_file(
        self, path: str, chunk_size: int = 64 * 1024, *, offset: int = 0, length: int | None = None,
    ) -> Iterator[bytes]:
        """Stream an already-authorized remote file without buffering it in memory. ``offset`` and
        ``length`` read one byte range of it instead (a media element's ``Range`` request)."""
        target = self.normalize(path)
        source = f"< {shlex.quote(target)}"
        if offset or length is not None:
            script = f"tail -c +{int(offset) + 1} {source}"
            if length is not None:
                script += f" | head -c {int(length)}"
        else:
            script = f"exec cat {source}"
        command = self._env._build_ssh_command()
        command.extend(["bash", "-c", shlex.quote(script)])
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            creationflags=windows_hide_flags(),
        )
        try:
            assert process.stdout is not None
            while chunk := process.stdout.read(chunk_size):
                yield chunk
        finally:
            if process.poll() is None:
                process.terminate()
            process.wait()

    def resolve_write_target(self, path: str) -> str:
        """*path* with its parent directory resolved on the SSH machine and the leaf name kept: the
        file ``write_text`` replaces, since ``mv`` follows a linked parent but swaps a leaf link."""
        parent, name = posixpath.split(self.normalize(path))
        command = f"""
p={shlex.quote(parent)}
[ -d "$p" ] || {{ printf '__HERMES_FS_ERROR__:ENOENT\\n'; exit 44; }}
# POSIX cd/pwd, no realpath needed; the trailing x keeps a newline that ends the directory name.
real=$(cd -P -- "$p" 2>/dev/null && pwd -P && printf x) || {{ printf '__HERMES_FS_ERROR__:EACCES\\n'; exit 46; }}
real=${{real%?x}}
printf '__HERMES_FS_TARGET__:%s\\n' "$(printf '%s' "$real" | base64 | tr -d '\\r\\n')"
"""
        result = self._execute(command)
        output = result.get("output", "")
        if result.get("returncode") != 0:
            raise SshWorkspaceFsError(self._error_code(output))
        line = next((line for line in output.splitlines() if line.startswith("__HERMES_FS_TARGET__:")), "")
        try:
            real = base64.b64decode(line.split(":", 1)[1], validate=True).decode("utf-8", errors="strict")
        except (IndexError, UnicodeError, binascii.Error) as exc:
            raise SshWorkspaceFsError("EIO", "SSH filesystem did not return the parent directory") from exc
        resolved = posixpath.join(real, name)
        # As for _probe_file: the caller vets this path and write_text normalizes it again.
        if not real.startswith("/") or self.normalize(resolved) != resolved:
            raise SshWorkspaceFsError("EINVAL", "Invalid path")
        return resolved

    def write_text(self, path: str, content: str, *, max_bytes: int) -> tuple[str, int]:
        """``save_text`` for a server that started before it existed: this module loads on first use."""
        return self.save_text(path, content, max_bytes=max_bytes)[:2]

    def save_text(self, path: str, content: str, *, max_bytes: int) -> tuple[str, int, tuple[str, ...]]:
        """Replace *path* with *content*. The third item names what the old file had and the account could
        not give the new one, "owner" and "group": the save lands all the same."""
        target = self.normalize(path)
        encoded_size = len(content.encode("utf-8"))
        if encoded_size > max_bytes:
            raise SshWorkspaceFsError("EFBIG")
        parent = posixpath.dirname(target) or "/"
        stage = posixpath.join(parent, f".{posixpath.basename(target)}.hermes-tmp-{uuid.uuid4().hex[:12]}")
        command = f"""
target={shlex.quote(target)}
parent={shlex.quote(parent)}
stage={shlex.quote(stage)}
if [ ! -d "$parent" ]; then printf '__HERMES_FS_ERROR__:ENOENT\\n'; exit 44; fi
if [ -e "$target" ] && [ ! -f "$target" ]; then printf '__HERMES_FS_ERROR__:ENOTREG\\n'; exit 45; fi
# Whoever may write to the parent can swap a staged file for a link, which a root chown or chmod would
# follow. So stage in a folder only this account can enter, and work from inside it, never by its path.
( umask 077; mkdir "$stage" ) || exit 1
(
trap 'rmdir "$stage" 2>/dev/null' EXIT HUP INT TERM
cd -P -- "$stage" || exit 1
# Not the shell's own pwd, which may answer from memory: a link put here meanwhile leads to another name.
real=$(env pwd -P) && [ "${{real##*/}}" = "${{stage##*/}}" ] || exit 1
# The folder just made is empty; one that is not was moved here in its place, so change nothing in it.
[ -z "$(ls -A)" ] || exit 1
# An ACL inherited from the parent may let others in, so lock the folder.
# Where that fails (a mount with fixed owners) the new file is saved without the old one's owner and mode.
locked= meta=
[ -O . ] && chmod go-rwx . 2>/dev/null && locked=1
if [ -f "$target" ]; then
  # GNU, then BSD stat. Neither: no editor could open the file (reads need its size).
  look() {{ stat "$@" -c '%A %a %u:%g' "$target" 2>/dev/null || stat "$@" -f '%Sp %Mp%Lp %u:%g' "$target" 2>/dev/null; }}
  # Type and mode in one look: between two, a link to a set-id file could be swapped for a plain file.
  meta=$(look) || exit 1
  link=
  # The file that replaces a link goes to the linked file's owner: who could read and edit it still can.
  case $meta in l*) link=1; meta=$(look -L) || exit 1;; esac
  meta=${{meta#* }}
  mode=${{meta%% *}} owner=${{meta##* }}
  plain=$(printf %o $((0$mode & 0777)))
  [ -z "$link" ] || mode=$plain
  # Created with the old file's readers and no others, so a refused chmod neither adds nor removes any.
  umask "$(printf %o $((0177 & ~0$mode)))"
fi
# Where the folder could not be locked, others may still put a "new" here. noclobber refuses a file or a
# link to one, but opens a device or pipe: hence the look at what was opened, before any text goes to it.
# A host with no /dev/fd (a chroot without /proc) can only look at the name.
set -C
{{
  trap 'rm -f new; rmdir "$stage" 2>/dev/null' EXIT HUP INT TERM
  if [ -e /dev/fd/1 ]; then [ -f /dev/fd/1 ]; else [ -f new ] && [ ! -L new ]; fi && cat
}} > new || exit 1
# A dropped connection looks like the end of the content to cat: swap only the whole of it.
[ "$(wc -c < new)" -eq {encoded_size} ] || exit 1
if [ -n "$locked" ] && [ -n "$meta" ]; then
  # As far as the account may: the owner, else the group alone and no set-id bits, which would act for
  # another account than before. Mode last: a change of owner clears them.
  chown "$owner" new 2>/dev/null || {{ mode=$plain; chown ":${{owner#*:}}" new 2>/dev/null; }}
  chmod "$mode" new 2>/dev/null
fi
if [ -n "$meta" ]; then
  # Said, not refused: under another owner or group, who could read the file may not any more.
  now=$(stat -c '%u:%g' new 2>/dev/null || stat -f '%u:%g' new 2>/dev/null)
  [ "${{now%:*}}" = "${{owner%:*}}" ] || printf '__HERMES_FS_NOT_KEPT__:owner\\n'
  [ "${{now#*:}}" = "${{owner#*:}}" ] || printf '__HERMES_FS_NOT_KEPT__:group\\n'
fi
mv -f new "$target"
)
"""
        result = self._execute(command, stdin_data=content)
        output = result.get("output", "")
        if result.get("returncode") != 0 or result.get("stdin_error"):
            raise SshWorkspaceFsError(self._error_code(output))
        not_kept = tuple(what for what in ("owner", "group") if f"__HERMES_FS_NOT_KEPT__:{what}" in output)
        return target, encoded_size, not_kept

    def git_root(self, path: str) -> str | None:
        target = self.normalize(path)
        quoted = shlex.quote(target)
        command = f"""
p={quoted}
[ -d "$p" ] || p=${{p%/*}}
while [ -n "$p" ]; do
  if [ -e "$p/.git" ]; then printf '%s\\n' "$p"; exit 0; fi
  [ "$p" = / ] && break
  p=${{p%/*}}; [ -n "$p" ] || p=/
done
exit 1
"""
        result = self._execute(command)
        if result.get("returncode") != 0:
            return None
        return (result.get("output") or "").strip() or None

    def git_branch(self, path: str) -> str:
        target = self.normalize(path)
        result = self._execute(f"git -C {shlex.quote(target)} branch --show-current 2>/dev/null")
        return (result.get("output") or "").strip() if result.get("returncode") == 0 else ""

    def _validate_rename_path(self, path: str) -> str:
        if not isinstance(path, str):
            raise SshWorkspaceFsError("EINVAL", "Invalid path")
        raw = path
        if not raw or not raw.strip() or "\x00" in raw or raw.lstrip().lower().startswith("file:"):
            raise SshWorkspaceFsError("EINVAL", "Invalid path")
        if any(segment in {".", ".."} for segment in raw.replace("\\", "/").split("/")):
            raise SshWorkspaceFsError("EINVAL", "Invalid path")
        if not raw.startswith("/"):
            raise SshWorkspaceFsError("EINVAL", "Invalid path")
        cleaned = posixpath.normpath(raw)
        if cleaned == "/" or not posixpath.basename(cleaned):
            raise SshWorkspaceFsError("EINVAL", "Invalid path")
        return cleaned

    def rename(self, path: str, name: str) -> str:
        """Atomically rename *path* to *name* within its parent directory on the SSH host."""
        source = self._validate_rename_path(path)
        if not isinstance(name, str) or "\x00" in name:
            raise SshWorkspaceFsError("EINVAL", "Invalid name")
        cleaned_name = name.strip()
        if not cleaned_name or cleaned_name in {".", ".."} or "/" in cleaned_name or "\\" in cleaned_name:
            raise SshWorkspaceFsError("EINVAL", "Invalid name")
        parent = posixpath.dirname(source) or "/"
        destination = posixpath.join(parent, cleaned_name)
        remote_home = str(getattr(self._env, "_remote_home", "") or "").rstrip("/")
        if source in {"/", remote_home} or destination in {"/", remote_home}:
            raise SshWorkspaceFsError("EINVAL", "Refusing to rename a protected directory")

        payload = _ssh_rename_payload(source, destination, remote_home)
        command = f"python3 -c {shlex.quote(_SSH_RENAME_SCRIPT)}"
        result = self._execute(command, stdin_data=payload)
        if result.get("returncode") != 0 or result.get("stdin_error"):
            code = self._error_code(result.get("output", ""))
            if code == "EIO" and "python3" in (result.get("output") or "").lower():
                code = "EUNSUPPORTED"
                self._rename_supported = False
            raise SshWorkspaceFsError(code)
        self._rename_supported = True
        return destination


_SSH_RENAME_SCRIPT = r"""
import ctypes, errno, json, os, platform, sys

cfg = json.loads(sys.stdin.read())
src = cfg["source"]
dst = cfg["destination"]
home = os.path.realpath(cfg["remote_home"] or os.path.expanduser("~"))
hermes_root = os.path.join(home, ".hermes")
casefold_fs = sys.platform == "darwin"
sfiles = set(cfg["sensitive_files"])
sseqs = [tuple(s) for s in cfg["sensitive_dir_seqs"]]
home_denied_files = [os.path.join(home, *p.split("/")) for p in cfg["home_denied_files"]]
home_denied_dirs = [os.path.join(home, *p.split("/")) for p in cfg["home_denied_dirs"]]
sys_denied_files = list(cfg["system_denied_files"])
sys_denied_dirs = list(cfg["system_denied_dirs"])
hermes_subpaths = [tuple(p.split("/")) for p in cfg["hermes_protected_subpaths"]]
max_entries = int(cfg["max_entries"])
linux_sys_nr = {
    "x86_64": 316, "amd64": 316, "aarch64": 276, "arm64": 276,
    "riscv64": 276, "i386": 353, "i686": 353, "armv7l": 382,
    "ppc64": 357, "ppc64le": 357, "s390x": 347,
}

def fail(code):
    print("__HERMES_FS_ERROR__:" + code)
    sys.exit(42)

def k(p):
    return p.casefold() if casefold_fs else p

def under(p, base):
    kp, kb = k(p), k(base).rstrip("/")
    return kp == kb or kp.startswith(kb + "/")

def under_hermes_protected(p):
    kp, kh = k(p), k(hermes_root).rstrip("/")
    if not (kp == kh or kp.startswith(kh + "/")):
        return False
    rel = kp[len(kh):].lstrip("/")
    if not rel:
        return True
    parts = tuple(part for part in rel.split("/") if part)
    candidates = [parts]
    if len(parts) >= 3 and parts[0] == "profiles":
        candidates.append(parts[2:])
    for cand in candidates:
        for sub in hermes_subpaths:
            sub_k = tuple(k(seg) for seg in sub)
            if cand[:len(sub_k)] == sub_k:
                return True
    return False

def is_sensitive(p):
    base = os.path.basename(p).casefold()
    if base == ".env" or base.startswith(".env.") or base == ".envrc" or base in sfiles:
        return True
    parts = tuple(part.casefold() for part in p.split("/") if part)
    if any(parts[i:i + len(seq)] == seq for seq in sseqs for i in range(len(parts) - len(seq) + 1)):
        return True
    kp = k(p)
    if any(kp == k(f) for f in (*home_denied_files, *sys_denied_files)):
        return True
    if any(under(p, d) for d in (*home_denied_dirs, *sys_denied_dirs)):
        return True
    return under_hermes_protected(p)

def is_protected_root(p):
    return p == "/" or under(home, p) or under(hermes_root, p)

def check_pair(raw_p, resolved_p):
    if is_protected_root(raw_p) or is_protected_root(resolved_p):
        fail("EINVAL")
    if is_sensitive(raw_p) or is_sensitive(resolved_p):
        fail("EACCES")

parent = os.path.dirname(src) or "/"
probe = parent
while probe and probe != "/":
    if os.path.islink(probe):
        fail("EINVAL")
    probe = os.path.dirname(probe)
if not os.path.isdir(parent):
    fail("ENOENT")
if not os.path.lexists(src):
    fail("ENOENT")

real_parent = os.path.realpath(parent)
footprint = [src]
if os.path.isdir(src) and not os.path.islink(src):
    def _walk_err(e):
        fail("ENOENT" if getattr(e, "errno", None) == errno.ENOENT else "EACCES")
    for root, dirs, files in os.walk(src, topdown=True, followlinks=False, onerror=_walk_err):
        for item in (*dirs, *files):
            footprint.append(os.path.join(root, item))
            if len(footprint) > max_entries:
                fail("EINVAL")

for entry in footprint:
    check_pair(entry, os.path.realpath(entry))
    mapped = dst if entry == src else os.path.join(dst, os.path.relpath(entry, src))
    mapped_resolved = os.path.join(real_parent, os.path.relpath(mapped, parent))
    check_pair(mapped, mapped_resolved)

src_name, dst_name = os.path.basename(src), os.path.basename(dst)
if src_name == dst_name:
    sys.exit(0)

def map_err(err):
    if err in (errno.EEXIST, errno.ENOTEMPTY, errno.ENOTDIR, errno.EISDIR):
        fail("EEXIST")
    if err == errno.ENOENT:
        fail("ENOENT")
    if err in (errno.EACCES, errno.EPERM):
        fail("EACCES")
    if err in (errno.ENOSYS, errno.EINVAL, getattr(errno, "ENOTSUP", -1), getattr(errno, "EOPNOTSUPP", -1)):
        fail("EFS_UNSUPPORTED")
    fail("EIO")

if casefold_fs and src_name.casefold() == dst_name.casefold():
    entries = os.listdir(parent)
    if dst_name not in entries and src_name in entries and os.path.lexists(dst):
        if os.path.samestat(os.lstat(src), os.lstat(dst)):
            try:
                os.rename(src, dst)
                sys.exit(0)
            except OSError as exc:
                map_err(exc.errno)

if os.path.lexists(dst):
    fail("EEXIST")

src_b, dst_b = os.fsencode(src), os.fsencode(dst)
done = False
if sys.platform.startswith("linux"):
    libc = ctypes.CDLL(None, use_errno=True)
    fn = getattr(libc, "renameat2", None)
    if fn is not None:
        fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        fn.restype = ctypes.c_int
        ctypes.set_errno(0)
        rc = fn(-100, src_b, -100, dst_b, 1)
        if rc == 0:
            done = True
        else:
            err = ctypes.get_errno()
            if err not in (errno.ENOSYS, errno.EINVAL):
                map_err(err)
    else:
        sc = getattr(libc, "syscall", None)
        nr = linux_sys_nr.get(platform.machine().lower())
        if sc is not None and nr is not None:
            sc.argtypes = [ctypes.c_long, ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
            sc.restype = ctypes.c_long
            ctypes.set_errno(0)
            rc = sc(nr, -100, src_b, -100, dst_b, 1)
            if rc == 0:
                done = True
            else:
                err = ctypes.get_errno()
                if err not in (errno.ENOSYS, errno.EINVAL):
                    map_err(err)
elif sys.platform == "darwin":
    libsystem = ctypes.CDLL(None, use_errno=True)
    fn = getattr(libsystem, "renamex_np", None)
    if fn is not None:
        fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        fn.restype = ctypes.c_int
        ctypes.set_errno(0)
        rc = fn(src_b, dst_b, 0x00000004)
        if rc == 0:
            done = True
        else:
            err = ctypes.get_errno()
            if err not in (errno.ENOSYS, getattr(errno, "ENOTSUP", -1)):
                map_err(err)

if not done:
    fail("EFS_UNSUPPORTED")
""".strip()


def _ssh_rename_payload(source: str, destination: str, remote_home: str) -> str:
    from agent.file_safety import (
        GOOGLE_WORKSPACE_CREDENTIAL_FILES,
        HOME_CREDENTIAL_DIRS,
        HOME_CREDENTIAL_FILES,
        SHELL_RC_FILES,
    )
    from hermes_cli.home_data_layout import (
        HERMES_PROTECTED_SUBPATHS,
        HOME_ENV_FILES,
        PROXY_TOKEN_FILE,
        SECRET_CACHE_STORES,
    )
    from hermes_cli.web_routers.files import (
        _SENSITIVE_MANAGED_DIR_PARTS,
        _SENSITIVE_MANAGED_DIR_SEQUENCES,
        _SENSITIVE_MANAGED_FILE_BASENAMES,
    )

    dir_seqs = [list(seq) for seq in (*_SENSITIVE_MANAGED_DIR_PARTS, *_SENSITIVE_MANAGED_DIR_SEQUENCES)]
    sensitive_files = sorted({*(n.casefold() for n in _SENSITIVE_MANAGED_FILE_BASENAMES), *(n.casefold() for n in HOME_CREDENTIAL_FILES)})
    home_denied_files = [
        ".ssh/config",
        ".ssh/authorized_keys",
        ".ssh/id_rsa",
        ".ssh/id_ed25519",
        *SHELL_RC_FILES,
        *HOME_CREDENTIAL_FILES,
    ]
    hermes_subpaths = [
        *HERMES_PROTECTED_SUBPATHS,
        "state.db-wal",
        "state.db-shm",
        *HOME_ENV_FILES,
        ".anthropic_oauth.json",
        "auth/google_oauth.json",
        *GOOGLE_WORKSPACE_CREDENTIAL_FILES,
        *SECRET_CACHE_STORES,
        PROXY_TOKEN_FILE,
    ]
    return json.dumps(
        {
            "source": source,
            "destination": destination,
            "remote_home": remote_home,
            "sensitive_files": sensitive_files,
            "sensitive_dir_seqs": dir_seqs,
            "home_denied_files": home_denied_files,
            "home_denied_dirs": list(HOME_CREDENTIAL_DIRS),
            "system_denied_files": ["/etc/sudoers", "/etc/passwd", "/etc/shadow"],
            "system_denied_dirs": ["/etc/sudoers.d", "/etc/systemd"],
            "hermes_protected_subpaths": hermes_subpaths,
            "max_entries": 10_000,
        }
    )


_RENAME_PROBE_LOCK = threading.Lock()
_RENAME_PROBES_IN_FLIGHT: set[str] = set()


def _parse_ssh_fs_config(terminal_config: dict[str, Any]) -> _SshFsConfig | None:
    if str(terminal_config.get("backend") or "local").strip().lower() != "ssh":
        return None
    try:
        port = int(terminal_config.get("ssh_port") or 22)
        timeout = int(terminal_config.get("timeout") or 180)
    except (TypeError, ValueError):
        return None
    config = _SshFsConfig(
        host=str(terminal_config.get("ssh_host") or "").strip(),
        user=str(terminal_config.get("ssh_user") or "").strip(),
        port=port,
        key_path=str(terminal_config.get("ssh_key") or "").strip(),
        cwd=str(terminal_config.get("cwd") or "~").strip() or "~",
        timeout=timeout,
    )
    if not config.host or not config.user:
        return None
    return config


def probe_ssh_rename_support_nonblocking(profile_key: str, terminal_config: dict[str, Any]) -> bool | None:
    """Return cached SSH rename support without ever blocking liveness on an SSH dial.

    Returns ``True`` / ``False`` when confirmed, or ``None`` while an asynchronous
    background probe is in flight so clients keep the rename guard active and retry
    shortly rather than caching a cold startup poll as permanent unsupported.
    """
    config = _parse_ssh_fs_config(terminal_config)
    if config is None:
        return False

    with _CACHE_LOCK:
        cached = _BACKENDS.get(profile_key)
        if cached and cached[0] == config and cached[1]._rename_supported is not None:
            return cached[1]._rename_supported

    with _RENAME_PROBE_LOCK:
        if profile_key in _RENAME_PROBES_IN_FLIGHT:
            return None
        _RENAME_PROBES_IN_FLIGHT.add(profile_key)

    terminal_snapshot = dict(terminal_config)

    def _run_probe() -> None:
        try:
            backend = get_ssh_workspace_fs(profile_key, terminal_snapshot)
            if backend is not None:
                backend.supports_rename()
        except SshWorkspaceFsError:
            pass
        finally:
            with _RENAME_PROBE_LOCK:
                _RENAME_PROBES_IN_FLIGHT.discard(profile_key)

    from agent.memory_provider import spawn_context_thread

    spawn_context_thread(_run_probe, name=f"ssh-rename-probe-{profile_key}", daemon=True).start()
    return None


def get_ssh_workspace_fs(profile_key: str, terminal_config: dict[str, Any]) -> SshWorkspaceFs | None:
    """Return a cached adapter when this profile selects the SSH backend."""
    if str(terminal_config.get("backend") or "local").strip().lower() != "ssh":
        return None

    config = _SshFsConfig(
        host=str(terminal_config.get("ssh_host") or "").strip(),
        user=str(terminal_config.get("ssh_user") or "").strip(),
        port=int(terminal_config.get("ssh_port") or 22),
        key_path=str(terminal_config.get("ssh_key") or "").strip(),
        cwd=str(terminal_config.get("cwd") or "~").strip() or "~",
        timeout=int(terminal_config.get("timeout") or 180),
    )
    if not config.host or not config.user:
        raise SshWorkspaceFsError("ECONN", "SSH host and user are required")

    with _lock_for(_DIAL_LOCKS, profile_key):
        with _CACHE_LOCK:
            cached = _BACKENDS.get(profile_key)
            if cached and cached[0] == config:
                return cached[1]
            _BACKENDS.pop(profile_key, None)
        # Close the replaced connection before dialing: the control socket is keyed on
        # user@host:port only, so a dial with new credentials would otherwise ride the old master.
        if cached:
            with _lock_for(_ENDPOINT_LOCKS, _endpoint(cached[0])):
                cached[1]._env.cleanup()
        try:
            with _lock_for(_ENDPOINT_LOCKS, _endpoint(config)):
                env = SSHEnvironment(
                    host=config.host,
                    user=config.user,
                    cwd=config.cwd,
                    timeout=config.timeout,
                    port=config.port,
                    key_path=config.key_path,
                    sync_files=False,
                    # Workspace file-panel commands/probes run outside agent turns and never need
                    # terminal.env_passthrough secrets (which fail closed unscoped under multiplex).
                    passthrough_env=False,
                )
        except Exception as exc:
            raise SshWorkspaceFsError("ECONN", "Could not connect to the SSH workspace") from exc
        backend = SshWorkspaceFs(env)
        with _CACHE_LOCK:
            _BACKENDS[profile_key] = (config, backend)
        return backend
