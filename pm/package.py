"""Package definitions: what a package IS. No versions, no hashes — those
live in lock.json, written by `pm lock`."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Optional

from pm.filesystem import native

if TYPE_CHECKING:
    from pm.store import Store


def denied_store_entry(exc: BaseException, root: Path) -> Optional[Path]:
    """The store entry under *root* that *exc* was refused on, when this user cannot even list it.

    An elevated (Administrator) install can publish an entry whose permissions name no entry for
    the user at all (#126860): every later rename, read or launch by the user is refused, however
    often it is retried. A file another process holds open still lists, so this tells the two apart.
    """
    if not isinstance(exc, PermissionError):
        return None
    base = Path(native(root))
    for name in (exc.filename, exc.filename2):
        if not name:
            continue
        try:
            first = Path(native(name)).relative_to(base).parts[:1]
        except ValueError:
            continue
        if not first:
            continue
        entry = Path(root) / first[0]
        try:
            os.listdir(entry)
        except PermissionError:
            return entry
        except OSError:
            continue
    return None


_POWERSHELL_SINGLE_QUOTES = "'\u2018\u2019\u201a\u201b"
_NTSTATUS_CODE_INTEGRITY_BLOCKED = 0xC0E90002
_NTSTATUS_CODE_INTEGRITY_BLOCKED_SIGNED = _NTSTATUS_CODE_INTEGRITY_BLOCKED - (1 << 32)
_APP_CONTROL_REMEDY = (
    "Windows Smart App Control or an Application Control policy blocked this executable "
    "or one of its DLLs; update to a Hermes release that ships a signed runtime instead "
    "of retrying the same download (see https://aka.ms/smartappcontrol)"
)


def application_control_remedy(target: str, reason: str) -> str:
    """Actionable remedy when Windows Smart App Control blocks a staged binary or DLL."""
    if not target.startswith("win32-"):
        return ""
    lower = reason.lower()
    if any(marker in lower for marker in (
        "winerror 4551",
        "os error 4551",
        "0xc0e90002",
        f"exited {_NTSTATUS_CODE_INTEGRITY_BLOCKED}",
        f"exited {_NTSTATUS_CODE_INTEGRITY_BLOCKED_SIGNED}",
    )):
        return _APP_CONTROL_REMEDY
    return ""


def denied_entry_remedy(entry: Path) -> str:
    """The one step that gives this user back an entry they are locked out of."""
    if os.name == "nt":
        # A single-quoted PowerShell literal, so a `$` or backtick in the path reaches icacls as is.
        # PowerShell ends that literal at any quote-class character (O’Neil), and reads one doubled
        # as itself.
        quoted = "'" + "".join(c * 2 if c in _POWERSHELL_SINGLE_QUOTES else c for c in native(entry)) + "'"
        return (f'open PowerShell with "Run as administrator" and run: icacls {quoted} /reset /t /c /q '
                "(it gives the entry the tools folder's permissions back), then run the command again")
    return f"give this user read access to {native(entry)} again (chown/chmod), then run the command again"


class InstallError(RuntimeError):
    def __init__(self, package: str, cause: str, remedy: str = ""):
        self.package = package
        self.cause = cause
        self.remedy = remedy or "retry, or run `hermes pm doctor`"
        super().__init__(f"{package}: {cause} — {self.remedy}")


def probe_base_env() -> dict[str, str]:
    """Native version checks need host paths and locale, not the calling session."""
    names = (
        "PATH", "HOME", "TMPDIR", "TMP", "TEMP", "LANG", "LC_ALL", "LC_CTYPE", "TZ",
        "SYSTEMROOT", "WINDIR", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "COMSPEC", "PATHEXT",
    )
    return {name: os.environ[name] for name in names if name in os.environ}


def compose_env(diffs: list[dict], base: Optional[dict] = None) -> dict[str, str]:
    """Dependents win over their dependencies for every key: diffs arrive
    deps-first, later ones take precedence — npm's pinned shim must shadow
    the npm bundled inside node, and a package's exports beat inherited env.
    'PATH' values are lists of dirs, prepended.

    Diff values are paths under a store root, which PM spells extended-length
    on Windows; a child environment gets their ordinary spelling."""
    env = dict(os.environ if base is None else base)
    path_dirs: list[str] = []
    for diff in reversed(diffs):
        for key, value in diff.items():
            if key == "PATH":
                dirs = value if isinstance(value, list) else [value]
                path_dirs.extend(native(d) for d in dirs if native(d) not in path_dirs)
    for diff in diffs:
        for key, value in diff.items():
            if key != "PATH":
                env[key] = native(str(value))
    if path_dirs:
        key = next((k for k in env if k.upper() == "PATH"), "PATH")
        existing = env.get(key, "")
        prefix = os.pathsep.join(path_dirs)
        env[key] = f"{prefix}{os.pathsep}{existing}" if existing else prefix
    return env


class Package:
    """Subclass and register. Declarative for the common case; override
    fetch_url()/unpack()/stage()/verify()/env()/migrate() for the rest.

    name: unique id.
    deps: packages installed before this one.
    optional: not part of the root closure; installed on demand.
    default: an optional package the default install also carries (installers,
        bare `pm install`, `hermes update`) unless the user declined it
        (pm/defaults.py). It stays optional: a failed download warns instead of
        failing the install, and its absence never blocks PATH activation.
    internal: tooling PM uses inside install/build steps — never on PATH
        and never selected as an application root. Dependencies and explicit
        build requests can select it. node/npm are shipped runtime tools
        (TUI, plugins), not install machinery.
    on_path: contributes PATH dirs.
    url: template with {version} and {target} holes. override fetch_url()
        when a platform needs a completely different url.
    gaps: targets this package does NOT exist for, with the reason
        (upstream ships no artifact). Everything else is available.
    on_demand: targets where a package that is otherwise required is optional,
        with the reason. It stays available there; nothing requires it up front.
    build_only: a build-stage tool the sealed runtime images deliberately ship
        without: optional on a sealed install, so drift, doctor and the
        tool-publish step before a venv sync never owe it there.
    """

    name: str = ""
    deps: tuple[str, ...] = ()
    optional: bool = False
    default: bool = False
    internal: bool = False
    on_path: bool = True
    url: str = ""
    gaps: dict[str, str] = {}
    on_demand: dict[str, str] = {}
    build_only: bool = False
    # How the lockfile `version` field labels this package for `pm update`:
    #   "semver" — one shared version across targets (node 26.7.0, uv 0.12.3).
    #   "minor"  — the version label is major.minor; each target's exact
    #              patch lives in ITS artifact urls (ffmpeg's posix vs win32
    #              builds have no shared release cadence).
    version_style: str = "semver"
    # Targets where this package's binary is the x64 build run under
    # Windows ARM64 built-in emulation (no native arm64 artifact exists).
    # The arch guard accepts the x64 PE on these targets.
    emulated_arch_targets: frozenset[str] = frozenset()

    minimum_glibc: dict[str, tuple[int, int]] = {}

    def host_abi_reason(self, target: str, glibc: tuple[int, ...]) -> str | None:
        """Execution eligibility given host ABI facts, independent of pin availability."""
        floor = self.minimum_glibc.get(target)
        if floor is None or glibc >= floor:
            return None
        version = ".".join(map(str, glibc))
        return f"{self.name} requires glibc >= {floor[0]}.{floor[1]} on {target} (host has {version})"

    def native_abi_reason(self, target: str) -> str | None:
        from pm.store import current_target

        if target not in self.minimum_glibc or target != current_target():
            return None
        try:
            libc, _, version = (os.confstr("CS_GNU_LIBC_VERSION") or "").partition(" ")
            parts = version.split(".")
            if libc != "glibc" or len(parts) < 2 or not all(part.isdecimal() for part in parts):
                raise ValueError(f"unexpected libc version: {libc} {version}")
            return self.host_abi_reason(target, tuple(map(int, parts)))
        except (OSError, ValueError) as exc:
            return f"cannot determine host glibc version: {exc}"

    def missing_reason(self, target: str) -> Optional[str]:
        return self.gaps.get(target)

    def is_optional(self, target: str) -> bool:
        from pm.install import sealed  # install imports this module

        return self.optional or target in self.on_demand or (self.build_only and sealed())

    def latest_versions(self, target: str, locked: Optional[str] = None) -> list[str]:
        """Newest-first candidate versions for `target` — the "how do I find
        latest" hook for `hermes pm update`. Empty list = this package has
        no auto-update source (chromium is bumped by hand with
        `hermes pm lock --bump`; venv is a state).

        Subclasses resolve their upstream's real release index here; the
        update driver intersects across targets (per version_style) and
        only ever pins a version every relevant target can serve. ``locked``
        is the current lockfile version when the resolver needs it (python
        keeps its minor line and takes patch/build identity from the asset)."""
        return []


    def fetch_url(self, version: str, target: str) -> str:
        if not self.url:
            raise InstallError(self.name, "package has no download url")
        return self.url.format(version=version, target=target)

    def fetch_urls(self, version: str, target: str) -> list[str]:
        """Every archive this target is built from, in extraction order.
        Almost every package is one archive; override this (instead of
        fetch_url) when upstream splits a runtime across downloads that
        have to land in one directory."""
        return [self.fetch_url(version, target)]

    def store_entry(self, version: str, target: str) -> str:
        return f"{self.name}-{version}-{target}"

    def known_sha256(self, version: str, url: str) -> Optional[str]:
        """A digest the upstream already publishes, so `pm lock` does not
        have to stream the artifact to learn it. Override where a release
        API serves digests (GitHub's does); returning None means hash it."""
        return None

    def unpack(self, archive: Path, staged: Path, target: str) -> None:
        """Turn the verified archive into the staged tree. Default: extract.
        Override for self-extractors or install-style unpacks (npm).

        Called once per artifact; extract() empties its destination, so a
        multi-archive package receives each later archive in a scratch dir
        that pm merges into the staged tree.
        """
        from pm.store import extract

        extract(archive, staged)

    def stage(self, store: Store, staged: Path, version: str, target: str) -> None:
        """Post-unpack fixups inside the scratch dir. Default: nothing."""

    def binary(self, entry: Path, target: str) -> Optional[Path]:
        return None

    def companion(self, entry: Path, target: str) -> Optional[Path]:
        """A paired launcher that must exist beside ``binary()``, or None.

        npm's npx is the case that matters: deleting that sibling used to
        leave the managed install looking healthy.
        """
        return None

    def verify(self, entry: Path, target: str) -> str:
        """Return '' when the entry is usable on target, else why not.
        Every subclass check (probe, marker) must keep this shape: '' is
        the verified answer, anything else is the diagnosis."""
        binary = self.binary(entry, target)
        if binary is None:
            return ""
        return self._binary_reason(binary, entry, target)

    def repair_staged_verification(self, entry: Path, target: str, reason: str) -> tuple[str, str]:
        """Install-time remediation for a failed staged verification.

        verify() is also used by read-only inspection paths such as
        hermes pm doctor and must stay side-effect free. The installer
        calls this hook only after a freshly staged entry fails verification.
        Return (remaining reason, remedy): an empty reason when remediation
        made the staged entry usable; an empty remedy keeps InstallError's.
        """
        return reason, application_control_remedy(target, reason)

    def _binary_reason(self, binary: Path, entry: Path, target: str) -> str:
        """'' when the binary is present and arch-plausible on target."""
        if not binary.is_file():
            return _missing_reason(binary, entry)
        if machine_matches_binary(binary, target) is False and target not in self.emulated_arch_targets:
            return f"{binary.name} is not a {target} binary"
        return ""

    def env(self, entry: Path, target: str) -> dict:
        diff: dict = {}
        if self.on_path:
            binary = self.binary(entry, target)
            if binary is not None:
                diff["PATH"] = [str(binary.parent)]
        return diff


class DebPackage(Package):
    """A .deb artifact staged by ar+tar extraction (never dpkg, never
    executing package content on the host).

    For cross-target interpreter/runtime .debs (Termux's bionic python):
    the staged binaries cannot exec on the host that stages them, so
    verify() is FILE EVIDENCE -- the control stanza carried inside the
    .deb (Package + Version) must match the pin. Digest verification of
    the downloaded bytes happens in the store, as for every package.

    unpack() pulls data.tar out of the ar container and hands it to
    pm.store.extract_tar, the one containment policy for every PM tarball
    (symlinks allowed with in-root targets; devices/fifos refused).
    """

    # The control field this package's .deb must declare as its name
    # (defaults to the package's own name).
    deb_package: str = ""
    # Where the staged tree keeps the payload: Termux .debs carry the
    # full $PREFIX path, data/data/com.termux/files/usr. Overridable.
    prefix_rel: str = "data/data/com.termux/files/usr"

    def unpack(self, archive: Path, staged: Path, target: str) -> None:
        unpack_deb(self.name, archive, staged)

    def verify(self, entry: Path, target: str) -> str:
        """'' when the staged tree is plausible on target: the expected
        main binary is present. No exec (cross-target), no arch probe --
        the digest already proved the bytes."""
        expected = entry / self.prefix_rel / self.main_rel(target)
        if not expected.is_file() and not expected.is_symlink():
            return f"{expected.relative_to(entry)} missing under {native(entry)}"
        return ""

    def main_rel(self, target: str) -> str:
        raise NotImplementedError


def deb_data_tar(name: str, archive: Path) -> bytes:
    """A .deb's data.tar, ready for tarfile. Ubuntu compresses it with zstd
    (default since 21.10), decompressed here with the stdlib module PM's
    3.14 runtime carries; lzma (the pre-xz format) is refused."""
    raw = archive.read_bytes()
    if raw[:8] != b"!<arch>\n":
        raise InstallError(name, f"not an ar archive: {archive.name}")
    offset = 8
    while offset + 60 <= len(raw):
        hdr = raw[offset:offset + 60]
        member = hdr[0:16].decode("ascii", "replace").rstrip()
        try:
            size = int(hdr[48:58].decode("ascii", "replace").strip())
        except ValueError:
            raise InstallError(name, f"bad ar member size in {archive.name}")
        start = offset + 60
        data = raw[start:start + size]
        if member.startswith("data.tar"):
            if member.endswith(".lzma"):
                raise InstallError(name, f"unsupported data compression {member} in {archive.name}")
            if member.endswith(".zst"):
                try:
                    from compression import zstd
                except ImportError:
                    raise InstallError(name, f"{member} in {archive.name} needs Python 3.14+ (zstd)")
                return zstd.decompress(data)
            return data
        offset = start + size + (size % 2)
    raise InstallError(name, f"no data.tar member in {archive.name}")


def unpack_deb(name: str, archive: Path, staged: Path) -> None:
    """Stage a .deb by ar+tar extraction: never dpkg, never package scripts.
    The tar goes through pm.store.extract_tar, the one containment policy for
    every PM tarball (symlinks allowed with in-root targets; devices/fifos refused)."""
    _untar_deb_payload(name, deb_data_tar(name, archive), staged)


def _untar_deb_payload(name: str, payload: bytes, staged: Path) -> None:
    import io
    import stat as stat_mod
    import tarfile

    from pm.store import extract_tar

    try:
        extract_tar(io.BytesIO(payload), staged)
    except tarfile.FilterError as exc:
        member = exc.tarinfo.name if exc.tarinfo is not None else "?"
        raise InstallError(name, f"unsafe member {member!r}: {exc}") from exc
    real_staged = os.path.realpath(staged)
    # Termux debs carry owner-only modes across the whole tree (700 on
    # binaries n libs, 600 on stdlib .py files) -- postinst would
    # normalize on a real phone, but pm extracts without postinst, and
    # any uid-hostile mode breaks non-owner consumers: the dynamic
    # linker cannot read a 700 lib, the interpreter cannot read a 600
    # encoding module. Normalize EVERYTHING: a+r on all regular files,
    # a+X on anything that was executable. The deb's bytes are pinned
    # by digest; modes are not part of the pin. Symlinks are skipped:
    # chmod through one would follow it outside the staged tree.
    for root, dirs, files in os.walk(staged):
        dirs[:] = [d for d in dirs if not (Path(root) / d).is_symlink()]
        for file_name in files:
            f = Path(root) / file_name
            try:
                mode = f.lstat().st_mode
            except OSError:
                continue
            if stat_mod.S_ISLNK(mode):
                continue
            if not os.path.realpath(f).startswith(real_staged + os.sep):
                continue
            wanted = 0o644 | (0o111 if mode & 0o111 else 0)
            try:
                f.chmod(wanted)
            except OSError:
                # Best effort by design: a file we cannot chmod keeps its
                # extracted mode, and verify() still judges the tree.
                continue


class StatePackage(Package):
    """A package that is a STATE of this install (the python venv), not a
    store entry. Verified by comparing a stamp; made true by apply()."""

    on_path = False

    def expected_stamp(self, extras: list[str]) -> str:
        raise NotImplementedError

    def apply(self, extras: list[str], *, explicit: bool = False) -> None:
        raise NotImplementedError


def machine_matches_binary(binary: Path, target: str) -> Optional[bool]:
    """Does this executable's architecture match the target? Reads the
    PE/ELF/Mach-O header directly. None = unknown format (scripts, shims),
    which is not a mismatch."""
    import struct

    arch = target.split("-")[1]
    try:
        with open(binary, "rb") as f:
            head = f.read(64)
            if head[:2] == b"MZ":
                f.seek(int.from_bytes(head[60:64], "little"))
                sig = f.read(6)
                if sig[:4] != b"PE\0\0":
                    return None
                machine = int.from_bytes(sig[4:6], "little")
                return machine == {"x64": 0x8664, "arm64": 0xAA64}.get(arch)
            if head[:4] == b"\x7fELF":
                machine = int.from_bytes(head[18:20], "little")
                return machine == {"x64": 0x3E, "arm64": 0xB7}.get(arch)
            if head[:4] in (b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf"):
                cpu = struct.unpack("<I", head[4:8])[0]
                return cpu == {"x64": 0x01000007, "arm64": 0x0100000C}.get(arch)
            if head[:4] in (b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca"):
                return True  # universal binary carries both
    except OSError:
        return None
    return None


def _entry_listing(entry: Path, limit: int = 12) -> str:
    """Top-level names of a store entry, for verification diagnoses."""
    if not entry.is_dir():
        return "store entry does not exist"
    names = sorted(p.name for p in entry.iterdir())
    shown = ", ".join(names[:limit])
    if len(names) > limit:
        shown += f", … ({len(names)} entries)"
    return shown


def _missing_reason(binary: Path, entry: Path) -> str:
    """Why a package's expected binary is not where it should be — the
    diagnosis that tells you whether the pin's layout is wrong."""
    try:
        listing = _entry_listing(entry)
    except PermissionError as exc:
        return _locked_out_reason(binary, entry, exc)
    return f"{binary.relative_to(entry).as_posix()} missing under {native(entry)}; {listing}"


def _absent_reason(path: Path, entry: Path, absent: str) -> str:
    """*absent* for a file ``is_file()`` did not find, unless this user cannot open *entry* at all."""
    try:
        os.listdir(entry)
    except PermissionError as exc:
        return _locked_out_reason(path, entry, exc)
    except OSError:
        pass  # no entry at all: the file is simply absent
    return absent


def _locked_out_reason(path: Path, entry: Path, exc: PermissionError) -> str:
    # is_file() reads an unlistable entry as absent. That entry is unverifiable, not missing:
    # on Windows it is typically one published from an elevated session (#126860), which a
    # plain reinstall cannot replace either.
    rel = path.relative_to(entry).as_posix()
    return f"cannot verify {rel}: this user cannot open {native(entry)} ({exc.strerror or exc}); {denied_entry_remedy(entry)}"


def _probe_reason(binary: Path, proc: subprocess.CompletedProcess) -> str:
    """Why a --version probe failed: the exit code plus output tail."""
    out = (proc.stdout or b"") + (proc.stderr or b"")
    tail = out.decode(errors="replace").strip()[-300:]
    hint = (
        " (0xC0E90002: blocked by Windows Smart App Control / Application Control)"
        if proc.returncode in (_NTSTATUS_CODE_INTEGRITY_BLOCKED, _NTSTATUS_CODE_INTEGRITY_BLOCKED_SIGNED)
        else ""
    )
    return f"{native(binary)} --version exited {proc.returncode}{hint}" + (f": {tail}" if tail else "")


class Runner:
    """What ensure() hands back: a composed environment and a run mirror."""

    def __init__(self, name: str, env: dict[str, str]):
        self.name = name
        self.env = env

    def run(self, cmd, **kwargs) -> subprocess.CompletedProcess:
        kwargs.setdefault("env", self.env)
        return subprocess.run(cmd, **kwargs)  # noqa: PLW1510 -- forwarding wrapper: callers pass subprocess kwargs via **kwargs (check may arrive through it); an explicit check=False would raise TypeError
