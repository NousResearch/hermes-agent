"""Model-provider plugins under ``plugins.isolation: host``.

Model-provider discovery runs while ``hermes_cli.config`` / ``hermes_cli.auth`` are still importing,
so it must not start the plugin host (building the host's environment imports those same modules).
Profile DATA therefore comes from a one-shot, credential-free extraction
(``plugin_host_child --extract-profiles``), cached under the profile home by the plugin's file
fingerprint. Overridden methods and callable fields run later in the profile's plugin host, addressed
by (plugin dir, profile name, attribute) so they survive host restarts.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import os
import subprocess
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List

from hermes_cli.plugin_host_wire import Opaque, PluginHostUnavailable, decode, signature_from
from hermes_cli._startup_fast import project_root_str

if TYPE_CHECKING:
    from hermes_cli.plugins_manifest import PluginManifest

logger = logging.getLogger(__name__)

_EXTRACT_TIMEOUT_SECS = 60.0
_CACHE_VERSION = 3


def load_hosted_profiles(plugin_dir: Path, module_name: str, *, archive: HostedRevision | None = None) -> tuple[list[Any], dict[str, str]]:
    """ProviderProfile proxies for a model-provider plugin whose code runs in the plugin host, plus
    ``{profile name: reason}`` for its profiles that cannot cross the host boundary (the caller
    refuses those under ``plugins.isolation: host``)."""
    from providers.base import ProviderProfile
    # One address for the extraction and the proxies, taken first: a profile link repointed while the extraction
    # runs would otherwise pair one installation's profiles with another directory's copy of the path.
    address = _host_address(Path(plugin_dir))
    manifest = _loaded_manifest(Path(address), archive)  # one identity for the life of the proxies
    payload = _cached_extraction(Path(address), module_name, archive)
    if payload.get("error"):
        raise PluginHostUnavailable(str(payload["error"]))
    entries = payload.get("profiles") or []
    in_process = {str(e["name"]): str(e["in_process"]) for e in entries if e.get("in_process")}
    hosted = [_profile_proxy(ProviderProfile, address, module_name, e, manifest, archive=archive)
              for e in entries if not e.get("in_process")]
    return hosted, in_process


def _loaded_manifest(plugin_dir: Path, archive: HostedRevision | None) -> PluginManifest | None:
    """The package's manifest, or None: a plugin that only calls ``register_provider`` loads without a valid one."""
    from hermes_cli.plugin_sdk.services import model_manifest
    try:
        return model_manifest(plugin_dir, frozen=archive._sources) if archive else model_manifest(plugin_dir)
    except ValueError:
        return None


def _host_address(plugin_dir: Path) -> str:
    """Where the host loads *plugin_dir* from: the profile home's own spelling resolved, so the address
    outlives a rename of the link the profile was opened by, and the plugin's path below it as installed, so
    a plugin installed as a link and then removed stays removed."""
    from hermes_constants import get_hermes_home
    home = get_hermes_home()
    try:
        return str(Path(os.path.realpath(home)) / plugin_dir.relative_to(home))
    except ValueError:  # not under the home (a project plugin): as given
        return str(plugin_dir)


def is_hosted_profile(profile: Any) -> bool:
    """True for a profile proxy whose code runs in the plugin host."""
    return type(profile).__module__ == __name__


def _fingerprint(plugin_dir: Path) -> str:
    """Files' metadata only, for a tree with links or special files, which HostedRevision cannot freeze."""
    digest = hashlib.sha256(f"{_CACHE_VERSION}|{sys.executable}".encode())
    try:
        from hermes_cli import __version__
        digest.update(str(__version__).encode())
    except Exception:
        pass
    for path in sorted(plugin_dir.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or ".git" in path.parts:
            continue
        stat = path.stat()
        digest.update(f"{path.relative_to(plugin_dir)}|{stat.st_size}|{stat.st_mtime_ns}".encode())
    return digest.hexdigest()


class HostedRevision:
    """Pin Python and manifests for a held proxy. Other resources are copied on first use. If they changed by
    then, unchanged code takes them as they are now; changed code aborts the call to avoid mixing revisions.
    """

    def __init__(self, directory: Path):
        import stat
        from hermes_cli import __version__
        from hermes_cli.plugins_revision import _MANIFESTS, UnfreezablePluginLayout
        from providers.plugin_reload import _SKIP_DIRS

        self._address: str | None = None
        self._served_by: int | None = None  # the host process that has this revision loaded
        self._directory = directory
        self._sources: dict[Path, bytes] = {}
        self._resources: dict[Path, os.stat_result] = {}
        digest = hashlib.sha256(f"{_CACHE_VERSION}|{sys.executable}|{__version__}".encode())
        for root, dirs, files in os.walk(directory, onerror=self._unreadable):
            dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
            for name in dirs:
                path = Path(root, name)
                if path.is_symlink() or (hasattr(os.path, "isjunction") and os.path.isjunction(path)):
                    raise UnfreezablePluginLayout(f"Cannot freeze linked provider directory: {path}")
            for name in sorted(files):
                path = Path(root, name)
                info = path.lstat()
                if not stat.S_ISREG(info.st_mode):
                    raise UnfreezablePluginLayout(f"Cannot freeze provider file: {path}")
                relative = path.relative_to(directory)
                if name.endswith(".py") or name in _MANIFESTS:
                    body = self._sources[relative] = path.read_bytes()
                else:
                    # Defer large files until cold extraction or the first RPC on a cache hit.
                    self._resources[relative] = info
                    body = self._identity(info)
                digest.update(os.fsencode(relative) + b"\0" + hashlib.sha256(body).digest())
        self.digest = digest.hexdigest()

    @staticmethod
    def _identity(info: os.stat_result) -> bytes:
        return f"{info.st_mode}:{info.st_size}:{info.st_ino}:{info.st_mtime_ns}:{info.st_ctime_ns}".encode()

    @staticmethod
    def _unreadable(error: OSError) -> None:
        raise error

    def _restore(self, root: Path) -> None:
        import shutil

        for relative, body in self._sources.items():
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(body)
        for relative, expected in self._resources.items():
            source, target = self._directory / relative, root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if self._identity(source.lstat()) != self._identity(expected):
                raise OSError(f"Provider resource changed before first call: {relative}")
            shutil.copy2(source, target)
            if self._identity(source.lstat()) != self._identity(expected):
                raise OSError(f"Provider resource changed during first call: {relative}")

    def extract(self, directory: Path, module_name: str) -> dict[str, Any]:
        # Only cold caches execute plugin code. Disk can change and roll back while
        # the child runs, so comparing fingerprints around extraction is insufficient.
        source = Path(self.for_call(str(directory), module_name))
        if self._address is not None:
            return _extract(source, module_name)
        # Read-only runtime. Never cache a payload obtained from the mutable fallback.
        import tempfile

        with tempfile.TemporaryDirectory() as scratch:
            target = Path(scratch) / directory.name
            self._restore(target)
            return _extract(target, module_name)

    def call(self, host: Any, directory: str, module_name: str, *request: Any) -> Any:
        """Run one profile call. A host that has not loaded this revision yet must find the plugin still
        installed: the private copy outlives an uninstall, and a restarted host may not revive it."""
        if not (host.alive and host.pid == self._served_by) and not Path(directory).is_dir():
            raise FileNotFoundError(f"Plugin is no longer installed: {Path(directory) / '__init__.py'}")
        value = host.profile_call(self.for_call(directory, module_name), module_name, *request,
                                  installed=Path(directory))
        self._served_by = host.pid
        return value

    def for_call(self, directory: str, module_name: str) -> str:
        """Freeze once per proxy generation. Concurrent first calls use the same atomic rename."""
        from providers.plugin_reload import _snapshot

        if self._address is None:
            path = Path(directory)
            try:
                self._address = str(_snapshot(path, module_name, self._restore))
            except OSError:
                current = HostedRevision(path)
                if current._sources != self._sources:
                    raise
                # Same code, so this is the plugin's own data (a cache file), not another release.
                self._resources = current._resources
                try:
                    self._address = str(_snapshot(path, module_name, self._restore))
                except OSError:
                    return directory  # read-only runtime, and the directory holds this code; never cache the mutable path
        return self._address


def _cache_file(plugin_dir: Path) -> Path:
    from hermes_constants import get_hermes_home
    # Keyed by the full path too: a user and a project plugin may share a directory name.
    path_key = hashlib.sha256(str(plugin_dir.resolve()).encode("utf-8")).hexdigest()[:12]
    return get_hermes_home() / "cache" / "plugin_host" / "model-providers" / f"{plugin_dir.name}-{path_key}.json"


def forget_hosted_profiles(plugin_dir: Path) -> None:
    """Drop the cached extraction of a plugin the bound home no longer loads: its next load imports it again."""
    _cache_file(Path(_host_address(plugin_dir))).unlink(missing_ok=True)


def _cached_extraction(plugin_dir: Path, module_name: str, archive: HostedRevision | None = None) -> dict[str, Any]:
    from hermes_constants import mkdir_under_hermes_home
    cache = _cache_file(plugin_dir)
    fingerprint = archive.digest if archive is not None else _fingerprint(plugin_dir)
    try:
        cached = json.loads(cache.read_text(encoding="utf-8-sig"))
        if cached.get("fingerprint") == fingerprint and cached.get("module_name") == module_name:
            return cached["payload"]
    except (OSError, ValueError, KeyError):
        pass
    payload = archive.extract(plugin_dir, module_name) if archive else _extract(plugin_dir, module_name)
    if not payload.get("error"):
        try:  # a cache: a deleted or renamed profile home skips it instead of coming back
            mkdir_under_hermes_home(cache.parent)
        except FileNotFoundError:
            return payload
        tmp = cache.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"fingerprint": fingerprint, "module_name": module_name,
                                   "payload": payload}), encoding="utf-8")
        os.replace(tmp, cache)
    return payload


def _extract(plugin_dir: Path, module_name: str) -> dict[str, Any]:
    """Import the plugin in a throwaway host process with no credentials and read its profiles."""
    from hermes_cli.plugin_isolation import HOST_PROCESS_ENV, extraction_launcher, home_moved_refusal
    from hermes_constants import get_hermes_home
    repo_root = project_root_str()
    # Absolute: the child starts in the home, so a relative HERMES_HOME or plugin dir would resolve twice.
    # Links kept: a marked profile whose directory is a link out of the Hermes root is found by its name only.
    home = str(get_hermes_home().absolute())
    if (moved := home_moved_refusal(Path(home))) is not None:
        return {"error": moved}
    env = {key: os.environ[key] for key in ("PATH", "LANG", "LC_ALL", "TZ", "SYSTEMROOT") if key in os.environ}
    # Windows resolves Path.home() from USERPROFILE, never HOME: without it the child cannot start.
    env.update(HOME=str(Path.home()), USERPROFILE=str(Path.home()), HERMES_HOME=home,
               PYTHONPATH=repo_root,
               **{HOST_PROCESS_ENV: "1"})
    # -P and a trusted cwd: ``-m`` otherwise puts the launch directory ahead of PYTHONPATH, so a
    # ``hermes_cli/`` package in the directory Hermes was started from would run instead of ours.
    argv = [*extraction_launcher(Path(home)), sys.executable, "-P", "-m", "hermes_cli.plugin_host_child",
            "--extract-profiles", str(plugin_dir.resolve()), module_name]
    if (moved := home_moved_refusal(Path(home))) is not None:  # the launcher was read through the name too
        return {"error": moved}
    try:
        done = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, env=env,
                              cwd=home, timeout=_EXTRACT_TIMEOUT_SECS, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error": f"profile extraction failed: {exc}"}
    try:
        return json.loads(done.stdout.decode("utf-8"))
    except ValueError:
        tail = done.stderr.decode("utf-8", "replace").strip().splitlines()[-3:]
        return {"error": f"profile extraction exited {done.returncode}: {' | '.join(tail)}"}


def wire_result(attr: str, value: Any) -> Any:
    """*value*, returned by profile method *attr* in the host, as plain data :func:`native_result`
    rebuilds: a price's Decimal amount and a usage snapshot's datetimes do not cross the wire."""
    from agent.account_usage import AccountUsageSnapshot
    from agent.usage_pricing import CostResult
    from hermes_sdk.models import AccountUsage
    from providers.model import cost_result, usage_snapshot
    if attr == "get_usage_cost" and isinstance(value, Mapping):
        value = cost_result(value)
    elif attr == "fetch_account_usage" and isinstance(value, AccountUsage):
        value = usage_snapshot("", value)  # native_result names the profile that was asked
    if attr == "get_usage_cost" and isinstance(value, CostResult):
        return {"amount_usd": None if value.amount_usd is None else str(value.amount_usd), "status": value.status,
                "source": value.source, "label": value.label, "fetched_at": _stamp(value.fetched_at),
                "pricing_version": value.pricing_version, "notes": list(value.notes),
                "breakdown": [[kind, str(dollars)] for kind, dollars in value.breakdown]}
    if attr == "fetch_account_usage" and isinstance(value, AccountUsageSnapshot):
        windows = [{"label": w.label, "used_percent": w.used_percent, "reset_at": _stamp(w.reset_at),
                    "detail": w.detail, "scope": w.scope} for w in value.windows]
        return {"provider": value.provider, "source": value.source, "fetched_at": _stamp(value.fetched_at),
                "title": value.title, "plan": value.plan, "windows": windows, "details": list(value.details),
                "unavailable_reason": value.unavailable_reason, "identity": value.identity, "raw": value.raw,
                "usage_window": value.usage_window, "model_shares": [list(share) for share in value.model_shares]}
    return value


def native_result(attr: str, value: Any, profile: str = "") -> Any:
    """The price, usage snapshot or request-field pair *attr* of *profile* returned in the host, as the type
    Hermes' callers read."""
    from decimal import Decimal
    from agent.account_usage import AccountUsageSnapshot, AccountUsageWindow
    from agent.usage_pricing import CostResult
    if attr == "build_api_kwargs_extras" and isinstance(value, list) and len(value) == 2:
        return tuple(value)
    if type(value) is not dict:
        return value
    if attr == "get_usage_cost":
        amount = value["amount_usd"]
        return CostResult(amount_usd=None if amount is None else Decimal(amount), status=value["status"],
                          source=value["source"], label=value["label"], fetched_at=_moment(value["fetched_at"]),
                          pricing_version=value["pricing_version"], notes=tuple(value["notes"]),
                          breakdown=tuple((kind, Decimal(dollars)) for kind, dollars in value["breakdown"]))
    if attr == "fetch_account_usage":
        windows = tuple(AccountUsageWindow(label=w["label"], used_percent=w["used_percent"],
                                           reset_at=_moment(w["reset_at"]), detail=w["detail"], scope=w["scope"])
                        for w in value["windows"])
        named = value["provider"]
        return AccountUsageSnapshot(
            provider=named or profile, source=value["source"] if named else f"plugin:{profile}", fetched_at=_moment(value["fetched_at"]),
            title=value["title"], plan=value["plan"], windows=windows, details=tuple(value["details"]),
            unavailable_reason=value["unavailable_reason"], identity=value["identity"], raw=value["raw"],
            usage_window=value["usage_window"], model_shares=tuple(tuple(share) for share in value["model_shares"]))
    return value


def _stamp(moment: datetime | None) -> float | None:
    return None if moment is None else moment.timestamp()


def _moment(stamp: Any) -> Any:
    return None if stamp is None else datetime.fromtimestamp(stamp, UTC)


def _host_call(plugin_dir: str, module_name: str, profile: str, attr: str,
               manifest: PluginManifest | None, archive: HostedRevision | None) -> Callable[..., Any]:
    def call(*args: Any, **kwargs: Any) -> Any:
        from hermes_cli.plugin_isolation import user_plugin_host
        host = user_plugin_host()
        if host is None:
            raise PluginHostUnavailable("plugins.isolation is no longer 'host'; restart Hermes")
        request = (profile, attr, args, kwargs, manifest)
        value = (archive.call(host, plugin_dir, module_name, *request) if archive
                 else host.profile_call(plugin_dir, module_name, *request))
        return native_result(attr, value, profile)
    return call


def _profile_proxy(base: type, plugin_dir: str, module_name: str, entry: dict[str, Any],
                   manifest: PluginManifest | None = None, *, archive: HostedRevision | None = None) -> Any:
    name = str(entry["name"])
    namespace: dict[str, Any] = {"__module__": __name__,
                                 "__repr__": lambda self_: f"<plugin-host profile {name!r}>"}
    fields = {key: decode(value) for key, value in (entry.get("fields") or {}).items()}
    temperature = fields.get("fixed_temperature")
    if isinstance(temperature, Opaque) and temperature.type_name == "object":
        from providers.base import OMIT_TEMPERATURE

        fields["fixed_temperature"] = OMIT_TEMPERATURE  # a bare ``object()``: callers compare it by identity
    if fields.get("acp_options") is not None:
        from hermes_cli.plugin_sdk.services import ProfileModelHost, model_manifest
        from providers.model import AcpOptions

        fields["acp_options"] = AcpOptions(**fields["acp_options"])
        if manifest is None:  # no valid manifest: raises why
            manifest = model_manifest(Path(plugin_dir), frozen=archive._sources if archive else None)
        fields["_acp_env"] = ProfileModelHost(manifest).process_env
    for attr, meta in (entry.get("calls") or {}).items():
        call = _host_call(plugin_dir, module_name, name, attr, manifest, archive)
        if meta.get("async"):
            sync_call = call

            async def call(*args: Any, _sync: Callable[..., Any] = sync_call, **kwargs: Any) -> Any:
                return await asyncio.to_thread(_sync, *args, **kwargs)
        fn_obj: Any = call
        signature = signature_from(meta.get("sig"))
        if signature is not None:
            fn_obj.__signature__ = signature
        fn_obj.__name__ = fn_obj.__qualname__ = attr
        if meta.get("field"):
            fields[attr] = call
        else:
            namespace[attr] = _as_method(call)
    cls = type(f"Hosted{entry.get('type') or base.__name__}", (base,), namespace)
    profile = object.__new__(cls)
    for key, value in fields.items():
        object.__setattr__(profile, key, value)
    return profile


def _as_method(call: Callable[..., Any]) -> Callable[..., Any]:
    if asyncio.iscoroutinefunction(call):
        async def method(self_: Any, *args: Any, **kwargs: Any) -> Any:
            return await call(*args, **kwargs)
    else:
        def method(self_: Any, *args: Any, **kwargs: Any) -> Any:
            return call(*args, **kwargs)
    method.__name__ = method.__qualname__ = call.__name__
    signature = getattr(call, "__signature__", None)
    if signature is not None:  # callers introspect accepted kwargs; bound access drops ``self`` again
        self_param = inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD)
        method_obj: Any = method
        method_obj.__signature__ = signature.replace(
            parameters=[self_param, *signature.parameters.values()])
    return method
