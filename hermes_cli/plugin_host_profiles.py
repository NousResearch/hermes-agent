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
import contextlib
import hashlib
import inspect
import json
import logging
import os
import subprocess
import sys
import weakref
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List

from hermes_cli.plugin_host_wire import Opaque, PluginHostUnavailable, decode, encode, signature_from
from hermes_cli._startup_fast import project_root_str

if TYPE_CHECKING:
    from hermes_cli.plugin_host_wire import Channel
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
    manifest = loaded_manifest(Path(address), archive.sources if archive else None)  # one identity for the life of the proxies
    installed = archive or LinkedRevision(Path(address))  # before its code runs: a later package is another one
    payload = _cached_extraction(Path(address), module_name, archive)
    if payload.get("error"):
        raise PluginHostUnavailable(str(payload["error"]))
    entries = payload.get("profiles") or []
    in_process = {str(e["name"]): str(e["in_process"]) for e in entries if e.get("in_process")}
    hosted = [_profile_proxy(ProviderProfile, address, module_name, e, manifest, archive=installed)
              for e in entries if not e.get("in_process")]
    return hosted, in_process


def loaded_manifest(plugin_dir: Path, sources: Mapping[Path, bytes] | None) -> PluginManifest | None:
    """The package's manifest, or None: a plugin that only calls ``register_provider`` loads without a valid one."""
    from hermes_cli.plugin_sdk.services import model_manifest
    try:
        return model_manifest(plugin_dir, frozen=sources)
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


class LinkedRevision:
    """A provider package with links or native code, which the host reads from its directory: no copy can stand for
    it. What Hermes knows of it is who published it, and its files' metadata."""

    sources: dict[Path, bytes] | None = None

    def __init__(self, directory: Path):
        from hermes_cli.plugins_cmd_catalog import install_origin

        self.loaded_in: weakref.WeakSet[Channel] = weakref.WeakSet()  # the hosts that have this code
        self._origin = install_origin(directory)
        self.code = _fingerprint(directory)

    def require_origin(self, directory: Path) -> None:
        """Raise ``PermissionError`` once *directory* holds a package of other provenance than this one."""
        from hermes_cli.plugins_cmd_catalog import install_origin

        if install_origin(directory) == self._origin:
            return
        with contextlib.suppress(OSError):
            if type(self)(directory).code == self.code:
                return  # only its install record changed
        raise PermissionError("Another package replaced this one; obtain a fresh provider profile")


class HostedRevision(LinkedRevision):
    """The Python source and manifests of one provider package as Hermes read them.

    The host imports these bytes, so a held proxy keeps its code through an update, with ``__file__`` naming the
    installed file. Every other file is read where the package is installed, as it is then."""

    def __init__(self, directory: Path):
        import stat
        from hermes_cli import __version__
        from hermes_cli.plugins_cmd_catalog import install_origin
        from hermes_cli.plugins_revision import _MANIFESTS, UnfreezablePluginLayout
        from providers.plugin_reload import _SKIP_DIRS, long_root

        self.sources: dict[Path, bytes] = {}
        self.loaded_in: weakref.WeakSet[Channel] = weakref.WeakSet()  # the hosts that have this code
        self._origin = install_origin(directory)
        code = hashlib.sha256()
        digest = hashlib.sha256(f"{_CACHE_VERSION}|{sys.executable}|{__version__}".encode())
        directory = long_root(directory)
        for root, dirs, files in os.walk(directory, onerror=self._unreadable):
            dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
            for name in dirs:
                path = Path(root, name)
                if path.is_symlink() or (hasattr(os.path, "isjunction") and os.path.isjunction(path)):
                    raise UnfreezablePluginLayout(f"Cannot freeze linked provider directory: {path}")
            for name in sorted(files):
                path = Path(root, name)
                info = path.lstat()
                if not stat.S_ISREG(info.st_mode) or name.endswith((".so", ".pyd")):
                    raise UnfreezablePluginLayout(f"Cannot freeze provider file: {path}")
                relative = path.relative_to(directory)
                if name.endswith(".py") or name in _MANIFESTS:
                    body = self.sources[relative] = path.read_bytes()
                    code.update(os.fsencode(relative) + b"\0" + hashlib.sha256(body).digest())
                else:
                    body = f"{info.st_size}:{info.st_mtime_ns}".encode()
                digest.update(os.fsencode(relative) + b"\0" + hashlib.sha256(body).digest())
        self.code = code.hexdigest()
        self.digest = digest.hexdigest()  # also of the files an import may read: what a cached extraction is valid for

    @staticmethod
    def _unreadable(error: OSError) -> None:
        raise error

    def wire(self) -> dict[str, Any]:
        """What the host imports: ``{"code": digest, "sources": {relative path: bytes}}``."""
        return {"code": self.code, "sources": encode({path.as_posix(): body for path, body in self.sources.items()})}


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
    payload = _extract(plugin_dir, module_name, archive)
    if not payload.get("error") and (archive is None or _unchanged(plugin_dir, fingerprint)):
        try:  # a cache: a deleted or renamed profile home skips it instead of coming back
            mkdir_under_hermes_home(cache.parent)
        except FileNotFoundError:
            return payload
        tmp = cache.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"fingerprint": fingerprint, "module_name": module_name,
                                   "payload": payload}), encoding="utf-8")
        os.replace(tmp, cache)
    return payload


def _unchanged(plugin_dir: Path, digest: str) -> bool:
    """Whether the files an extraction could read are still the ones its cache entry would stand for."""
    try:
        return HostedRevision(plugin_dir).digest == digest
    except OSError:
        return False


def _extract(plugin_dir: Path, module_name: str, archive: HostedRevision | None = None) -> dict[str, Any]:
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
        pinned = json.dumps(archive.wire() if archive else None).encode()
        done = subprocess.run(argv, input=pinned, capture_output=True, env=env,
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
               manifest: PluginManifest | None, archive: HostedRevision | LinkedRevision | None) -> Callable[..., Any]:
    def call(*args: Any, **kwargs: Any) -> Any:
        from hermes_cli.plugin_isolation import user_plugin_host
        host = user_plugin_host()
        if host is None:
            raise PluginHostUnavailable("plugins.isolation is no longer 'host'; restart Hermes")
        value = host.profile_call(plugin_dir, module_name, profile, attr, args, kwargs, manifest, archive=archive)
        return native_result(attr, value, profile)
    return call


def _profile_proxy(base: type, plugin_dir: str, module_name: str, entry: dict[str, Any],
                   manifest: PluginManifest | None = None, *,
                   archive: HostedRevision | LinkedRevision | None = None) -> Any:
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
            manifest = model_manifest(Path(plugin_dir), frozen=archive.sources if archive else None)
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
