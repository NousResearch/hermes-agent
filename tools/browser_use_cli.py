"""``browser_exec``: drive a real browser through the Browser Use CLI engine (browser-harness,
https://browser-use.com), Hermes' only core browser tool.

The harness speaks CDP to whatever ``browser.session`` resolved for the call: an operator
``BU_CDP_*`` endpoint, a ``/browser connect`` override, a cloud provider's session, or a local browser
(real profile, Lightpanda, or the packaged Chromium started by ``browser.launcher``).
"""

import contextlib
import contextvars
import functools
import hashlib
import importlib
import importlib.util
import json
import logging
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple, Optional
from urllib.parse import urlsplit

from agent.image_replay import retain_tool_image
from agent.redact import redact_sensitive_text
from hermes_cli import browser_connect
from hermes_cli.process_identity import (
    own_process_groups, register_child, release_process_group_once_empty, spawn_env, spawned_by_this_process)
from hermes_constants import get_hermes_home, hermes_home_key
from pm.environments import site_import_paths
from agent.redact import redact_sensitive_text
from agent.redaction.cdp_path import mask_cdp_path_tokens
from tools import browser_harness_lease as harness_lease
from tools.browser_harness_dirs import (
    daemon_env, daemon_identity, harness_current_target, harness_endpoint, harness_owner, harness_pid_file,
    namespace_harness_dirs, sidecar_daemon_name)
from browser.lightpanda import merge_sane_path
from browser import session_lifecycle
from browser.session import REAL_PROFILE_SUFFIX, keeps_sign_ins, register_real_profile_session
from browser.session_lifecycle import record_session_created_targets
from browser.session_real_profile import superseded_copy_endpoints
from terminal_backends.local import served_profile_child_env
from tools.browser_use_shot import ACTIVATE_BOT_DESKTOP, ACTIVATE_NEVER, CREATED_TARGETS_ENV, harness_command
from utils import is_truthy_value
from approval.gate import check_execute_code_guard
from browser.exec_workspace import UnshowableWorkspaceFile, WorkspaceSnapshot
from tools.context import clear_current_thread_interrupt, hard_stop_pending
from tools.registry import tool_error
from tools.results import policy_stop_fields

logger = logging.getLogger(__name__)

_BROWSER_USE_PROVIDER = "browser-use"
# The one credential the harness itself reads (BU_AUTOSPAWN of a Browser Use cloud browser).
_HARNESS_PASSTHROUGH_KEYS: tuple[str, ...] = ("BROWSER_USE_API_KEY",)

# Cloud daemon names become the BU_NAME env var
_SESSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")

# Set on the env dict by the CDP resolvers when the resolved browser is EXCLUSIVE to this named session
# (per-name provider / named BU cloud / Lightpanda). Popped before the subprocess launches — never exported.
_PRIVATE_BROWSER_SENTINEL = "_HERMES_BU_PRIVATE_BROWSER"
# Internal route provenance: this exec resolved to a browser on the Bot Desktop display and must use
# the same human-control lease fence as the built-in browser tools. Popped before launching the CLI.
_BOT_DESKTOP_BROWSER_SENTINEL = "_HERMES_BU_BOT_DESKTOP_BROWSER"
# The note when the consented real profile could not load (the route fell back). Popped before launch.
_REAL_PROFILE_FALLBACK_SENTINEL = "_HERMES_BU_REAL_PROFILE_FALLBACK"
# local=True whose real profile could not load: run on the local sidecar browser. Popped before launch.
_LOCAL_FALLBACK_SENTINEL = "_HERMES_BU_LOCAL_FALLBACK"
# The session key the real-profile route registered its browser under. Popped before launch.
_REAL_PROFILE_KEY_SENTINEL = "_HERMES_BU_REAL_PROFILE_KEY"
# Where new/hidden tabs may be brought to the front: a browser_use_shot.ACTIVATE_* mode. Popped before launch.
_CLOUD_BROWSER_SENTINEL = "_HERMES_BU_CLOUD_BROWSER"
# The cloud provider failed and this call drives a local browser instead: the note its result carries.
_CLOUD_FALLBACK_SENTINEL = "_HERMES_BU_CLOUD_FALLBACK"
_CLOUD_FALLBACK_REASON_CHARS = 300

# Prepended to the model's code for named sessions on SHARED browsers (a /browser connect CDP override): the
# harness daemon attaches to the first existing page at startup, so two fresh named daemons can land on the
# SAME tab. Steering each onto a tab it created prevents clobbering. Runs once per daemon (marker keyed by
# BU_NAME + daemon identity).
_OWN_TAB_PREAMBLE = """\
# hermes: pin this named session to its own tab (once per daemon process)
def _hermes_ensure_own_tab():
    import hashlib as _hashlib, os as _os, tempfile as _tf
    _name = _os.environ.get("BU_NAME", "default")
    try:
        # Key the marker by the daemon's pid so a daemon restart (which
        # re-attaches to the first shared page) re-pins automatically,
        # while agent-driven tab switches mid-session are left alone.
        from browser_harness import _ipc as _bipc
        _dpid = _bipc.pid_path(_name).read_text().strip() or "0"
        # New harnesses write JSON. Keep the start fingerprint (PIDs can
        # be reused) without putting quotes or colons in a Windows path.
        if not _dpid.isdecimal():
            _dpid = _hashlib.blake2s(_dpid.encode(), digest_size=16).hexdigest()
    except Exception:
        _dpid = "0"
    _uid = _os.getuid() if hasattr(_os, "getuid") else 0
    _marker = _os.path.join(
        _tf.gettempdir(), "hermes-bu-owntab-%s-%s-%s" % (_uid, _name, _dpid)
    )
    if _os.path.exists(_marker):
        return
    try:
        # Force a fresh target: new_tab() would REUSE a blank current tab,
        # which is exactly the tab a sibling daemon may also hold.
        _tid = cdp("Target.createTarget", url="about:blank").get("targetId")
        if _tid:
            switch_tab(_tid)
    except Exception:
        pass  # best-effort: worst case is pre-fix behavior
    try:
        # Shared temp root + predictable name: never truncate through a planted symlink.
        _os.close(_os.open(_marker, _os.O_WRONLY | _os.O_CREAT | getattr(_os, "O_NOFOLLOW", 0), 0o600))
    except OSError:
        pass
_hermes_ensure_own_tab()
del _hermes_ensure_own_tab
"""

_DEFAULT_TIMEOUT_S = 300
_MIN_TIMEOUT_S = 5
_MAX_TIMEOUT_S = 1800
_STDERR_CAP_CHARS = 4000

_TASK_ID_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")  # filesystem-safe task ids
# Screenshot paths printed by capture_screenshot(): POSIX or Windows drive-letter absolute.
_IMAGE_PATH_RE = re.compile(r"((?:[A-Za-z]:[\\/]|/)[^\s\"']+?\.(?:png|jpe?g|webp))", re.IGNORECASE)
_IMAGE_TOKEN_RE = re.compile(r"[^\s\"']+")
_IMAGE_PATH_START_RE = re.compile(r"(?:[A-Za-z]:[\\/]|/)", re.IGNORECASE)
# http(s) URL literals in exec code, checked against the browser URL policy
_URL_RE = re.compile(r"https?://[^\s'\"\\)]+", re.IGNORECASE)


def _quiet(fn: Callable[[], Any], default: Any, log_prefix: str = "") -> Any:
    """``fn()``, or ``default`` on any exception (debug-logged when ``log_prefix`` is set)."""
    try:
        return fn()
    except Exception as e:
        if log_prefix:
            logger.debug("%s: %s", log_prefix, e)
    return default


def _lazy_call(module: str, name: str, default: Any, log_prefix: str) -> Any:
    """Call ``module.name()`` resolved at call time (tests stub the module / patch the
    attribute); on any failure log ``log_prefix`` and return ``default``."""
    return _quiet(lambda: getattr(importlib.import_module(module), name)(), default, log_prefix)


def _real_profile_consented() -> bool:
    return _lazy_call("browser.session_cloud", "use_real_profile", False, "real-profile consent lookup failed")


def _set_cdp_env(env: dict, cdp: str) -> None:
    """Export a CDP endpoint under the BU_CDP_* contract (http(s) → URL, else WS)."""
    env["BU_CDP_URL" if cdp.startswith(("http://", "https://")) else "BU_CDP_WS"] = cdp


def _has_cdp_env(env: dict) -> bool:
    return bool(env.get("BU_CDP_WS") or env.get("BU_CDP_URL"))


def _export_session_cdp(env: dict, get_session_info: Callable[[str], Any], cache_key: str,
                        fail_msg: Callable[[Exception], str], no_cdp_msg: str) -> Optional[str]:
    """Export the CDP endpoint from ``get_session_info(cache_key)``; error string on failure / no CDP."""
    try:
        cdp = str((get_session_info(cache_key) or {}).get("cdp_url") or "")
    except browser_connect.RealProfileSettingsUnreadable:
        raise  # not a browser that failed to start: _route_exec stops the call
    except Exception as e:
        return fail_msg(e)
    if not cdp:
        return no_cdp_msg
    _set_cdp_env(env, cdp)
    return None


class _CodeUrlVerdict(NamedTuple):
    """What one pass over a code blob's URL literals decided (see ``_code_url_verdict``)."""

    blocked: Optional[str]
    local_sidecar: bool


def _code_url_verdict(code: str) -> _CodeUrlVerdict:
    """One pass over the code's URL literals: the blocking error, if any, and whether the call must run on
    the hybrid LOCAL sidecar. Each URL's routing predicate is evaluated ONCE and feeds both answers: it
    resolves DNS unmemoised, so a rebinding host evaluated twice could relax the private-address floor and
    still route to the cloud provider."""
    from tools.browser_url_policy import evaluate_url_safety, hybrid_routes_locally
    local_sidecar = False
    for url in _URL_RE.findall(code or ""):
        routes_local = hybrid_routes_locally(url)
        local_sidecar = local_sidecar or routes_local
        err = evaluate_url_safety(url, auto_local=routes_local)
        if err:
            return _CodeUrlVerdict(err.get("error", "Blocked: unsafe URL"), local_sidecar)
    return _CodeUrlVerdict(None, local_sidecar)


def _harness_credentials() -> dict:
    """The harness's own credential from the active profile's secret scope, never ``os.environ``: under
    multiplex that holds the LAUNCH profile's key, and a served profile's browser runs on its own (or none)."""
    from agent.secret_scope import current_secret_scope, get_secret, serves_routed_profile
    routed = serves_routed_profile()
    scope = (current_secret_scope() or {}) if routed else {}
    values = {key: (scope.get(key) if routed else get_secret(key)) for key in _HARNESS_PASSTHROUGH_KEYS}
    return {key: value for key, value in values.items() if value is not None}


def _base_subprocess_env() -> dict:
    from browser.session import build_browser_env
    env = build_browser_env()
    env.update(_harness_credentials())
    # The harness runs on Hermes's own interpreter, but a bundled Desktop install boots that
    # interpreter with no venv to activate, and the harness's daemon re-runs sys.executable.
    # Point PYTHONPATH at the harness's site dir plus its .pth entries (e.g. _hermes_hpkg.pth
    # for cdp_use.hpkg), replacing whatever the agent process inherited, so both the CLI and
    # its daemon import the same packages.
    env.pop("PYTHONHOME", None)
    site_dir = _harness_site_dir()
    if site_dir:
        env["PYTHONPATH"] = _harness_pythonpath(site_dir)
    else:
        env.pop("PYTHONPATH", None)
    # Profile workers can inherit a version-manager-only PATH; the CLI's shell helpers need /usr/bin.
    env["PATH"] = merge_sane_path(env.get("PATH", ""))
    env.setdefault("ANONYMIZED_TELEMETRY", "false")
    # Hermes pins the harness. Keep its update instructions out of model-visible stderr (#163485).
    env.setdefault("BH_UPDATE_CHECK", "0")
    # A Hermes session names a daemon, not an owner on the default daemon. Without this, the CLI
    # aliases an absent name to default even during --reload, stopping the wrong browser.
    env["BH_NAMED_LOCAL_DAEMON"] = "1"
    # Pin the same tab owner the vault asks for before the CLI reads the workspace's .env.
    env["BH_OWNER"] = harness_owner(env)
    # The harness reuses any live daemon of a BU_NAME in its runtime dir, and that dir is per OS user:
    # every profile (served, CLI, cron) gets its own, or one drives another's attached browser (#149829).
    # The Bot Desktop merges its sandbox XDG_CONFIG_HOME into the env: the dirs resolve against the profile's own
    # (the env before that merge, so no second read of the publication), or starting or stopping the screen
    # renames every daemon and orphans the live ones.
    profile_xdg = served_profile_child_env(inherit_credentials=False).get("XDG_CONFIG_HOME", "")
    namespace_harness_dirs(env, hermes_home_key(), {**env, "XDG_CONFIG_HOME": profile_xdg})
    # A daemon the CLI starts inherits this tag; _own_harness_daemon owns only one that names us.
    env.update(spawn_env("browser-harness-daemon"))
    return env


def _read_browser_cfg() -> dict:
    """Return the ``browser:`` config section, or {} on any failure."""
    try:
        from browser.session_cloud import browser_section
        return browser_section()
    except Exception as e:
        logger.debug("Could not read browser config section: %s", e)
        return {}


def _use_gateway(browser_cfg: dict) -> bool:
    """True when the browser section selects the Nous Tool Gateway — by the current ``hermes tools``
    picker row (``cloud_provider: nous``) or the pre-picker ``use_gateway: true`` flag. Reading only
    the legacy flag missed every picker-configured gateway, and the direct-API branch it fell into
    holds no credentials in managed mode (#108310)."""
    if is_truthy_value(browser_cfg.get("use_gateway"), default=False):
        return True
    try:
        from tools.tool_backend_helpers import NOUS_MANAGED_PROVIDER
    except Exception:  # pragma: no cover — helper ships with the package
        return False
    return str(browser_cfg.get("cloud_provider") or "").strip().lower() == NOUS_MANAGED_PROVIDER


def is_legacy_browser_use_cloud_config(browser_cfg: dict) -> bool:
    """True for pre-CLI direct-API Browser Use cloud configs: no cloud_provider (or ``browser-use``), not the
    Nous gateway, and BROWSER_USE_API_KEY set; the CLI then reaches Browser Use cloud natively."""
    if not isinstance(browser_cfg, dict):
        return False
    provider = str(browser_cfg.get("cloud_provider") or "").strip().lower()
    if provider not in {"browser-use", ""} or _use_gateway(browser_cfg):
        return False
    return _browser_use_api_key_set()


def _browser_use_api_key_set() -> bool:
    """BROWSER_USE_API_KEY for the served profile: the only credential Hermes autospawns BU cloud with.
    Profile-scoped so a multiplexed secondary never inherits the default's cloud mode."""
    from agent.secret_scope import get_secret
    return bool(get_secret("BROWSER_USE_API_KEY", ""))


def _harness_site_dir() -> Optional[str]:
    """The site dir Hermes's interpreter imports ``browser_harness`` from, or None."""
    spec = importlib.util.find_spec("browser_harness")
    if spec is None or not spec.origin:
        return None
    return str(Path(spec.origin).resolve().parent.parent)


def _harness_pythonpath(site_dir: str) -> str:
    """``site_dir`` plus plain-path entries from its ``.pth`` files (e.g. ``_hermes_hpkg.pth``
    for bundled ``cdp_use.hpkg``), since Python does not process ``.pth`` files on ``PYTHONPATH``."""
    paths: list[str] = []
    for entry in (part for part in site_dir.split(os.pathsep) if part):
        paths.append(entry)
        site_path = Path(entry)
        if site_path.is_dir():
            with contextlib.suppress(OSError, ValueError):
                paths.extend(site_import_paths(site_path)[1:])
    return os.pathsep.join(dict.fromkeys(paths))


def _find_cli() -> Optional[list[str]]:
    """The Browser Use CLI's engine (browser-harness) is a core dependency of Hermes's own venv,
    so every install, the Desktop bundle included, runs it on the current interpreter."""
    if _harness_site_dir() is None:
        return None
    return [sys.executable, "-m", "browser_harness.run"]


def browser_exec_available() -> bool:
    """check_fn: browser-harness is importable (a core dependency). Never launches or opens sockets."""
    return _find_cli() is not None


def _workspace_dir(task_id: Optional[str]) -> Optional[str]:
    """Stable per-task scratch dir that persists across browser_exec calls"""
    if os.environ.get("BH_AGENT_WORKSPACE"):
        return os.environ["BH_AGENT_WORKSPACE"]
    try:
        safe = _TASK_ID_SAFE_RE.sub("_", str(task_id or "default"))[:80] or "default"
        path = Path(get_hermes_home()) / "cache" / "browser-use" / "workspace" / safe
        path.mkdir(parents=True, exist_ok=True)
        return str(path)
    except Exception as e:
        logger.debug("browser_exec workspace unavailable: %s", e)
        return None


def _find_screenshot(stdout: str, since: float, *, stderr: str = "",
                     workspace: Optional[str] = None, scan_workspace: bool = False) -> Optional[str]:
    """Find the last fresh screenshot without retrying a failed suffix scan at every slash."""
    for text in (stdout or "", stderr or ""):
        paths = []
        for token in _IMAGE_TOKEN_RE.finditer(text):
            cursor = token.start()
            while (start := _IMAGE_PATH_START_RE.search(text, cursor, token.end())) is not None:
                match = _IMAGE_PATH_RE.match(text, start.start(), token.end())
                if match is None:
                    # A later start cannot rescue the failed match: the intervening
                    # characters are all accepted by the path regex.
                    break
                paths.append(match.group(1))
                cursor = match.end()
        for path in reversed(paths):
            try:
                if os.path.isfile(path) and os.path.getmtime(path) >= since - 1:
                    return path
            except OSError:
                continue
    if workspace and scan_workspace:
        try:
            paths = Path(workspace).rglob("*")
            fresh = sorted((p for p in paths if p.is_file() and p.suffix.lower() in
                            {".png", ".jpg", ".jpeg", ".webp", ".gif"} and
                            p.stat().st_mtime >= since - 1),
                           key=lambda p: p.stat().st_mtime, reverse=True)
            if fresh:
                return str(fresh[0])
        except OSError:
            pass
    return None


_WORKSPACE_URL_RE = re.compile(r"(?<![A-Za-z0-9+.-])[A-Za-z][A-Za-z0-9+.-]*://[^\s\"'<>{},;()]+")
_WORKSPACE_ASSIGNMENT_RE = re.compile(
    r'''(?<![A-Za-z0-9_.])(?P<prefix>[A-Za-z_][A-Za-z0-9_.-]*:)?(?P<key_quote>["']?)'''
    r'''(?P<key>[A-Za-z_][A-Za-z0-9_.-]*)(?P=key_quote)'''
    # ``:` and ``=`` are excluded from an unquoted value so a value cannot swallow the next pair.
    r'''(?P<separator>[ \t]*[:=][ \t]*)(?P<value>"[^"\r\n]*"|'[^'\r\n]*'|[^\s,;}\]":=]+)'''
)
_WORKSPACE_SECRET_KEY_RE = re.compile(
    r"(?:^|[_ .-])(?:api[_ .-]?key|key|token|secret|password|passwd|passphrase|pass|pw|pwd|"
    r"credential|credentials|creds|auth|cookie)(?:s)?(?:$|[_ .-])",
    re.IGNORECASE,
)
# camelCase and ALLCAPS keys need a suffix test: ``accessToken`` and ``PGPASSWORD`` carry no
# separator before the credential word. Counters are excluded first so ``max_tokens`` stays legible.
_WORKSPACE_NON_SECRET_KEY_RE = re.compile(
    r"(?i)(?:^|[_.-])(?:max|min|num|total|input|output|completion|prompt|reasoning|context|budget)"
    r"[_.-]?tokens?$|tokeni[sz]er$"
    r"|(?:^|[_.-])tokens?[_.-](?:count|limit|size|budget|len|length|max|min|total|used|remaining)$"
)
_WORKSPACE_SECRET_KEY_SUFFIX_RE = re.compile(
    r"(?i)(?:apikey|token|secret|password|passwd|passphrase|credential|cookie|authkey|accesskey|"
    r"privatekey|secretkey|pass|pwd|pw)$"
)
# A .pgpass record is hostname:port:database:username:password; the port field is digits or ``*``.
# Requiring that keeps arbitrary five-field diagnostics (``WARN:ws:retry:attempt:3``) out.
_WORKSPACE_PGPASS_PORT_RE = re.compile(r"(?:\d{1,5}|\*)")
_WORKSPACE_PGPASS_SPLIT_RE = re.compile(r"(?<!\\):")
# A dated or leveled log line is not a .pgpass record even when it happens to have five
# colon-separated fields (``2026-12-07T11:41:10Z:ERROR:browser:failed to connect``).
_WORKSPACE_PGPASS_NOT_A_RECORD_RE = re.compile(
    r"^\s*(?:\d{4}[-/]\d{2}[-/]\d{2}|(?:TRACE|DEBUG|INFO|WARN|WARNING|ERROR|CRITICAL|FATAL)\b)",
    re.IGNORECASE,
)
# Header-shaped keys carry a scheme or several fields, so the whole value is masked: masking only
# the first token (``Bearer``) left the credential itself in the clear and made the central header
# pass believe the line was already masked.
_WORKSPACE_SECRET_HEADER_RE = re.compile(
    r"(?im)^(?P<indent>[ \t]*)(?P<name>(?:proxy-)?authorization|(?:x[-_]?)?api[-_]?key|"
    r"x[-_]?api[-_]?token|x[-_]?auth[-_]?token|x[-_]?auth|cookie|set[-_]?cookie)"
    r"(?P<separator>[ \t]*[:=][ \t]*)(?P<value>.+?)[ \t]*$"
)
# JSON keeps its quotes: the value is masked inside them so the document stays parseable, and the
# value pattern accepts backslash escapes that the old ``[^"\\]+`` rejected outright.
_WORKSPACE_JSON_SECRET_RE = re.compile(
    r'(?i)(?P<name>["\'](?:proxy-)?authorization["\']|["\'](?:x[-_]?)?api[-_]?key["\']|'
    r'["\']x[-_]?api[-_]?token["\']|["\']x[-_]?auth[-_]?token["\']|["\']x[-_]?auth["\']|'
    r'["\']cookie["\']|["\']set[-_]?cookie["\'])\s*:\s*'
    r'(?P<quote>["\'])(?P<value>(?:\\.|(?!(?P=quote)).)*)(?P=quote)'
)
# Multiline secret blocks (PEM, OpenSSH, PGP, PuTTY) and the sentinel-awareness that goes with them
# only match when the whole block is in one string, which is why the block pass below runs before
# the text is split into lines.
_WORKSPACE_SECRET_BLOCK_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*(?:PRIVATE KEY|PRIVATE KEY BLOCK)-----|PuTTY-User-Key-File-|"
    r"BEGIN OPENSSH PRIVATE KEY"
)
# A netrc file may spread one record over several lines, and its fields may come in any order;
# any line that opens a record (``machine …`` or a bare ``default``) marks the whole text.
_WORKSPACE_NETRC_OPEN_RE = re.compile(
    # ``m`` so the anchor sees every line: the pre-pass searches the whole text.
    r"(?im)^[ \t]*(?:[A-Za-z]{3,}[ \t]*:[ \t]*)?"
    r"(?:machine[ \t]+\S+|default[ \t]+(?:login|password)\b|login[ \t]+\S+[ \t]*$)"
)
_WORKSPACE_NETRC_PASSWORD_RE = re.compile(r"(?i)(\bpassword[ \t]+)(\"[^\"\r\n]*\"|'[^'\r\n]*'|\S+)")
_WORKSPACE_JSON_SECRET_UNTERMINATED_RE = re.compile(
    r'(?i)(?P<name>["\'](?:proxy-)?authorization["\']|["\'](?:x[-_]?)?api[-_]?key["\']|'
    r'["\']x[-_]?api[-_]?token["\']|["\']x[-_]?auth[-_]?token["\']|["\']x[-_]?auth["\']|'
    r'["\']cookie["\']|["\']set[-_]?cookie["\'])\s*:\s*(?P<quote>["\'])'
    r'(?P<value>[^"\'\r\n]+)$'
)
# ``?token=…`` inside a URL survives the central URL pass when the URL nests another URL in a
# query parameter; masking the parameter directly closes that.
_WORKSPACE_URL_SECRET_PARAM_RE = re.compile(
    r"(?i)([?&](?:access_?token|refresh_?token|id_?token|auth_?token|api_?key|apikey|token|key|"
    r"secret|password|passwd|sig|signature|credential|code)=)([^&#\s]+)"
)
_WORKSPACE_REDACTED_VALUE = "«redacted-secret»"
_WORKSPACE_REDACTION_MARKER_RE = re.compile(r"«redacted(?::[^»\s]+|-secret)»")


def _workspace_secret_key(key: str) -> bool:
    """True when ``key`` names a credential, including camelCase and ALLCAPS spellings."""
    if _WORKSPACE_NON_SECRET_KEY_RE.search(key) or key.lower().endswith("url"):
        return False
    return bool(_WORKSPACE_SECRET_KEY_RE.search(key) or _WORKSPACE_SECRET_KEY_SUFFIX_RE.search(key))


def _redact_workspace_log(text: str) -> str:
    """Redact mixed workspace logs without treating arbitrary diagnostics as credential stores."""
    if not text:
        return text
    # Blocks (PEM/OpenSSH/PGP/PuTTY) and control-split tokens only exist as a whole string, so the
    # canonical secret-file pass runs before the text is split into lines. It is limited to text
    # that carries a block header: otherwise it would also mask ordinary five-field diagnostics
    # such as ``WARN:ws:retry:attempt:3``, and this path exists to keep those readable.
    if _WORKSPACE_SECRET_BLOCK_RE.search(text):
        text = redact_sensitive_text(text, force=True, file_read=True, secret_file=True,
                                     redact_url_credentials=True)

    def _mask_url_params(value: str) -> str:
        return _WORKSPACE_URL_SECRET_PARAM_RE.sub(
            lambda match: match.group(1) + _mask_opaque_value(match.group(2)), value)

    def _mask_netrc_block(lines: list[str]) -> list[str]:
        """Mask ``password <value>`` inside a record that a ``machine``/``default`` line opens.

        The record may span lines and its fields may come in any order, so the context is carried
        a couple of lines past the opener instead of matching the whole text.
        """
        masked: list[str] = []
        context = 0
        for line in lines:
            if _WORKSPACE_NETRC_OPEN_RE.match(line):
                context = 3
            elif context:
                context -= 1
            if context and "password" in line.lower():
                def _mask(match: re.Match) -> str:
                    raw = match.group(2)
                    quote = raw[0] if raw[:1] in {"\"", "'"} else ""
                    body = raw[1:-1] if quote and raw.endswith(quote) else raw
                    if not body:
                        return match.group(0)
                    return match.group(1) + f"{quote}{_WORKSPACE_REDACTED_VALUE}{quote}"
                line = _WORKSPACE_NETRC_PASSWORD_RE.sub(_mask, line)
            masked.append(line)
        return masked


    if _WORKSPACE_NETRC_OPEN_RE.search(text):
        text = "".join(_mask_netrc_block(text.splitlines(keepends=True)))

    def _redact_url(url: str) -> str:
        redacted = redact_sensitive_text(url, force=True, file_read=True, redact_url_credentials=True)
        return _mask_url_params(mask_cdp_path_tokens(redacted))

    def _mask_opaque_value(value: str) -> str:
        """Return an unmistakably non-reusable mask even for opaque, unprefixed credentials."""
        if not value or value == "***" or _WORKSPACE_REDACTION_MARKER_RE.fullmatch(value):
            return value
        return _WORKSPACE_REDACTED_VALUE

    def _mask_pgpass(segment: str) -> Optional[str]:
        """Mask the password field of a .pgpass record, keeping its line ending."""
        body = segment.rstrip("\r\n")
        ending = segment[len(body):]
        if _WORKSPACE_PGPASS_NOT_A_RECORD_RE.match(body):
            return None
        rest, host = body, ""
        if body.startswith("["):
            # An IPv6 host is bracketed and carries the only colons that are not separators.
            close = body.find("]")
            if close < 0 or body[close + 1:close + 2] != ":":
                return None
            host, rest = body[:close + 1] + ":", body[close + 2:]
        parts = _WORKSPACE_PGPASS_SPLIT_RE.split(rest, maxsplit=(3 if host else 4))
        if len(parts) < 4:
            return None
        port_index = 0 if host else 1
        if not _WORKSPACE_PGPASS_PORT_RE.fullmatch(parts[port_index]):
            return None
        # The password is everything after the last separator: it may hold spaces, and an escaped
        # ``\:`` inside it stays part of the value.
        parts[-1] = _mask_opaque_value(parts[-1])
        return host + ":".join(parts) + ending

    def _redact_plain_segment(segment: str) -> str:
        if not segment:
            return segment
        if ":" in segment:
            masked_pgpass = _mask_pgpass(segment)
            if masked_pgpass is not None:
                return masked_pgpass

        # Headers first: a scheme or multi-field value must be masked whole, before the generic
        # assignment pass reads only its first word.
        segment = _WORKSPACE_SECRET_HEADER_RE.sub(
            lambda match: f"{match.group('indent')}{match.group('name')}{match.group('separator')}"
            + _mask_opaque_value(match.group("value")), segment)
        segment = _mask_url_params(segment)
        segment = _WORKSPACE_JSON_SECRET_UNTERMINATED_RE.sub(
            lambda match: f"{match.group('name')}: {match.group('quote')}"
            f"{_mask_opaque_value(match.group('value'))}", segment)
        segment = _WORKSPACE_JSON_SECRET_RE.sub(
            lambda match: f"{match.group('name')}: {match.group('quote')}"
            f"{_mask_opaque_value(match.group('value'))}{match.group('quote')}", segment)

        def _redact_assignment(match: re.Match) -> str:
            key = match.group("key")
            # Metadata such as token_url/auth_url names an endpoint, not a credential value.
            if not _workspace_secret_key(key):
                return match.group(0)
            raw_value = match.group("value")
            quote = raw_value[0] if raw_value[:1] in {"\"", "'"} else ""
            bare_value = raw_value[1:-1] if quote and raw_value.endswith(quote) else raw_value
            # Prefix recognition alone is insufficient for opaque local keys: mask any non-empty
            # value under a credential-shaped key, not only values the generic detector knows.
            masked_value = _mask_opaque_value(bare_value)
            if quote and masked_value != bare_value:
                masked_value = f"{quote}{masked_value}{quote}"
            return (f"{match.group('prefix') or ''}{match.group('key_quote')}{key}"
                    f"{match.group('key_quote')}{match.group('separator')}{masked_value}")

        # An unquoted credential runs to the end of the line (``DB_PASSWORD=my secret pw``), which
        # the tight value pattern below cannot express without swallowing the next pair. Masked
        # once, here, so the generic pass never re-reads the remainder.
        def _mask_unquoted_secret_to_eol(value: str) -> str:
            parts: list[str] = []
            cursor = 0
            for found in _WORKSPACE_ASSIGNMENT_RE.finditer(value):
                if not _workspace_secret_key(found.group("key")):
                    continue
                if found.group("value")[:1] in {"\"", "'"}:
                    continue
                parts.append(value[cursor:found.start()])
                parts.append(f"{found.group('prefix') or ''}{found.group('key')}"
                             f"{found.group('separator')}{_WORKSPACE_REDACTED_VALUE}")
                newline = value.find("\n", found.end())
                cursor = len(value) if newline < 0 else newline
            parts.append(value[cursor:])
            return "".join(parts)

        segment = _mask_unquoted_secret_to_eol(segment)
        # A prefix such as ``env:`` makes the first pass read ``API_KEY`` as that key's value;
        # repeat until the text stops changing so the real pair is judged on its own.
        redacted = segment
        for _ in range(4):
            updated = _WORKSPACE_ASSIGNMENT_RE.sub(_redact_assignment, redacted)
            if updated == redacted:
                break
            redacted = updated
        return redact_sensitive_text(redacted, force=True, file_read=True, redact_url_credentials=True)

    pieces: list[str] = []
    for line in text.splitlines(keepends=True):
        if "://" not in line:  # every URL alternative requires it; skips the scan on base64 dumps
            pieces.append(_redact_plain_segment(line))
            continue
        cursor = 0
        for match in _WORKSPACE_URL_RE.finditer(line):
            pieces.append(_redact_plain_segment(line[cursor:match.start()]))
            pieces.append(_redact_url(match.group(0)))
            cursor = match.end()
        pieces.append(_redact_plain_segment(line[cursor:]))
    return "".join(pieces)


def _workspace_failure_diagnostic(workspace: Optional[str], since: float) -> str:
    """Read a bounded tail from the newest recent stderr/log in this task workspace."""
    if not workspace:
        return ""
    try:
        root = Path(workspace).resolve()
    except OSError:
        return ""
    candidates: list[tuple[float, Path]] = []
    for path in root.rglob("*"):
        try:
            # One unreadable entry (a transient OSError on a directory or a vanished file) must not
            # abort the whole search: skip it and keep the remaining candidates.
            if path.is_symlink() or not path.is_file():
                continue
            if "stderr" not in path.name.lower() and path.suffix.lower() != ".log":
                continue
            if not path.resolve().is_relative_to(root):
                continue
            mtime = path.stat().st_mtime
        except OSError:
            continue
        if mtime >= since - 1:
            candidates.append((mtime, path))
    for _, path in sorted(candidates, key=lambda item: item[0], reverse=True):
        try:
            with path.open("rb") as stream:
                stream.seek(0, os.SEEK_END)
                end = stream.tell()
                start = max(0, end - _STDERR_CAP_CHARS * 4)
                stream.seek(start)
                raw_bytes = stream.read(end - start)
        except OSError:
            continue
        # If the bounded read begins inside a line, discard that partial first line; otherwise an
        # assignment key just before the seek could be dropped while its secret value remains
        # visible as an unlabelled token. Done on the bytes already read, so a final line longer
        # than the window cannot consume the read the way ``readline()`` did.
        if start:
            first_newline = raw_bytes.find(b"\n")
            raw_bytes = raw_bytes[first_newline + 1:] if first_newline >= 0 else b""
        raw = raw_bytes.decode("utf-8", errors="replace")
        if raw.strip():
            # Redact before taking the display tail: slicing first can cut off the key or
            # token name at the boundary and leave its remaining credential bytes unmatched.
            diagnostic = _redact_workspace_log(raw.strip())
            return diagnostic[-_STDERR_CAP_CHARS:]
    return ""


def _apply_failure_diagnostic(result: dict[str, Any], proc: subprocess.CompletedProcess,
                              workspace: Optional[str], started: float) -> None:
    """Attach recent workspace context only when a failed CLI returned no text."""
    if proc.returncode == 0 or proc.stdout.strip() or (proc.stderr or "").strip():
        return
    diagnostic = _workspace_failure_diagnostic(workspace, started)
    if diagnostic:
        result["stderr"] = diagnostic
    else:
        result["diagnostic"] = "browser-use CLI failed without stdout or stderr; no recent workspace log was found."


def _native_screenshot_result(result: dict[str, Any], path: str) -> Optional[dict[str, Any]]:
    """Build a multimodal tool result attaching path for vision models"""
    try:
        from tools.vision_tools import (_EMBED_MAX_DIMENSION,
                                        _native_vision_for_this_call, _resize_image_for_vision)
        from tools.vision_tools_history_budget import resolve_embed_target_bytes
        if not _native_vision_for_this_call():
            return None
        # History-reuse cap: this data URL bakes into the tool result and is re-sent every later turn —
        # same policy as the vision_analyze native embed.
        data_url = _resize_image_for_vision(Path(path), mime_type="image/png",
                                            max_base64_bytes=resolve_embed_target_bytes(),
                                            max_dimension=_EMBED_MAX_DIMENSION, force_jpeg=True)
        data_url, replay_hint = retain_tool_image(data_url)  # turns rebuilt from the DB re-attach it
        text = json.dumps(result, ensure_ascii=False)
        attached = text + "\n\nThe screenshot from this call is attached — inspect it with your native vision."
        if replay_hint:
            attached += f"\n\n{replay_hint}"
        return {"_multimodal": True, "text_summary": text, "meta": {"screenshot_path": path, "native_vision": True},
                "content": [{"type": "text", "text": attached}, {"type": "image_url", "image_url": {"url": data_url}}]}
    except Exception as e:
        logger.debug("Native screenshot attach failed (falling back to text): %s", e)
        return None


def _served_profile_tag() -> str:
    """``""`` outside a served-profile scope (every legacy key stays byte-identical); under a
    multiplexed turn, the routed profile's home key — one profile's browser must never be handed
    to another that happens to use the same session name or task id (#110032)."""
    from hermes_constants import get_hermes_home_override, hermes_home_key
    return "" if get_hermes_home_override() is None else hermes_home_key()


def _backend_cache_key(task_id: Optional[str], session_name: str = "", sidecar: bool = False) -> str:
    """Session-cache key for a backend browser: named sessions get their own; served profiles get their own.
    ``sidecar`` appends the hybrid ``::local`` suffix, which makes ``_get_session_info`` build local Chromium
    even when a cloud provider is configured."""
    key = f"bu-named-{session_name}" if session_name else (task_id or "browser-exec-default")
    tag = _served_profile_tag()
    key = f"{key}@{tag}" if tag else key
    return f"{key}::local" if sidecar else key


def _export_real_profile_note(env: dict, key: str) -> None:
    """The session layer decides real profile vs fresh browser once per key; carry its note (if it fell
    back) so the result reports the browser this call actually drives."""
    from browser.session import real_profile_note
    note = real_profile_note(key)
    if note:
        env.setdefault(_REAL_PROFILE_FALLBACK_SENTINEL, note)


def _mark_local_browser(env: dict, session: dict, key: str) -> None:
    """Flags for a LOCAL session browser: it runs on the Bot Desktop display (lease fence), and unless a
    persistent profile / the real-profile browser is shared by every key, it is exclusive to this key (no
    own-tab preamble: nothing to share a tab with)."""
    features = session.get("features") or {}
    env[_BOT_DESKTOP_BROWSER_SENTINEL] = "lightpanda" if features.get("lightpanda") else "local"
    if not session.get("shared_profile") and not features.get("real_profile"):
        env[_PRIVATE_BROWSER_SENTINEL] = "1"
    if session.get("bot_desktop"):  # recorded at launch: a screen that came up later moves no open browser onto it
        env[_CLOUD_BROWSER_SENTINEL] = ACTIVATE_BOT_DESKTOP
    _export_real_profile_note(env, key)


def _resolve_local_cdp(env: dict, task_id: Optional[str], session_name: str = "",
                       sidecar: bool = False) -> Optional[str]:
    """Local browser for this cache key through the session layer: the consented real profile, Lightpanda
    (``browser.engine: lightpanda``), or the packaged Chromium. Never the harness's own discovery of the
    user's installed Chrome (chrome://inspect toggle + Allow popup per run, blocked on Chrome >=136)."""
    from browser.lightpanda import using_lightpanda_engine
    from browser.session import get_session_info
    key = _backend_cache_key(task_id, session_name, sidecar)
    session: dict = {}

    def _session_info(cache_key: str) -> dict:
        session.update(get_session_info(cache_key) or {})
        return session

    if _quiet(using_lightpanda_engine, False):
        fail = lambda e: (f"Lightpanda could not be started: {e} Set browser.engine to auto "
                          "to use local Chrome, or switch backends via `hermes tools` → Browser Automation.")
    else:
        fail = lambda e: (f"The local browser could not be started: {e} "
                          "Run `hermes tools` → Browser Automation to (re)install Chromium, or switch backends.")
    err = _export_session_cdp(env, _session_info, key, fail, "The local browser session returned no CDP endpoint.")
    if err is None:
        _mark_local_browser(env, session, key)
    return err


def _take_cloud_fallback_note(env: dict) -> dict:
    """The result field for a call whose cloud provider failed (else nothing); its note leaves ``env``, which the
    harness gets."""
    note = env.pop(_CLOUD_FALLBACK_SENTINEL, None)
    return {"cloud_fallback": note} if note else {}


def _short_reason(reason: str) -> str:
    """A provider error fit for a tool result: secrets masked first, so a cut never leaves half of one. Credentials
    in its URLs go too: nobody has to open those."""
    masked = redact_sensitive_text(reason, force=True, redact_url_credentials=True)
    return masked if len(masked) <= _CLOUD_FALLBACK_REASON_CHARS else masked[:_CLOUD_FALLBACK_REASON_CHARS] + "…"


def _resolve_backend_cdp(env: dict, task_id: Optional[str], session_name: str = "",
                         force_local_sidecar: bool = False) -> Optional[str]:
    """Point the harness at the configured backend's CDP endpoint; error string on failure.

    Precedence: (1) ``BU_CDP_WS``/``BU_CDP_URL`` already in env (operator override); (2) ``BROWSER_CDP_URL``
    env / ``browser.cdp_url`` (``/browser connect``); (3) a cloud provider via ``browser_session.get_session_info``
    (per-key cache, expiry, reaper, atexit; a provider failure falls back to a local browser);
    (4) the local engine — ``browser.engine: lightpanda`` or Hermes' packaged Chromium via the launcher
    (never the harness's own discovery of the user's installed Chrome); (5) BU direct-API configs WITH
    ``BROWSER_USE_API_KEY`` → None (checked before (3)): the CLI reaches BU cloud natively (BU_AUTOSPAWN); a
    keyless ``browser-use`` provider (managed-gateway autodetect, or a selection missing its key) takes (3).
    ``session_name`` (BU_NAME) keys the session cache so each name gets its OWN browser — what makes named
    sessions concurrent-safe.

    ``force_local_sidecar`` skips step (3): the call runs on the local engine under the ``::local`` cache
    key (hybrid routing; see ``browser_url_policy.hybrid_routes_locally``). It sits BELOW the two operator overrides, and the
    sidecar verdict never fires while a CDP override is set."""
    if _has_cdp_env(env):
        return None
    from browser.session import get_session_info
    from browser.session_cdp import get_cdp_override
    from browser.session_cloud import get_cloud_provider
    override = _quiet(get_cdp_override, "")
    if override:
        _set_cdp_env(env, override)
        return None
    if force_local_sidecar:
        return _resolve_local_cdp(env, task_id, session_name, sidecar=True)
    provider = _quiet(get_cloud_provider, None, "Cloud provider lookup failed")
    if provider is None:
        return _resolve_local_cdp(env, task_id, session_name)

    # Browser Use direct-API configs: the CLI talks to BU cloud natively (BU_AUTOSPAWN) — the
    # legacy provider would create a second, redundant session. Nous-gateway configs (cloud_provider: nous
    # from the picker, or the pre-picker use_gateway: true) DO resolve through the provider: the gateway
    # provisions the browser server-side and returns its CDP URL. Without BROWSER_USE_API_KEY the CLI cannot
    # autospawn, and the provider is either the managed gateway (autodetect on a never-configured install) or
    # a selection missing its key; both go through the session path (gateway CDP, or the session layer's
    # local-Chromium fallback) instead of leaving the harness to hunt for an installed Chrome.
    provider_key = str(getattr(provider, "name", "") or "").strip().lower()
    if provider_key == _BROWSER_USE_PROVIDER and not _use_gateway(_read_browser_cfg()) and _browser_use_api_key_set():
        env[_PRIVATE_BROWSER_SENTINEL] = "1"  # named BU cloud browsers are exclusive to their daemon
        # Only intent: the harness attaches to a local Chrome already listening instead of autospawning, so
        # the live daemon's own report decides.
        from tools.browser_use_shot import ACTIVATE_IF_CLOUD
        env[_CLOUD_BROWSER_SENTINEL] = ACTIVATE_IF_CLOUD
        return None

    provider_name = type(provider).__name__
    session: dict = {}

    def _session_info(key: str) -> dict:
        session.update(get_session_info(key) or {})
        return session

    key = _backend_cache_key(task_id, session_name)
    err = _export_session_cdp(
        env, _session_info, key,
        lambda e: (f"Cloud browser provider {provider_name} failed to provide a session: {e}. "
                   "Fix the provider configuration or switch backends via `hermes tools` → Browser Automation."),
        f"Cloud browser provider {provider_name} returned no CDP endpoint, so browser_exec "
        "cannot drive it. Pick a CDP-capable provider via `hermes tools` → Browser Automation.",
    )
    if session.get("fallback_from_cloud"):
        # The provider failed (rate limit, quota, outage) and the session layer fell back to a LOCAL
        # browser for this key; it already carries its CDP URL.
        logger.warning("browser_exec: %s failed (%s); using local Chromium for this session",
                       provider_name, session.get("fallback_reason"))
        if err is None:
            _mark_local_browser(env, session, key)
            reason = str(session.get("fallback_reason") or "no reason given")
            env[_CLOUD_FALLBACK_SENTINEL] = (
                f"The cloud browser ({provider_key or provider_name}) could not be started, so this ran in a local browser on Hermes's "
                f"own network instead. Tell the user. Reason: {_short_reason(reason)}")
        return err
    if err is None:
        from tools.browser_use_shot import ACTIVATE_ALWAYS
        env[_CLOUD_BROWSER_SENTINEL] = ACTIVATE_ALWAYS  # the provider's own session: the harness connects only there
    # A provider browser keyed bu-named-<name> is exclusive to this session — the
    # own-tab preamble would just leak a blank tab into it.
    if err is None and session_name:
        env[_PRIVATE_BROWSER_SENTINEL] = "1"
    return err


def _resolve_real_profile_cdp(env: dict, force_local: bool, cache_key: str = "") -> Optional[str]:
    """Point the harness at the user's real-profile copy-browser (a SNAPSHOT of their default Chromium
    profile, hermes_cli.browser_connect) when consented. Two ways in: the effective backend is already local
    (no provider, CDP override, or legacy BU cloud config) → silent upgrade; or ``force_local`` (consent-gated
    ``local`` arg) → the user's browser even under a cloud backend. Operator overrides (BU_CDP_* env,
    /browser connect, ``browser.cdp_url``) own the session either way. A launch error is returned;
    ``_route_backend`` then falls back to the normal backend and reports it, never silently."""
    if not _real_profile_consented() or _has_cdp_env(env):
        return None
    from browser.session_cdp import get_cdp_override_raw
    from browser.session_cloud import get_cloud_provider
    from browser.session_real_profile import real_profile_cdp
    if _quiet(get_cdp_override_raw, ""):
        return None
    # Only auto-upgrade genuinely-local attaches; any cloud path (provider, provider lookup failure, or
    # legacy BU cloud config) stays on its backend unless the model passes local=true.
    cloud = (_quiet(get_cloud_provider, object()) is not None
             or is_legacy_browser_use_cloud_config(_read_browser_cfg()))
    if not force_local and cloud:
        return None
    cdp, err = real_profile_cdp()
    if cdp and not err:
        _set_cdp_env(env, cdp)
        env[_BOT_DESKTOP_BROWSER_SENTINEL] = "local"  # the user's real Chromium, whatever browser.engine says
        if cache_key:  # a session record, so teardown and the janitor close this route's tabs
            rp_key = f"{cache_key}{REAL_PROFILE_SUFFIX}" if cloud else cache_key
            session_lifecycle.start_cleanup_thread()
            session_lifecycle.update_session_activity(rp_key)
            register_real_profile_session(rp_key, cdp)
            env[_REAL_PROFILE_KEY_SENTINEL] = rp_key
    return err or None


def _attach_vault_supervisor(env: dict, task_id: Optional[str]) -> None:
    """Attach the per-task CDP supervisor to the browser this exec drives so ``browser_vault`` fill has
    a secret-capable WebSocket (never argv) into the SAME browser. Only CDP-routed backends expose an
    endpoint; BU direct-cloud (BU_AUTOSPAWN) does not, and the vault tools report ``supervisor_required``."""
    cdp = env.get("BU_CDP_WS") or env.get("BU_CDP_URL")
    if not cdp:
        return
    try:
        from browser.session_cdp import get_dialog_policy_config, resolve_cdp_override
        from browser.supervisor import SUPERVISOR_REGISTRY
        policy, timeout_s = get_dialog_policy_config()
        SUPERVISOR_REGISTRY.get_or_start(task_id=task_id or "default", cdp_url=resolve_cdp_override(cdp),
                                         dialog_policy=policy, dialog_timeout_s=timeout_s)
    except Exception as exc:
        logger.debug("browser_exec: CDP supervisor attach failed (non-fatal): %s", exc)


def _record_driven_tab(env: dict, task_id: Optional[str]) -> None:
    """Tell the task's vault supervisor which tab this exec's daemon drives, so a later
    ``browser_vault`` fill lands in that tab rather than the first one on the origin."""
    if not (env.get("BU_CDP_WS") or env.get("BU_CDP_URL")):
        return
    from browser.supervisor import SUPERVISOR_REGISTRY
    supervisor = SUPERVISOR_REGISTRY.get(task_id or "default")
    if supervisor is not None:
        supervisor.set_driven_target(harness_current_target(env))


def _create_targets_log() -> Optional[str]:
    try:
        with tempfile.NamedTemporaryFile(prefix="hermes-bu-tabs-", suffix=".log", delete=False) as fh:
            return fh.name
    except OSError:
        return None


def _consume_created_targets(log_path: Optional[str]) -> list[str]:
    if not log_path:
        return []
    try:
        raw = Path(log_path).read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        raw = ""
    finally:
        with contextlib.suppress(OSError):
            os.unlink(log_path)
    return list(dict.fromkeys(line.strip() for line in raw.splitlines() if line.strip()))


def _route_backend(env: dict, session: str, task_id: Optional[str], local: bool,
                   force_local_sidecar: bool = False, real_profile: bool = True) -> Optional[str]:
    """Resolve where the harness connects; returns an error string or None. Real-profile consent runs
    BEFORE provider resolution so a hit short-circuits the cloud path via the BU_CDP_* env contract. Named
    sessions compose with the backend: BU_NAME namespaces the harness daemon (IPC socket, log, pid) and on
    provider backends additionally keys its own cloud browser.

    ``force_local_sidecar`` (a call carrying a private URL) declines the cloud provider for the hybrid local
    sidecar; unlike ``local`` (the consent-gated real-profile browser) it never touches the user's profile."""
    # ``real_profile=False``: this route already fell back, so it stays on its fresh browser instead
    # of swapping browsers mid-task once the profile frees up.
    rp_err = (_resolve_real_profile_cdp(env, force_local=local, cache_key=_backend_cache_key(task_id, session))
              if real_profile else None)
    # local=True is only served by the real-profile route; consent off must not pretend.
    if local and not _has_cdp_env(env) and not _real_profile_consented():
        return ("local=true was requested but browser.use_real_profile is off. Enable it in config.yaml "
                "(browser.use_real_profile: true) or the desktop Settings → Browser section, then retry.")
    # local=True promised the user's own machine: a profile that can't load runs on a fresh LOCAL browser
    # (the sidecar, which never loads the profile), never the cloud one. Without ``local`` the session
    # layer makes the one real-profile-or-fresh decision and reports it (_resolve_local_cdp).
    if local and not _has_cdp_env(env) and (rp_err or not real_profile):
        if keeps_sign_ins(_backend_cache_key(task_id, session, sidecar=True)):
            return (f"{rp_err or 'The chosen browser profile could not be used.'} Nothing was run: the only other local "
                    "browser keeps its own sign-ins (browser.user_data_dir or the bot's screen), so it is not a fresh one. "
                    "Tell the user, or call again without local=true.")
        if rp_err:
            from browser.session_real_profile import real_profile_fallback_note
            env[_REAL_PROFILE_FALLBACK_SENTINEL] = real_profile_fallback_note(rp_err)
        env[_LOCAL_FALLBACK_SENTINEL] = "1"
        force_local_sidecar = True
    return _resolve_backend_cdp(env, task_id, session_name=session,
                                force_local_sidecar=force_local_sidecar)


def _group_popen_kwargs() -> dict:
    """Popen kwargs starting the CLI in its own process group (a new session on POSIX) so a
    timeout can take down every process that inherited the capture pipes, not just the CLI
    child. Windows also hides the console window."""
    def _flags() -> dict:
        if sys.platform != "win32":
            return {}
        from hermes_cli._subprocess_compat import windows_hide_flags
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        return {"creationflags": windows_hide_flags() | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
                "startupinfo": si}
    # detached-spawn: ok — awaited CLI; a timeout kills its whole group (_run_cli_killing_process_group)
    return _quiet(_flags, {}, "Windows hide-flags unavailable") if os.name == "nt" else {"start_new_session": True}


def _clamp_timeout(timeout_s: Any) -> int:
    try:
        return max(_MIN_TIMEOUT_S, min(int(timeout_s), _MAX_TIMEOUT_S))
    except (TypeError, ValueError):
        return _DEFAULT_TIMEOUT_S


# After a whole-group SIGKILL, every pipe holder is dead, so the drain below is normally
# instant; the deadline only guards against a process outside the group still holding a pipe.
_POST_KILL_DRAIN_S = 10.0


def _kill_cli_process_group(proc) -> None:
    """SIGKILL the CLI's whole process group (POSIX; ``start_new_session`` made pgid == pid) or,
    on Windows, its process tree via ``taskkill /T /F`` — the only group-wide kill it offers."""
    if os.name == "nt":
        from hermes_cli._subprocess_compat import windows_hide_flags
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            try:
                from hermes_platform.resolver.windows_system import system_tool  # health: allow PLC0415 -- a partly updated install may lack it
                taskkill = system_tool("taskkill")
            except ImportError:  # partly updated install without the resolver: run it by name
                taskkill = None
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], executable=taskkill,
                           stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10,
                           check=False, creationflags=windows_hide_flags())
        return
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, signal.SIGKILL)  # windows-footgun: ok — POSIX only, the nt branch returned above


def _run_cli_killing_process_group(cmd, code, env, timeout):
    """Run the CLI in its own process group and kill the whole group on timeout.

    ``subprocess.run`` only kills the direct child on ``TimeoutExpired``; a grandchild that
    inherited the stdout/stderr pipes (browser_harness daemon / Chrome helper) is orphaned
    still holding them, and on Windows ``run()``'s unbounded post-kill ``communicate()`` then
    blocks on pipe EOF forever — so the tool call, plus its activity heartbeat, wedges (#106244).
    """
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace", env=env, **_group_popen_kwargs(),
    )
    try:
        stdout, stderr = proc.communicate(input=code, timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_cli_process_group(proc)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.communicate(timeout=_POST_KILL_DRAIN_S)
        raise
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)


# How often a running browser_exec re-checks for the daemon its first call starts.
_OWN_DURING_CALL_S = 0.5
# Harness daemons this process drove: each latches BU_CDP_* at start and outlives every call, so a backend
# swap (/browser connect|disconnect) leaves later calls in the old browser until these are stopped.
_driven_daemons: dict[tuple[str, ...], str] = {}  # daemon identity -> home
_driven_daemons_lock = threading.Lock()
# Owners select tabs, not daemons. Keep them beside the identity used for leases and reloads.
_daemon_owners: dict[tuple[str, ...], set[str]] = {}
# Per driven daemon: calls driving it now, and when the last one started or ended (monotonic), for the
# idle expiry of named daemons (``expire_idle_daemon`` / ``session_lifecycle._stop_idle_named_daemons``). Guarded by ``_driven_daemons_lock``.
_daemon_calls_in_flight: dict[tuple[str, ...], int] = {}
_daemon_last_use: dict[tuple[str, ...], float] = {}
_live_generation = functools.partial(_lazy_call, "browser.session_cdp", "live_cdp_generation", 0,
                                     "live CDP generation lookup failed")  # this profile's publish count
# Route cache key -> whether its last browser_exec ran on the hybrid local sidecar.
_exec_route_is_sidecar: dict[str, bool] = {}
# Route cache key -> the note from its real-profile fallback; that route stays on the fallback browser until the
# user chooses another browser or profile than the one that failed (_real_profile_fallback_choice).
_real_profile_fallback: dict[str, str] = {}
_real_profile_fallback_choice: dict[str, Any] = {}
_real_profile_note_delivered: set = set()


def stop_harness_daemons(home_key: Optional[str] = None) -> None:
    """Stop every harness daemon this process drove (only ``home_key``'s when given), through the
    harness's own identity-checked ``--reload``; the next browser_exec respawns one on the endpoint
    it resolves then."""
    with _driven_daemons_lock:
        daemons = sorted(key for key, home in _driven_daemons.items() if home_key in (None, home))
        for key in daemons:
            _forget_daemon_locked(key)
    _reload_daemons(daemons)


def named_harness_daemons(name: str, home_key: Optional[str] = None) -> list[tuple[str, ...]]:
    """Driven harness daemons whose BU_NAME is ``name`` (only ``home_key``'s when given)."""
    with _driven_daemons_lock:
        return [d for d, home in _driven_daemons.items() if d and d[-1] == name and home_key in (None, "", home)]


def driven_daemon_owners(daemon: tuple[str, ...]) -> tuple[str, ...]:
    """Snapshot the owners this process drove; never hold the registry lock over IPC."""
    with _driven_daemons_lock:
        return tuple(_daemon_owners.get(daemon, ("default",)))


def _forget_daemon_locked(daemon: tuple[str, ...]) -> bool:
    _daemon_last_use.pop(daemon, None)
    _daemon_owners.pop(daemon, None)
    return _driven_daemons.pop(daemon, None) is not None


def forget_driven_daemons(daemons) -> list[tuple[str, ...]]:
    """Untrack these driven harness daemons; returns the ones that were still tracked."""
    with _driven_daemons_lock:
        return [d for d in daemons if _forget_daemon_locked(d)]


# Striped locks a teardown's stop and a call's registration of the same daemon share: a fixed pool, so a
# long-lived gateway does not keep one per session name it ever saw.
_DAEMON_LOCKS = tuple(threading.Lock() for _ in range(64))


def _daemon_lock(daemon: tuple[str, ...]) -> threading.Lock:
    return _DAEMON_LOCKS[hash(daemon) % len(_DAEMON_LOCKS)]


def register_driven_daemon(daemon: tuple[str, ...], owner: Optional[str]) -> None:
    """Track ``daemon`` for the call about to drive it; waits out a teardown stopping it (the call's CLI then
    starts a fresh one)."""
    with _daemon_lock(daemon), _driven_daemons_lock:
        _driven_daemons[daemon] = hermes_home_key()
        if owner:
            _daemon_owners.setdefault(daemon, set()).add(owner)
        _daemon_calls_in_flight[daemon] = _daemon_calls_in_flight.get(daemon, 0) + 1
        _daemon_last_use[daemon] = time.monotonic()


def release_driven_daemon(daemon: tuple[str, ...]) -> None:
    """The call ``register_driven_daemon`` started is over: its daemon's idle clock starts now."""
    with _driven_daemons_lock:
        left = _daemon_calls_in_flight.get(daemon, 0) - 1
        if left > 0:
            _daemon_calls_in_flight[daemon] = left
        else:
            _daemon_calls_in_flight.pop(daemon, None)
        if daemon in _driven_daemons:
            _daemon_last_use[daemon] = time.monotonic()


# Daemon names no idle expiry stops: the unnamed ``default`` daemon (and its sidecar) is one per profile,
# shared by every unnamed call, so it stays bounded without one.
_UNEXPIRED_DAEMON_NAMES = frozenset({"default", sidecar_daemon_name("")})


def idle_named_daemon_candidates(keep=frozenset()) -> list[tuple[tuple[str, ...], str, float]]:
    """``(daemon, home, seconds since this process last used it)`` for named harness daemons this process
    tracks and is not driving now: the candidates for idle expiry (#121095).

    A named session on a route with no session record (an operator ``BU_CDP_URL``/``BU_CDP_WS``, a
    ``/browser connect`` override, Browser Use native cloud) never reaches a teardown, so without expiry its
    daemon lived until gateway exit. ``keep`` holds ``(home, name)`` pairs a live session record still maps
    to (their teardown stops them); a ``(None, name)`` pair, a record without a home, keeps that name in
    every home."""
    wildcard = {name for home, name in keep if not home}
    now = time.monotonic()
    with _driven_daemons_lock:
        return [(d, home, now - _daemon_last_use.get(d, now)) for d, home in _driven_daemons.items()
                if d and d[-1] not in _UNEXPIRED_DAEMON_NAMES and d[-1] not in wildcard
                and (home, d[-1]) not in keep and not _daemon_calls_in_flight.get(d)]


def _pid_file_gone(pid_file: Path) -> bool:
    """True only when ``pid_file`` is proved absent (ENOENT); existing files or other stat errors return False."""
    try:
        pid_file.stat()
        return False
    except FileNotFoundError:
        return True
    except OSError:
        return False


def expire_idle_daemon(daemon: tuple[str, ...], idle_s: float) -> bool:
    """Stop ``daemon`` if no call in ANY process has used it for ``idle_s`` seconds; True when stopped.

    Run under the daemon owner's profile scope, with ``idle_s`` that owner's own inactivity timeout. This
    process's view is checked under the daemon's lock (which registration takes); other processes' use is
    seen through the daemon's leases and shared activity stamp (``browser_harness_lease``), whose window no
    new call can enter until the stop is done."""
    pid_file = harness_pid_file(daemon_env(_base_subprocess_env(), daemon))  # the env --reload stops it with
    with _daemon_lock(daemon):
        now = time.monotonic()
        with _driven_daemons_lock:
            if (daemon not in _driven_daemons or _daemon_calls_in_flight.get(daemon)
                    or now - _daemon_last_use.get(daemon, now) <= idle_s):
                return False
        with harness_lease.expiry_window(pid_file, idle_s) as idle:
            if not idle:
                return False
            # Keep tracking until --reload exits cleanly (or pid_file is proved ENOENT), so a transient
            # CLI or stat failure retries on a later eligible sweep instead of leaking. Pushing
            # _daemon_last_use forward backs off the janitor by one idle_s so persistent failures do not
            # hammer --reload and hold the expiry gate every 30 s.
            if _reload_daemons([daemon]) is False and not _pid_file_gone(pid_file):
                with _driven_daemons_lock:
                    if daemon in _driven_daemons:
                        _daemon_last_use[daemon] = time.monotonic()
                return False
            with _driven_daemons_lock:
                _forget_daemon_locked(daemon)
            return True


def stop_released_daemons(daemons) -> None:
    """``--reload``-stop daemons a teardown already untracked (``forget_driven_daemons``), except any a new call
    registered again since: that check and the stop hold the daemon's lock, which registration takes too."""
    for daemon in daemons:
        with _daemon_lock(daemon):
            with _driven_daemons_lock:
                reused = daemon in _driven_daemons
            if not reused:
                _reload_daemons([daemon])


def stop_driven_daemons(daemons) -> None:
    """Forget and ``--reload``-stop these driven harness daemons."""
    forget_driven_daemons(daemons)
    _reload_daemons(daemons)


def _published_daemon_pid(env: dict) -> Optional[int]:
    """The pid the harness published for the daemon ``env`` drives (``harness_pid_file``: JSON
    ``{"pid", "started"}`` or a bare pid), or None when there is none."""
    try:
        raw = harness_pid_file(env).read_text(encoding="utf-8-sig").strip()
        return int(json.loads(raw)["pid"]) if raw.startswith("{") else int(raw.split()[0])
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return None


def _own_harness_daemon_until_owned(env: dict) -> Optional[bool]:
    """Periodic check while browser_exec runs: own the daemon as soon as it publishes its pid, then
    stop (False). It also stops once the daemon can never be ours (Windows, a managed worker, a daemon
    another Hermes started), instead of re-checking every tick for the whole call."""
    return None if _own_harness_daemon(env) is None else False


def _reload_daemons(daemons) -> bool:  # each ``daemon_identity`` daemon, with its own dirs
    cmd = _find_cli() if daemons else None
    if not cmd:
        return not daemons
    env = _base_subprocess_env()
    all_ok = True
    for daemon in daemons:
        # The CLI imports the helpers, which load a workspace's agent_helpers.py and .env: --reload runs no approved
        # code, so it gets an empty workspace instead of the harness's default one (#157913).
        stopped = False
        with contextlib.suppress(OSError, subprocess.SubprocessError), tempfile.TemporaryDirectory() as empty:
            proc = _run_cli_killing_process_group(
                [*cmd, "--reload"], "", {**daemon_env(env, daemon), "BH_AGENT_WORKSPACE": empty}, 15,
            )
            stopped = proc is None or proc.returncode == 0
        if not stopped:
            all_ok = False
        with _owned_daemon_groups_lock:
            pgid = _owned_daemon_groups.pop(daemon, None)
        if pgid is not None:
            release_process_group_once_empty(pgid)  # a daemon --reload failed to stop stays covered
    return all_ok


# Daemon identity (``daemon_identity``: its dirs + BU_NAME) -> process group of the harness daemon this
# process owns. The harness starts its daemon with start_new_session so it outlives each CLI call (that
# is how a session persists across browser_exec calls), which also means it outlives a SIGKILLed or
# OOM-killed Hermes forever (#121095). Its group goes to this process's owner-death supervisor, so it
# dies with us however we die.
_owned_daemon_groups: dict[tuple[str, ...], int] = {}
_owned_daemon_groups_lock = threading.Lock()


def _own_harness_daemon(env: dict) -> Optional[bool]:
    """Hand the daemon behind ``env``'s BU_NAME to the owner-death supervisor.

    The harness publishes its daemon pid in its runtime dir (``harness_pid_file``: JSON
    ``{"pid", "started"}`` or a bare pid). The daemon is accepted only while it is this user's live
    ``browser_harness.daemon`` leading its own session and its spawn tag names this process, so a
    stale or planted pid file, or a daemon another Hermes started, never reaches the supervisor.
    Runs after every browser_exec (and while a long one runs, until the daemon is owned): a pid
    already owned for this daemon costs one file read.

    Returns True once the daemon is owned, False when it can never be (Windows, a managed worker, a
    daemon another Hermes started), None when there is nothing to own yet."""
    if os.name != "posix":
        return False  # Windows: the harness daemon is outside this process's job; nothing to register.
    from agent.runtime_session_store import is_worker_process
    if is_worker_process():
        # A managed per-turn worker never owns it, so a killed worker does not take the browser the
        # next turn's worker drives along (its clean exit still runs the atexit browser cleanup).
        return False
    import psutil

    daemon = daemon_identity(env)
    pid = _published_daemon_pid(env)
    if pid is None:
        logger.debug("browser_exec: no harness daemon pid published for %s", daemon[-1])
        return None
    try:
        with _owned_daemon_groups_lock:
            if _owned_daemon_groups.get(daemon) == pid:
                return True
        proc = psutil.Process(pid)
        argv = proc.cmdline()
        if (os.getsid(pid) != pid or proc.uids().real != os.getuid()  # windows-footgun: ok — posix-only, returned above
                or argv[argv.index("-m") + 1] != "browser_harness.daemon"):
            return None
        if not spawned_by_this_process(pid):
            return False  # another Hermes on the same BU_NAME started it: that Hermes owns it
    except (OSError, ValueError, IndexError, psutil.Error) as exc:
        logger.debug("browser_exec: no harness daemon to supervise for %s: %s", daemon[-1], exc)
        return None
    with _owned_daemon_groups_lock:
        replaced = _owned_daemon_groups.get(daemon)
        _owned_daemon_groups[daemon] = pid
    own_process_groups([pid])
    register_child(pid, "browser-harness-daemon")
    if replaced is not None:
        release_process_group_once_empty(replaced, timeout=0)  # the daemon it replaced; a survivor stays covered
    return True


def _saved_real_profile_choice() -> Optional[tuple]:
    """The chosen browser and profile; None when the settings can't be read, which matches no choice."""
    try:
        return browser_connect.real_profile_choice()
    except browser_connect.RealProfileSettingsUnreadable:
        return None


def _route_exec(env: dict, session: str, task_id: Optional[str], local: bool, local_sidecar: bool,
                route_key: str) -> tuple[Optional[str], bool]:
    """``_route_backend`` for one browser_exec call; returns ``(error, runs on the local sidecar)``.
    A real-profile fallback is remembered per route: the route keeps its fresh browser and the note
    waits until a result carries it (``_take_real_profile_note``). A new browser or profile choice is tried again."""
    choice = _saved_real_profile_choice()
    if _real_profile_fallback_choice.get(route_key, choice) != choice:
        _real_profile_fallback_choice.pop(route_key, None)
        _real_profile_fallback.pop(route_key, None)
        _real_profile_note_delivered.discard(route_key)
    try:
        route_err = _route_backend(env, session, task_id, local, force_local_sidecar=local_sidecar,
                                   real_profile=route_key not in _real_profile_fallback)
    except browser_connect.RealProfileSettingsUnreadable as exc:  # changed while this call was being routed
        route_err = f"The user's browser profile can't be used: {exc} Nothing was run."
    note = env.pop(_REAL_PROFILE_FALLBACK_SENTINEL, None)
    if note:
        _real_profile_fallback.setdefault(route_key, note)
        # One saved meanwhile may be the one that failed: then the next call tries again.
        _real_profile_fallback_choice.setdefault(route_key, choice if choice == _saved_real_profile_choice() else None)
    return route_err, local_sidecar or bool(env.pop(_LOCAL_FALLBACK_SENTINEL, None))


def _route_exec_current(env: dict, session: str, task_id: Optional[str], local: bool,
                        local_sidecar: bool, route_key: str) -> tuple[dict, Optional[str], bool, int]:
    """``_route_exec`` on a copy of ``env`` -> ``(routed env, error, sidecar, generation)``, re-routed (at
    most 3 tries) when /browser connect published meanwhile; ``_reload_if_republished`` covers dispatch."""
    for _attempt in range(3):
        routed = dict(env)
        generation = _live_generation()
        route_err, sidecar = _route_exec(routed, session, task_id, local, local_sidecar, route_key)
        if route_err or _live_generation() == generation:
            break
    return routed, route_err, sidecar, generation


def _reload_if_republished(env: dict, generation: int) -> None:
    """Stop this call's daemon if the profile published a new endpoint while it spawned on the old one."""
    if _live_generation() == generation:
        return
    stop_driven_daemons([daemon_identity(env)])


def _replace_superseded_daemon(env: dict) -> None:
    """Stop this call's daemon when it still drives the real-profile copy of an earlier choice, which another Hermes
    process keeps running: the harness would refuse every call for the browser now chosen. The check and the stop
    share the gate calls start through, so of two calls after a switch the later never stops the earlier's daemon."""
    # A crashed browser leaves its endpoint file behind, and the port may since be this call's own browser's.
    superseded = (_quiet(superseded_copy_endpoints, set(), "Superseded real-profile lookup failed")
                  - {urlsplit(env.get("BU_CDP_WS") or env.get("BU_CDP_URL") or "").netloc})
    if not superseded or harness_endpoint(env) not in superseded:
        return
    daemon = daemon_identity(env)
    with _daemon_lock(daemon), harness_lease.replace_window(harness_pid_file(env)) as held:
        if held and harness_endpoint(env) in superseded:
            logger.info("browser_exec: the chosen browser profile changed; restarting browser helper %s", daemon[-1])
            _reload_daemons([daemon])


def _take_real_profile_note(route_key: str) -> dict:
    """The fallback note for the first result this route returns after falling back, then nothing."""
    if route_key not in _real_profile_fallback or route_key in _real_profile_note_delivered:
        return {}
    _real_profile_note_delivered.add(route_key)
    return {"real_profile_unavailable": _real_profile_fallback[route_key]}


def _no_code_error(code: str) -> Optional[str]:
    if not code or not code.strip():
        return ("No code provided. Pass Python that uses the pre-imported helpers, e.g. "
                "new_tab(\"https://example.com\") then print(page_info()).")
    return None


_STOPPED_BEFORE_START = "browser_exec did not run: a stop was requested before it started."


def _exec_refusal(code: str, verdict: _CodeUrlVerdict,
                  task_id: Optional[str]) -> tuple[Optional[str], Optional[dict[str, Optional[str]]]]:
    """``(refusal, pins)``: the tool error refusing ``code`` (a blocked URL, an unshowable workspace file, or no
    approval), else None; and, for a script a person or the smart approver reviewed, the digests of the workspace
    files they saw (``WorkspaceSnapshot.digests()``), which the harness and its daemon are held to
    (``browser/harness_launcher.py``). browser_exec spawns a local Python harness (never sandboxed by
    terminal.backend, whichever browser it drives) that imports the workspace ``agent_helpers.py`` and loads its
    ``.env`` before the code, so all of it passes execute_code's whole-script approval guard, under its own approval
    key so an answer for one tool never covers the other (#157913)."""
    if verdict.blocked:
        return tool_error(verdict.blocked), None
    shown: Optional[WorkspaceSnapshot] = None

    def script() -> str:
        nonlocal shown
        shown = WorkspaceSnapshot.read(_workspace_dir(task_id))
        return code + shown.listing()

    try:
        guard = check_execute_code_guard(script, "local", tool="browser_exec")
    except UnshowableWorkspaceFile as exc:
        return tool_error(f"browser_exec was not run: {exc}, so the approval could not show everything "
                          "this call would run. Remove or fix that file and retry."), None
    if not guard.get("approved", False):
        return tool_error(guard.get("message") or "browser_exec blocked by approval guard.",
                          user_summary=guard.get("user_summary"), **policy_stop_fields(guard)), None
    if guard.get("user_approved"):  # a stale interrupt from the approval wait must not kill the approved run
        clear_current_thread_interrupt()
    if hard_stop_pending():  # an explicit stop is not stale, whatever approved the code
        return tool_error(_STOPPED_BEFORE_START), None
    # Configured decisions that review nothing (YOLO, mode off, cron/unattended policy, a session grant) stay as
    # they were: no pin.
    reviewed = shown is not None and (guard.get("user_approved") or guard.get("smart_approved"))
    return None, (shown.digests() if reviewed else None)


def _own_conversation_tab(env: dict, conversation: Optional[str]) -> None:
    """Make ``conversation`` the tab owner of an unnamed call. Those calls share one daemon, where each owner keeps
    its own tab: on a shared browser no conversation reads or navigates another's page (#141692)."""
    if conversation:
        # Hashed: the harness puts part of any owner that is not plain hex into the tab's title, where the page
        # can read it.
        env["BH_OWNER"] = hashlib.sha256(conversation.encode()).hexdigest()[:20]


def _dispatch_pinned(task_id: Optional[str], session_cache_key: str, bot_desktop_browser: bool, dispatch):
    """Run ``dispatch`` under a pin for the task AND its session-cache key: a 180 s run outlives the idle
    timeout, and the supervisor must not be reaped between the CLI finishing and ``_record_driven_tab``.
    Named sessions records live under their own key (``bu-named-<session>``), which ``owner_task_id`` cannot
    map to the task, so that key is pinned as well."""
    pin_keys = tuple(dict.fromkeys((task_id or "default", session_cache_key)))
    with contextlib.ExitStack() as pin:
        for pin_key in pin_keys:
            pin.enter_context(session_lifecycle.pin_session_activity(pin_key))
        if bot_desktop_browser:
            # health: allow PLC0415 -- only the Bot Desktop fenced route needs the session module here
            from browser.session import run_fenced
            return run_fenced({"features": {"local": True}}, dispatch)
        return dispatch()


def browser_exec(code: str, session: str = "", timeout_s: int = _DEFAULT_TIMEOUT_S,
                 task_id: Optional[str] = None, local: bool = False, conversation: Optional[str] = None):
    """Run Python code through the browser-use CLI, and return its output. ``conversation`` (default
    ``task_id``) owns the tab a call without ``session`` drives."""
    from tools.context import hosted_tool_refusal
    from tools.registry import tool_error, tool_result
    # A direct (non-dispatch) entry meets the same allowlist, before any setup.
    if refusal := hosted_tool_refusal("browser_exec") or _no_code_error(code):
        return tool_error(refusal)

    # The verdict is carried into the route, never re-derived: the predicate resolves DNS, so a second
    # evaluation could relax the floor and still pick the cloud for a rebinding host.
    verdict = _code_url_verdict(code)
    refusal, pins = _exec_refusal(code, verdict, task_id)
    if refusal:
        return refusal

    # One endpoint per call: any private URL sends the whole call to the local sidecar. A call with no URL
    # literal stays on the route the previous call took.
    route_key = _backend_cache_key(task_id, session)
    local_sidecar = verdict.local_sidecar if _URL_RE.search(code) else _exec_route_is_sidecar.get(route_key, False)

    cmd = _find_cli()
    if not cmd:
        return tool_error("browser-harness is missing from Hermes's Python environment. "
                          "Run `hermes update` to re-sync it.")

    env = _base_subprocess_env()
    if session:
        if not _SESSION_RE.match(session):
            return tool_error(f"Invalid session name {session!r}: use 1-64 letters, digits, "
                              "dashes, or underscores (e.g. 'r7k2').")
        env["BU_NAME"] = session
    else:
        _own_conversation_tab(env, conversation or task_id)
    env, route_err, local_sidecar, generation = _route_exec_current(
        env, session, task_id, bool(local), local_sidecar, route_key)
    if route_err:
        return tool_error(route_err)
    if local_sidecar:
        env["BU_NAME"] = sidecar_daemon_name(session)
    _exec_route_is_sidecar[route_key] = local_sidecar
    local_engine = env.pop(_BOT_DESKTOP_BROWSER_SENTINEL, None)
    bot_desktop_browser = bool(local_engine)
    _exec_local_engine.set(local_engine)  # only local browsers carry the sentinel

    # SHARED browser (/browser connect CDP override): pin each named session to its own tab (see
    # _OWN_TAB_PREAMBLE). Private per-name browsers skip this — nothing to collide with.
    private_browser = env.pop(_PRIVATE_BROWSER_SENTINEL, None)  # always pop: never exported to the CLI
    cloud_fallback = _take_cloud_fallback_note(env)
    if session and not private_browser:
        code = _OWN_TAB_PREAMBLE + code
    # Every backend: capture_screenshot() falls back to jpeg instead of hanging on a png a hidden tab never
    # renders; only on a cloud or Bot Desktop browser are tabs brought to the front (tools/browser_use_shot.py).
    cmd = harness_command(cmd, activate=env.pop(_CLOUD_BROWSER_SENTINEL, None) or ACTIVATE_NEVER,
                          pins=pins)
    session_cache_key = (env.pop(_REAL_PROFILE_KEY_SENTINEL, None)
                         or _backend_cache_key(task_id, session, sidecar=local_sidecar))

    workspace = _workspace_dir(task_id)
    if workspace:
        env["BH_AGENT_WORKSPACE"] = workspace

    # BU_AUTOSPAWN makes the CLI start a Browser Use cloud browser when no local
    # Chrome/CDP endpoint is reachable (their API key authenticates it)
    if "BU_AUTOSPAWN" not in env and is_legacy_browser_use_cloud_config(_read_browser_cfg()):
        env["BU_AUTOSPAWN"] = "1"

    timeout = _clamp_timeout(timeout_s)
    started = time.time()
    voided: dict[str, Any] = {}  # added to a takeover's result, which replaces this call's own

    def dispatch() -> dict[str, Any]:
        if bot_desktop_browser and _real_profile_consented():
            _replace_superseded_daemon(env)
        _attach_vault_supervisor(env, task_id)
        daemon = daemon_identity(env)
        try:
            lease = harness_lease.acquire(harness_pid_file(env))  # other processes' expiry sees this call
        except harness_lease.GateBusy as exc:
            return {"error_result": tool_error(
                f"Nothing was run: {exc}. Retry the same call in a few seconds.", retryable=True)}
        try:  # from here on the lease and this call's registration are released however setup ends
            # Only a named session's teardown reads the owners; the shared daemon would collect one per conversation.
            register_driven_daemon(daemon, harness_owner(env) if session else None)
            if daemon[-1] not in _UNEXPIRED_DAEMON_NAMES:  # its idle expiry runs on the janitor, on every route
                session_lifecycle.start_cleanup_thread()
            targets_log = _create_targets_log()
            if targets_log:
                env[CREATED_TARGETS_ENV] = targets_log
            # The first call starts the daemon and may run long (navigation, user code): own it as soon as
            # it publishes its pid, so a Hermes killed mid-call takes it along (the call's end owns it too).
            from agent.periodic_scheduler import schedule
            owning = schedule(lambda: _own_harness_daemon_until_owned(env), _OWN_DURING_CALL_S)
            try:
                # Browser setup can take seconds, and the CLI never polls the interrupt once started.
                if hard_stop_pending():
                    return {"error_result": tool_error(_STOPPED_BEFORE_START)}
                voided.update(cloud_fallback)  # from here on the script may act in that browser
                return {"proc": _run_cli_killing_process_group(cmd, code, env, timeout)}
            except subprocess.TimeoutExpired:
                return {"error_result": tool_error(
                    f"browser-use exec timed out after {timeout}s. Clicks, typing or submits may already have taken "
                    "effect, and the daemon may still be working. Check the page for confirmation; an unchanged page "
                    "does not prove failure. Do not repeat an action that could have a second effect while its outcome is unknown. For "
                    f"longer work use a larger timeout_s (max {_MAX_TIMEOUT_S}), or split it into several calls that "
                    "append to workspace files — anything already written to the workspace is preserved.",
                    **cloud_fallback,  # the script may have acted in that browser
                )}
            except OSError as e:
                return {"error_result": tool_error(f"Failed to launch browser-use CLI: {e}")}
            finally:
                env.pop(CREATED_TARGETS_ENV, None)
                owning.cancel(wait=5)  # an in-flight check finishes before the post-call one runs
                if created := _consume_created_targets(targets_log):
                    record_session_created_targets(
                        session_cache_key, created,
                        cdp_url=env.get("BU_CDP_WS") or env.get("BU_CDP_URL") or "",
                    )
                _record_driven_tab(env, task_id)  # only a call that ran: the supervisor is this call's browser's
        finally:
            release_driven_daemon(daemon)
            harness_lease.release(lease)

    # The command and the driven-tab record live under one pin (task + session-cache key).
    dispatched = _dispatch_pinned(task_id, session_cache_key, bot_desktop_browser, dispatch)
    _reload_if_republished(env, generation)
    _own_harness_daemon(env)
    if "proc" not in dispatched:
        if "error_result" in dispatched:
            return dispatched["error_result"]
        return tool_result({**dispatched, **voided})
    proc = dispatched["proc"]

    # browser_vault fill registers injected values with this forced model-egress
    # boundary. Preserve raw stdout only for screenshot-path detection below.
    result = {
        "success": proc.returncode == 0,
        "exit_code": proc.returncode,
        "output": redact_sensitive_text(proc.stdout, force=True),
    }
    if workspace:
        result["workspace"] = workspace
    if session:
        result["session"] = session
    result.update(_take_real_profile_note(route_key))
    result.update(cloud_fallback)
    stderr = redact_sensitive_text((proc.stderr or "").strip(), force=True)
    if len(stderr) > _STDERR_CAP_CHARS:
        stderr = stderr[:_STDERR_CAP_CHARS] + "\n… (stderr truncated)"
    if stderr:
        result["stderr"] = stderr
    screenshot = _find_screenshot(proc.stdout, started, stderr=proc.stderr or "",
                                 workspace=workspace,
                                 scan_workspace=proc.returncode != 0 and not proc.stdout.strip())
    if screenshot:
        result["screenshot_path"] = screenshot
    # The diagnostic is applied before the native-screenshot fast path returns, or a vision model
    # gets the image and loses the log tail that explains why the run failed.
    _apply_failure_diagnostic(result, proc, workspace, started)
    native = _native_screenshot_result(result, screenshot) if screenshot else None
    if native is not None:
        return native
    return tool_result(result)


_HEADER_BASE = (
    "Drive a real browser for JS pages, logins, forms and clicks (Browser Use CLI). `code` runs as full "
    "Python (stdlib available); print(...) any data you need back. Start `code` with a one-line "
    "comment describing the step for the user in plain language, max 60 chars "
    "(e.g. `# Searching Amazon for paper towels`) — the UI shows it as the step label.\n\n"
    "STATE: the browser session and workspace persist across calls; Python variables do NOT (fresh "
    "interpreter each call). The workspace dir is $BH_AGENT_WORKSPACE (also `workspace` in every result); "
    "functions defined in agent_helpers.py there are auto-imported into every call. For multi-item tasks "
    "('all N products / every entry'), append each batch to a JSON/CSV file in the workspace, then read it "
    "back and aggregate in code — dedupe/count/sort with Python, not in your head — and verify the "
    "collected count against what was asked before answering.\n\n"
    "Batch each sub-procedure (navigate, wait, extract, act) into one call, but for long extractions "
    "prefer several medium calls that append to workspace files over "
    "one giant call, so progress survives timeouts."
)

_HEADER_VISION = (
    " Screenshots are attached to your context automatically: when the exec output contains a "
    "capture_screenshot() path, the image arrives with this tool's result and you inspect it directly "
    "with your own vision — never send browser screenshots to a separate vision tool."
)

_TEXT_FIRST = (
    "page_info() for state, js() for reading/extracting DOM text, fill_input(selector, text) for inputs, and "
    "js(\"document.querySelector('…').click()\") for clicks."
)

# The non-native header states a transport fact (screenshots do not ride back inside THIS
# tool's results: routing is not ``native`` — e.g. an explicit ``auxiliary.vision`` pin — or
# the route rejects tool-result media), never a verdict on the model's own vision: models
# quote "your model cannot view images" against themselves and skip user images (#131568).
# tools.schemas.get_tool_definitions() appends the vision_analyze pointer after
# SCREENSHOTS_DETACHED when the session actually has that tool.
SCREENSHOTS_DETACHED = " Screenshots are not attached to this tool's results."

_HEADER_TEXT_ONLY = SCREENSHOTS_DETACHED + " Work text-first: " + _TEXT_FIRST

# Lightpanda: no graphical renderer, and one CDP connection holds one page — a second
# Target.createTarget fails with TargetAlreadyLoaded (drop the new_tab() sentence once
# lightpanda-io/browser#1962 lands).
_HEADER_LIGHTPANDA = (
    " The local engine is Lightpanda (no graphical renderer, one page per session): capture_screenshot() "
    "is unavailable, so work text-first: " + _TEXT_FIRST + " Navigate with new_tab(url) exactly once, then "
    "goto_url(url) for every later navigation — a second new_tab() fails with TargetAlreadyLoaded."
)

# Pinned quick-reference for the CLI's pre-imported helpers, replacing the live
# ``browser-use skill`` fetch (uncontrolled third-party text in every schema: version
# drift, supply-chain exposure, byte-unstable prompt). A/B benchmarked ~equal.
_HELPERS_DIGEST = (
    "\n\nHELPERS (pre-imported): new_tab(url) opens/navigates (use for the FIRST navigation), goto_url(url) "
    "navigates the current tab, wait_for_load() after navigation, page_info() summarizes the current page "
    "state, js(expr) evaluates a JS expression and returns its value (js('document.title'); wrap function "
    "bodies as js('(() => {...})()') — a bare '() => {...}' returns the function itself, uncalled), "
    "fill_input(selector, text) types into inputs, click_at_xy(x, y) clicks viewport coordinates, "
    "capture_screenshot() saves and prints a screenshot path, cdp('Domain.method', **kwargs) is raw CDP — "
    "cdp('Accessibility.getFullAXTree')['nodes'] lists every element's role/name/backendDOMNodeId (filter "
    "in Python before printing; it is thousands of nodes), then cdp('DOM.getBoxModel', backendNodeId=n) "
    "gives click coordinates. ensure_real_tab() recovers from a stale/internal tab. Login walls: never guess "
    "credentials; see the vault note below if present, otherwise stop and ask the user."
)


def _description_header() -> str:
    """Header tailored to whether screenshots ride back natively in this tool's results."""
    if _lazy_call("browser.lightpanda", "lightpanda_engine_status", (False, ""),
                  "lightpanda engine status unavailable")[0]:  # no screenshots, whatever the model sees
        return _HEADER_BASE + _HEADER_LIGHTPANDA
    if _lazy_call("tools.vision_tools", "_should_use_native_vision_fast_path", False, ""):
        return _HEADER_BASE + _HEADER_VISION
    return _HEADER_BASE + _HEADER_TEXT_ONLY


def _dynamic_schema_overrides() -> dict:
    overrides: dict = {"description": _description_header() + _HELPERS_DIGEST}
    # ``local`` exists ONLY when the user consented to real-profile browsing — everyone
    # else's schema carries zero extra surface. The caller memoizes on config.yaml mtime,
    # so toggling consent applies next session, not mid-chat.
    if _real_profile_consented():
        props = dict(BROWSER_EXEC_SCHEMA["parameters"]["properties"])
        props["local"] = {
            "type": "boolean", "default": False,
            "description": ("Drive the user's own local browser (a Hermes-managed copy of their real "
                            "default-Chromium profile, logins/cookies included) instead of the configured "
                            "cloud browser backend. Use when the user asks to act as themselves — their "
                            "accounts, their sessions. No-op when the backend is already local."),
        }
        overrides["parameters"] = {**BROWSER_EXEC_SCHEMA["parameters"], "properties": props}
    return overrides


BROWSER_EXEC_SCHEMA: dict[str, Any] = {
    "name": "browser_exec",
    # Static fallback description, used only when the managed CLI is unavailable
    "description": (_HEADER_BASE + _HELPERS_DIGEST
                    + "\n\n(The browser-use CLI is not installed yet. Install it with `hermes tools` (Browser Automation → Browser Use).)"),
    "parameters": {
        "type": "object",
        "properties": {
            "code": {"type": "string", "description": "Python using the pre-imported browser helpers."},
            "session": {"type": "string", "description": "Named isolated browser session — its own daemon and (on cloud backends) own browser, so concurrent tasks don't share tabs. Reuse the same name on every related call; omit it to drive this conversation's own tab."},
            "timeout_s": {"type": "integer", "default": _DEFAULT_TIMEOUT_S,
                          "description": "Max seconds to wait for the code to finish.", "maximum": _MAX_TIMEOUT_S},
        },
        "required": ["code"],
    },
}


# browser_exec is additionally gated at tool-definition time — sessions whose toolsets
# lack ``terminal`` never see it (tools.schemas._compute_tool_definitions). check_fn only
# answers "is browser-harness importable"; surface policy lives with the session.
from tools.registry import registry


# The LOCAL browser this context's browser_exec call ran on ("local" Chromium or "lightpanda", from its session),
# else None: a configured cloud provider did not serve a hybrid ::local sidecar, cloud-fallback or real-profile
# call, and browser.engine read afterwards may name another engine than the session's, so neither labels it.
_exec_local_engine: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("browser_exec_local_engine",
                                                                                   default=None)


def _handle_browser_exec(args: dict, **kw):
    """Registry handler; each call counts against the backend that served it (shared metrics, opt-in)."""
    from hermes_cli.observability.shared_metrics_loop import record_browser_call
    from browser.session_cloud import browser_backend_name
    token = _exec_local_engine.set(None)
    try:
        return record_browser_call(lambda: browser_exec(
            code=args.get("code", ""), session=args.get("session", "") or "",
            timeout_s=args.get("timeout_s", _DEFAULT_TIMEOUT_S), task_id=kw.get("task_id"),
            local=bool(args.get("local", False)),
            # task_id is new on every turn of some surfaces (hermes -q, kanban workers); the session id is not.
            conversation=kw.get("session_id"),
        ), lambda: browser_backend_name(local_engine=_exec_local_engine.get()))
    finally:
        _exec_local_engine.reset(token)


registry.register(
    name="browser_exec",
    toolset="browser-use",
    schema=BROWSER_EXEC_SCHEMA,
    handler=_handle_browser_exec,
    check_fn=browser_exec_available,
    dynamic_schema_overrides=_dynamic_schema_overrides,
    emoji="🌐",
    compat_args=("local",),  # advertised only when a local browser is on offer
)
