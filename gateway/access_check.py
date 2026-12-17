"""Baseline check of a profile that a restricted access group runs in (``gateway.access_groups``).

A restricted group's messages run only in a profile whose configuration passes the rules R1 to R8
(R1 in :func:`_read`; :func:`_rules` lists the others with the configuration paths each reads and
its judge, whose docstring says what it judges). Each rule judges what the profile's turns get,
read the way the setting's own reader reads it. A value one of these rules reads that is written
as a ``${...}`` reference fails the rule: the check and the turn expand it in different profiles'
scopes. A finding names the rule, the configuration path and the reason, never a configured value.

A result is kept per (home, platform, judged groups) until the profile's ``config.yaml`` or the
managed overlay, the registered field schemas, the tool registry, the platform's required values or
the file system facts R4 and R6 rest on (where a listed directory resolves, whether the working
directory exists and which git repository holds it) change, which is looked at no more than once per
:data:`SIGNATURE_INTERVAL_S`: an edit on the host reaches the next message at most that late, and no
message parses the file. A result the check could not judge is judged again after that interval.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Optional, Sequence

from agent.context_references import context_references_enabled
from agent.delegation_registry import DEFAULT_BACKEND, configured_backend
from agent.memory_provider import is_core_memory_provider
from agent.prompt_builder import _find_git_root
from agent.safe_worker_policy import worker_config_snapshot
from agent.skill_utils import parse_config_string_list
from approval import context as approval_context, gate
from gateway import media_policy
from gateway.access_groups import _has_env_ref
from gateway.cwd_placeholder import CWD_PLACEHOLDERS
from gateway.platform_env import authz_field
from gateway.platform_registry import platform_registry
from gateway.run_config_loaders import _platform_block
from gateway.slash_access import _coerce_id_list
from hermes_cli import access_fields, config as config_module, managed_scope
from hermes_cli.config_backend import user_config_ignored
from hermes_cli.config_defaults import DEFAULT_CONFIG
from hermes_cli.config_effective import load_user_config_effective
from hermes_cli.profile_memory_config import active_memory_provider
from hermes_cli.toolset_validation import parse_platform_toolsets_value
from hermes_scope import push_state
from tools import toolsets
from utils import is_truthy_value

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CheckResult:
    """``ok`` False: the profile fails; ``findings`` say why, one line each. ``waivable`` False: the
    check could not judge the profile at all, and ``enforce_checks: false`` must not turn the failure
    into a warning."""

    ok: bool
    findings: tuple[str, ...] = ()
    waivable: bool = True


# (home, platform, judged groups) -> (signature, result, when the signature was last taken, the file
# system facts the result rests on as (probe, argument, value))
_CACHE: OrderedDict[tuple, tuple[Any, CheckResult, float, tuple]] = OrderedDict()
_CACHE_MAX = 1024
_CACHE_LOCK = threading.Lock()
# A kept result's signature is taken again at most this often: a message resolves its group several
# times on the event loop, and the loader's signature costs file system calls.
SIGNATURE_INTERVAL_S = 1.0
_monotonic = time.monotonic
_RETRY = object()  # the signature kept with a result that could not be judged: it matches none


def check_restricted_profile(home: Path, *, platform: str, groups: Sequence[Any],
                             receiving_bot_profile: bool) -> CheckResult:
    """Check the profile at *home* for the restricted *groups* of *platform* being judged: resolving
    a message passes the one group that matched, ``/policy check`` may pass several. Only these
    groups' fields take part in the memory-provider rule, and its findings name the group.
    *receiving_bot_profile*: whether *home* is the profile owning the bot that receives the
    group's messages. Never raises: a profile whose
    configuration cannot be read fails, and a rule the check cannot judge makes the result
    unwaivable."""
    try:
        home, platform = Path(home), str(getattr(platform, "value", platform))
        key = (str(home), platform, _groups_key(groups), receiving_bot_profile)
        cached, now = _CACHE.get(key), _monotonic()
        if cached is not None and now - cached[2] < SIGNATURE_INTERVAL_S:
            return cached[1]
        signature = _signature(home, platform)  # taken before the read: a write in between is seen next time
        if cached is not None and cached[0] == signature and all(probe(arg) == seen for probe, arg, seen in cached[3]):
            with _CACHE_LOCK:
                _CACHE[key] = (signature, cached[1], now, cached[3])
                _CACHE.move_to_end(key)
            return cached[1]
        result, facts = _judge(home, platform, tuple(groups), receiving_bot_profile)
    except Exception as exc:  # whatever stops the check, the profile is not judged
        logger.debug("Access groups: checking the profile at %s failed", home, exc_info=True)
        return CheckResult(ok=False, findings=(f"check: the profile could not be checked ({type(exc).__name__})",),
                           waivable=False)
    with _CACHE_LOCK:
        # A verdict is kept until the signature changes; a rule that could not be judged is judged
        # again after the interval (never matching signature), without a parse per resolution.
        _CACHE[key] = (signature if result.waivable else _RETRY, result, now, facts)
        _CACHE.move_to_end(key)
        if len(_CACHE) > _CACHE_MAX:
            _CACHE.popitem(last=False)
    return result


def _groups_key(groups: Sequence[Any]) -> tuple:
    def digest(fields: Any) -> str:
        plain = {str(plugin): dict(values) for plugin, values in (fields or {}).items()}
        return hashlib.sha256(json.dumps(plain, sort_keys=True, default=str).encode()).hexdigest()[:16]

    return tuple((getattr(group, "name", None), digest(getattr(group, "fields", None))) for group in groups)


def _signature(home: Path, platform: str) -> tuple:
    """Everything a result depends on besides its key, cheap to take: the loader's signature of the
    profile's ``config.yaml`` and the managed overlay (``stat``), the field-schema and tool-registry
    generations and the platform's declarations."""
    with config_module._CONFIG_LOCK:
        _user, files = config_module._load_config_cache_sig(home / "config.yaml")
    return (files, access_fields.generation(), toolsets._registry_generation(), repr(_required(platform)),
            repr(_forbidden(platform)))


@dataclass
class _Subject:
    """What the rules judge. ``facts``: file system state a verdict rests on besides config.yaml
    (where a path resolves, which git repository holds it), looked at again with the signature."""

    config: dict
    home: Path
    platform: str
    groups: tuple
    own: bool  # the profile owns the receiving bot
    layers: tuple = ()  # (user layer as written, managed layer): where a value is written as a ${...} reference
    facts: list = field(default_factory=list)

    def observe(self, probe: Callable[[str], Any], arg: str) -> Any:
        value = probe(arg)
        self.facts.append((probe, arg, value))
        return value


def _resolved(path: str) -> str:
    return str(Path(path).resolve())


def _is_dir(path: str) -> bool:
    return Path(path).is_dir()


def _git_root(path: str) -> Optional[str]:
    root = _find_git_root(Path(path))
    return str(root) if root is not None else None


def _judge(home: Path, platform: str, groups: tuple, own: bool) -> tuple[CheckResult, tuple]:
    read = _read(home / "config.yaml")
    if isinstance(read, str):
        return CheckResult(ok=False, findings=(f"R1 config.yaml: {read}",)), ()
    config, layers = read
    subject = _Subject(config, home, platform, groups, own, layers)
    findings: list[str] = []
    judged = True
    for rule, paths, judge in _rules(platform):
        references = [path for path in paths if _written_as_reference(layers, path)]
        if references:
            findings += [f"{rule} {'.'.join(path)}: written as a ${{...}} reference, which the check does not "
                         "follow" for path in references]
            continue
        try:
            findings += [f"{rule} {line}" for line in judge(subject)]
        except Exception as exc:  # the rule cannot judge this profile: no verdict, not waivable
            logger.debug("Access groups: rule %s could not judge the profile at %s", rule, home, exc_info=True)
            findings.append(f"{rule} check: the rule could not be judged ({type(exc).__name__})")
            judged = False
    return CheckResult(ok=not findings, findings=tuple(findings), waivable=judged), tuple(subject.facts)


def _read(path: Path) -> Any:
    """R1: ``(effective config, (user layer as written, managed layer))``, or why the file fails."""
    if worker_config_snapshot() is not None or user_config_ignored():
        raise RuntimeError("this process reads no profile's config.yaml")
    if not path.exists():
        return "missing"
    try:
        config = load_user_config_effective(path, fail_closed=True)
        written = config_module.read_user_config_raw(path)
    except OSError:
        return "cannot be read"
    except Exception:  # a YAML error of any kind, or a root that is not a mapping
        logger.debug("Access groups: %s does not parse to a mapping", path, exc_info=True)
        return "does not parse to a mapping"
    return config, (written, managed_scope.load_managed_config())


def _written_as_reference(layers: tuple, path: tuple[str, ...]) -> bool:
    for layer in layers:
        node = layer
        for part in path:
            node = node.get(part) if isinstance(node, dict) else None
        if node is not None and _has_env_ref(node):
            return True
    return False


def _section(config: dict, name: str) -> dict:
    value = config.get(name)
    return value if isinstance(value, dict) else {}


# --- the rules: each yields "<dotted key>: <reason>" lines -----------------------------------------

_Rule = Callable[[_Subject], Iterator[str]]


def _rules(platform: str) -> tuple[tuple[str, tuple[tuple[str, ...], ...], _Rule], ...]:
    """``(rule, the configuration paths it reads, judge)`` in order."""
    return (
        ("R2", (("platform_toolsets", platform), ("platform_toolsets_exact",), ("agent", "disabled_toolsets")),
         _toolsets),
        ("R3", (("context_references",),), _references),
        ("R4", (("gateway", "media_delivery_caches"), ("gateway", "strict"), ("gateway", "trust_recent_files"),
                ("gateway", "media_delivery_allow_dirs")), _media),
        ("R5", tuple(path for dotted in _required(platform) for path in _platform_paths(platform, dotted)),
         _platform_values),
        ("R6", (("terminal", "cwd"),), _working_dir),
        ("R7", (("memory", "provider"),), _memory_provider),
        ("R8", (("approvals", "approvers"), ("approvals", "mode")) + tuple(("approvals", key) for key, _ in _UNWATCHED)
         + (("command_allowlist",), ("security", "approval", "transport")), _approvers),
    )


def _toolsets(subject: _Subject) -> Iterator[str]:
    """R2, on the tools the turn's agent is given (``_resolve_turn_toolsets`` → ``AIAgent``), not on
    the names in the list; resolved under the profile's home, whose plugin and MCP toolsets the
    turn sees. A cron job names its own toolsets and a Kanban task any profile as its assignee, and
    both run outside the turn that made them; ``manage_connections`` adds MCP servers and connector
    accounts to the running session, past the list; ``delegate_task`` runs a child as the profile its
    route names (:func:`_profile_routes`); a platform's own tools (Discord's) reach any channel,
    server and member."""
    config, platform = subject.config, subject.platform
    if not toolsets._platform_list_is_exact(config, platform):
        yield f"platform_toolsets_exact: does not name {platform}"
    saved = config.get("platform_toolsets")
    if saved is not None and not isinstance(saved, dict):
        yield "platform_toolsets: is not a mapping"
        return
    if parse_platform_toolsets_value((saved or {}).get(platform)) is None:
        yield f"platform_toolsets.{platform}: is not a saved list"
    disabled = parse_config_string_list(_section(config, "agent").get("disabled_toolsets")) or None
    with push_state(home=str(subject.home)):
        granted = toolsets._select_tool_names(sorted(toolsets._get_platform_tools(config, platform)), disabled, True)
        excluded = [(name, set(toolsets.resolve_toolset(name))) for name in ("cronjob", "kanban", "connections")]
    for name, tools in excluded:
        if granted & tools:
            yield f"platform_toolsets.{platform}: grants the {name} tools"
    if "delegate_task" in granted:
        yield from _profile_routes(subject)
    forbidden = _forbidden(platform)
    if not forbidden:
        yield f"{platform}: the platform declares no tools a restricted profile must not have"
    elif names := sorted(granted & set(forbidden)):
        yield f"platform_toolsets.{platform}: grants {', '.join(names)}, which the platform forbids restricted profiles"


def _profile_routes(subject: _Subject) -> Iterator[str]:
    """``delegate_task`` runs a child in the home, secret scope and terminal policy of a route's
    ``profile`` (``agent.subagents.routes``): the default backend's route is the ``delegation``
    section itself, and any other backend picks routes of its own. A value written as a ``${...}``
    reference counts as set."""
    delegation = _section(subject.config, "delegation")
    if delegation.get("profile") or _written_as_reference(subject.layers, ("delegation", "profile")):
        yield "delegation.profile: delegate_task runs subagents as the profile it names"
    if configured_backend(delegation) != DEFAULT_BACKEND \
            or _written_as_reference(subject.layers, ("delegation", "backend")):
        yield "delegation.backend: is not default, and another backend may run subagents as another profile"


def _references(subject: _Subject) -> Iterator[str]:
    """R3, read by the switch's own reader."""
    if context_references_enabled(subject.config):
        yield "context_references.enabled: @ references are expanded"


def _media(subject: _Subject) -> Iterator[str]:
    """R4, values read like ``gateway.media_policy`` reads them; an unknown value fails."""
    gateway = _section(subject.config, "gateway")
    caches = gateway.get("media_delivery_caches")
    if caches is None or str(caches).strip().lower() not in ("own", "none"):
        yield "gateway.media_delivery_caches: is not own or none"
    if media_policy._flag_value(gateway.get("strict"), default=False) is not True:
        yield "gateway.strict: is not on"
    if media_policy._flag_value(gateway.get("trust_recent_files"), default=True) is not False:
        yield "gateway.trust_recent_files: is not off"
    if not _below_home(subject, media_policy._allow_dirs_str(gateway.get("media_delivery_allow_dirs"))):
        yield "gateway.media_delivery_allow_dirs: lists a directory that is not below the profile's home"


def _below_home(subject: _Subject, allow_dirs: str) -> bool:
    """Every directory delivery trusts beyond the caches (``media_policy.operator_roots``, resolved
    as the validator does) lies below the profile's home: not the home itself, which holds its
    credentials and every member's sessions."""
    home = subject.observe(_resolved, str(subject.home))
    return all(_within(subject.observe(_resolved, str(root)), home, below=True)
               for root in media_policy.operator_roots(allow_dirs))


def _within(path: str, root: str, *, below: bool = False) -> bool:
    return Path(path).is_relative_to(root) and not (below and path == root)


def _required(platform: str) -> Mapping[str, Any]:
    """The platform's ``restricted_profile_values``: its live registry entry, else the bundled
    declaration (never looser than the bundled adapter)."""
    values = authz_field(platform, "restricted_profile_values", platform_registry.get(platform))
    return values if isinstance(values, Mapping) else {}


def _forbidden(platform: str) -> tuple[str, ...]:
    """The platform's ``restricted_forbidden_tools``: its live registry entry, else the bundled
    declaration (never looser than the bundled adapter)."""
    tools = authz_field(platform, "restricted_forbidden_tools", platform_registry.get(platform))
    return tuple(str(tool) for tool in tools) if isinstance(tools, (list, tuple, set, frozenset)) else ()


def _platform_paths(platform: str, dotted: str) -> tuple[tuple[str, ...], ...]:
    """Where a required value may be written: a ``<platform>.<key>`` in every block the loader
    merges for the platform, anything else at its own path."""
    head, _, rest = dotted.partition(".")
    if head != platform or not rest:
        return (tuple(dotted.split(".")),)
    key = tuple(rest.split("."))
    blocks = ((platform,), ("platforms", platform), ("gateway", "platforms", platform), ("gateway", platform))
    return tuple(path for block in blocks for path in (block + key, block + ("extra",) + key))


def _platform_values(subject: _Subject) -> Iterator[str]:
    """R5: a ``<platform>.<key>`` is read as the platform's loader reads its block (a root block, the
    nested ``platforms`` forms and ``extra`` merged), so a value written twice counts where it wins."""
    config, platform = subject.config, subject.platform
    if subject.own:
        yield (f"{platform}: a restricted group cannot run in the receiving bot's own profile; the adapter reads "
               "its own environment first")
    required = _required(platform)
    if not required:
        yield f"{platform}: the platform declares no values a restricted profile must hold"
    for dotted, wanted in required.items():
        head, _, rest = str(dotted).partition(".")
        if head == platform and rest:
            have = _lookup(_platform_block(config, platform)[1], rest)
        else:
            have = _lookup(config, str(dotted))
        holds = is_truthy_value(have, default=not wanted) is wanted if isinstance(wanted, bool) else have == wanted
        if not holds:
            yield f"{dotted}: must be {json.dumps(wanted)}"


def _lookup(mapping: Any, dotted: str) -> Any:
    for part in dotted.split("."):
        mapping = mapping.get(part) if isinstance(mapping, dict) else None
    return mapping


def _working_dir(subject: _Subject) -> Iterator[str]:
    """R6: the terminal starts and project context files are found where ``terminal.cwd`` points, up
    to the root of the git repository holding it; a placeholder or relative value, or a directory that
    does not exist, falls back to directories outside the profile (the process's own working directory)."""
    if problem := _cwd_problem(subject, _section(subject.config, "terminal").get("cwd")):
        yield f"terminal.cwd: {problem}"


def _cwd_problem(subject: _Subject, value: Any) -> Optional[str]:
    text = value.strip() if isinstance(value, str) else ""
    home = subject.observe(_resolved, str(subject.home))
    if not text or text in CWD_PLACEHOLDERS or not Path(text).is_absolute() \
            or not _within(subject.observe(_resolved, text), home):
        return "is not an absolute path inside the profile's home"
    if not subject.observe(_is_dir, text):
        return "is not an existing directory"
    root = subject.observe(_git_root, text)
    if root is not None and not _within(root, home):
        return "lies in a git repository whose root is outside the profile's home"
    return None


def _memory_provider(subject: _Subject) -> Iterator[str]:
    """R7: the provider ``memory.provider`` loads (the agent's own test of the name) must have
    registered its field schema from this home, and each judged group set valid fields for it;
    schema defaults do not count as set."""
    config, home = subject.config, subject.home
    memory = config.get("memory", {})
    if not isinstance(memory, dict):
        yield "memory: is not a mapping"
        return
    name = memory.get("provider")
    if name is None or isinstance(name, str) and is_core_memory_provider(name):
        return
    provider = active_memory_provider(config)
    if provider is None:
        yield "memory.provider: does not name a provider the check can judge"
    elif access_fields.schema_for(provider, home=home) is None:
        yield "memory.provider: the provider registered no access group fields in this profile"
    else:
        for group in subject.groups:
            values = (getattr(group, "fields", None) or {}).get(provider)
            label = getattr(group, "name", "?")
            if not values:
                yield f"{label} fields.{provider}: not set"
            elif problems := access_fields.validate(provider, values, home=home):
                yield f"{label} fields.{problems[0]}"


def _approvers(subject: _Subject) -> Iterator[str]:
    """R8: a person decides every flagged action of a turn in this profile, and approving takes a
    server admin or bot owner. A listed approver would answer every turn (``*`` is what an unset
    list means); ``smart`` (the default) lets a model approve and ``off`` nobody; a binary mode set
    to approve, a ``command_allowlist`` entry (where "Always" answers land) and a plugin approval
    transport approve or decide before the gateway's approvers are asked. Values are read like
    ``approval.context`` and ``approval.gate`` read them."""
    approvals, defaults = _section(subject.config, "approvals"), DEFAULT_CONFIG["approvals"]
    if _coerce_id_list(approvals.get("approvers")) - {"*"}:
        yield "approvals.approvers: names approvers"
    mode = approval_context._normalize_approval_mode(approvals.get("mode", defaults["mode"]))
    if mode != "manual":
        yield "approvals.mode: " + ("approvals are off" if mode == "off" else "not manual: a model approves flagged actions")
    for key, who in _UNWATCHED:
        if str(approvals.get(key, defaults.get(key, "deny"))).lower().strip() in _APPROVING:
            yield f"approvals.{key}: {who} approve flagged actions"
    if subject.config.get("command_allowlist") not in (None, [], ""):
        yield "command_allowlist: approves the commands it matches before anyone is asked"
    approval = _section(_section(subject.config, "security"), "approval")
    if str(approval.get("transport") or "builtin").strip().lower() != "builtin":
        yield "security.approval.transport: a plugin decides approvals, not the server's approvers"
    if gate._YOLO_MODE_FROZEN:
        yield "approvals: this process bypasses approvals (--yolo)"


# The values ``approval.context._binary_approval_mode`` reads as "approve", and the runs nobody
# watches that each binary mode decides for.
_APPROVING = frozenset({"approve", "off", "allow", "yes"})
_UNWATCHED = (("unattended_mode", "turns Hermes starts by itself"), ("cron_mode", "cron jobs"),
              ("single_query_mode", "single-query runs"))
