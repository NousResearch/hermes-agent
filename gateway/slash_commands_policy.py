"""``/policy``: manage the access groups of a server (``gateway.access_groups``) from a chat or the CLI.

Two tiers. A *bot owner* (``allow_admin_from`` of the bot's own profile, as the access-group table
reads it: :func:`gateway.access_groups.bot_owner_ids`; an empty list names nobody) and the local CLI
may do everything. A *server admin* (a user of an ``admin: true`` group) manages only
their own server, and there only the restricted groups listed after every group a bot owner manages
(an earlier group decides who reaches the later ones, so changing it would change who is an admin): no
``enable``/``disable``, no ``restricted=false``, ``admin=true``, ``users_from``, ``env_name`` fields or
``force``, and as a group's profile (or for ``check``) only one a restricted group of their server already runs
in, never the bot's. ``status`` and fields stay out of server channels (they name ids and field values);
from a direct message or the CLI every command names its ``server=``.

Every change is one write of the file :func:`gateway.access_groups.policy_config_path` names: the entry
is validated (``parse_server``) and, without ``force=true``, the profile of every restricted group it
touches must pass the baseline check, or nothing is written. Writers of ``/policy`` take one lock, the
write keeps the file's comments and replaces it atomically, and it never runs on the event loop, nor
does building the gateway's table of the file it wrote. A server admin's changes are paced by what
they cost (:data:`PACE`).
"""

from __future__ import annotations

import asyncio
import copy
import logging
import math
import shlex
import threading
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from gateway import access_check, access_groups

logger = logging.getLogger(__name__)

USAGE = """Usage:
/policy [status] [server=<id>]
/policy enable | disable confirm | pause | resume
/policy group <name> profile=<p> [users=<id,…>] [roles=<id,…>] [restricted=…] [admin=…] [position=<n>] \
[<plugin>.<field>=<value> …] [force=true]
/policy group <name> remove
/policy prompt <group> <text> | clear
/policy field <group> <plugin>.<field>=<value> … | clear [<plugin>]
/policy check <profile>
From a direct message or the CLI, add server=<id>."""
NOT_YOURS = "You may not manage the access groups of that server."
NOT_ENABLED = ("Access groups are not set up on this gateway. A bot owner sets up the first server in the CLI: "
               "/policy enable server=<id>")
NOT_IN_SERVER = "Only a bot owner brings a profile into a server: name one a restricted group of this server runs in."
_BOOLS = {"true": True, "yes": True, "on": True, "1": True, "false": False, "no": False, "off": False, "0": False}
_OPTIONS = {
    "status": set(), "enable": {"users"}, "disable": set(), "pause": set(), "resume": set(), "check": set(),
    "group": {"profile", "users", "roles", "users_from", "restricted", "admin", "position", "force"},
    "field": {"force"}, "prompt": set()}


class _Refused(Exception):
    """The reply to a command that changes nothing."""


@dataclass(frozen=True)
class Caller:
    """Who runs ``/policy``: *user_id* ``None`` is the local CLI; *scope_id* the server a chat
    message came from (``None``: a direct message or the CLI)."""

    platform: str
    user_id: Optional[str] = None
    owner: bool = False
    scope_id: Optional[str] = None
    runner: Any = None

    @property
    def private(self) -> bool:
        return self.scope_id is None


async def handle(runner: Any, event: Any) -> str:
    """The gateway's ``/policy``, run off the event loop (one command may parse and rewrite a large
    config.yaml, and the bot's owners come from the access-group table, which may be rebuilt for it)."""
    source = event.source
    user_id = str(getattr(source, "user_id", None) or "")
    chat = str(getattr(source, "chat_type", "") or "").lower()
    platform, args = str(getattr(source.platform, "value", source.platform)), event.get_command_args()
    scope_id = None if chat in ("dm", "direct", "private") else getattr(source, "scope_id", None)

    def as_caller() -> str:
        owner = bool(user_id) and user_id in access_groups.bot_owner_ids(runner, platform)
        return run(Caller(platform=platform, user_id=user_id, owner=owner, scope_id=scope_id, runner=runner), args)
    return await asyncio.to_thread(as_caller)


def run_cli(args: str) -> str:
    """The CLI's ``/policy``: a bot owner's rights; ``platform=<name>`` (default ``discord``)."""
    words, platform = [], "discord"
    for word in (args or "").split(" "):
        if word.lower().startswith("platform="):
            platform = word.split("=", 1)[1].strip().lower() or platform
        else:
            words.append(word)
    return run(Caller(platform=platform, owner=True), " ".join(words))


def run(caller: Caller, args: str) -> str:
    try:
        return _run(caller, args or "")
    except _Refused as exc:
        return str(exc)
    except Exception as exc:  # the write is atomic: whatever failed, the file is as it was
        logger.warning("/policy %r failed", ((args or "").split(None, 1) or [""])[0], exc_info=True)
        # The text of an error may quote config.yaml or name host paths: bot owners only.
        detail = f" ({type(exc).__name__}: {exc})" if caller.owner else ""
        return f"/policy failed{detail}; nothing was changed."


# --- parsing ---------------------------------------------------------------------------------------


@dataclass
class _Command:
    sub: str
    server: Optional[str]
    words: list
    options: dict
    fields: dict  # "<plugin>.<field>" -> raw text
    text: str = ""


def _parse(args: str) -> _Command:
    head = args.strip()
    server = None
    while True:  # server= may precede the subcommand
        word, _, rest = head.partition(" ")
        if not word.lower().startswith("server="):
            break
        server, head = word.split("=", 1)[1], rest.strip()
    word, _, rest = head.partition(" ")
    sub = word.lower() or "status"
    if sub not in _OPTIONS:
        raise _Refused(USAGE)
    if sub == "prompt":  # the text is the rest of the line, as typed
        word, _, rest = rest.strip().partition(" ")
        if word.lower().startswith("server="):
            server, (word, _, rest) = word.split("=", 1)[1], rest.strip().partition(" ")
        text, _, last = rest.strip().rpartition(" ")
        if last.lower().startswith("server=") and text.strip():  # or as the last word
            server, rest = last.split("=", 1)[1], text
        if not word or not rest.strip():
            raise _Refused(USAGE)
        return _Command(sub, server, [word], {}, {}, rest.strip())
    try:
        tokens = shlex.split(rest)
    except ValueError as exc:
        raise _Refused(f"{exc}.\n{USAGE}") from None
    words, options, fields = [], {}, {}
    for token in tokens:
        key, eq, value = token.partition("=")
        if not eq:
            words.append(token)
        elif key.lower() == "server":
            server = value
        elif "." in key and sub in ("group", "field"):
            fields[key] = value
        elif key.lower() in _OPTIONS[sub]:
            options[key.lower()] = value
        else:
            raise _Refused(f"Unknown option {key}=.\n{USAGE}")
    return _Command(sub, server, words, options, fields)


def _flag(options: dict, key: str) -> Optional[bool]:
    if key not in options:
        return None
    value = _BOOLS.get(options[key].strip().lower())
    if value is None:
        raise _Refused(f"{key}= takes true or false.")
    return value


def _ids(text: str) -> list[str]:
    """Ids from ``a,b`` (Discord mentions ``<@id>``, ``<@!id>``, ``<@&id>`` too)."""
    out = []
    for item in text.split(","):
        item = item.strip()
        if item.startswith("<@") and item.endswith(">"):
            item = item[2:-1].lstrip("!&")
        if item:
            out.append(item)
    return out


# --- the command -------------------------------------------------------------------------------------


def _run(caller: Caller, args: str) -> str:
    from hermes_cli.config_backend import read_config_doc_readonly
    from utils import is_truthy_value
    cmd = _parse(args)
    path = access_groups.policy_config_path(caller.runner)
    if caller.runner is not None:  # in the gateway only while some server is governed (gateway_config_gate)
        try:
            gate = ((read_config_doc_readonly(path) or {}).get("gateway") or {}).get("access_groups")
        except FileNotFoundError:
            gate = None
        except Exception:  # a file that does not parse: the command reports it
            logger.debug("/policy: reading %s failed", path, exc_info=True)
            gate = True
        if not is_truthy_value(gate, default=False):
            return NOT_ENABLED
    if caller.scope_id is not None:
        if cmd.server is not None and cmd.server != str(caller.scope_id):
            return NOT_YOURS if not caller.owner else "server= names another server: run /policy there or in a DM."
        cmd.server = str(caller.scope_id)
    if cmd.server is None:
        if cmd.sub == "status" and caller.owner and caller.private:
            return _overview(caller, path)
        return f"Name the server: /policy {cmd.sub} server=<id>." if caller.private else USAGE
    if not access_groups.ID.match(cmd.server):
        return "server= takes a server id."
    entry = _entry(_read(path), caller.platform, cmd.server)
    if not (caller.owner or _is_admin(caller, cmd.server, entry)):
        return NOT_YOURS
    if not caller.private and (cmd.sub == "status" or cmd.fields or cmd.sub == "field"):
        return ("Status and fields are shown and set only in a direct message to the bot or in the CLI: "
                f"/policy {cmd.sub} server={cmd.server} …")
    if cmd.sub == "status":
        return _status(caller, path, cmd.server, entry)
    if cmd.sub == "check":
        if len(cmd.words) != 1:
            raise _Refused(USAGE)
        if not caller.owner and cmd.words[0] not in access_groups.restricted_profiles_in(entry):
            return NOT_IN_SERVER
        return _check_report(caller.platform, cmd.server, entry, cmd.words[0], _bot_profile(caller))
    if cmd.sub in ("enable", "disable") and not caller.owner:
        return NOT_YOURS
    if caller.owner or caller.runner is None:
        return _change(caller, path, cmd, cmd.server)
    server = cmd.server
    return _paced(caller, lambda: _change(caller, path, cmd, server))


# A server admin's changes are paced by what they cost: each one parses and rewrites the whole file,
# and the gateway's readers parse it again. The next one may start only PACE times the processor time
# the last one took (the baseline check included) after it ended: about half a minute at a thousand
# governed servers. Bot owners and the CLI are not paced.
PACE = 10.0
_PACED: dict[tuple[str, str], float] = {}  # (platform, user id) -> earliest start of the next change
_PACED_LOCK = threading.Lock()
_monotonic = time.monotonic


def _paced(caller: Caller, change) -> str:
    key, now = (caller.platform, caller.user_id or ""), _monotonic()
    with _PACED_LOCK:
        if (ready := _PACED.get(key, now)) > now:
            return ("Your last change is still being written; try again when it is done." if ready == math.inf
                    else f"Wait {math.ceil(ready - now)} s before your next change: changes are paced by "
                         "how long the last one took.")
        if len(_PACED) > 1024:
            for stale in [k for k, at in _PACED.items() if at <= now]:
                del _PACED[stale]
        _PACED[key] = math.inf
    took = time.thread_time()
    try:
        return change()
    finally:
        took = time.thread_time() - took
        with _PACED_LOCK:
            _PACED[key] = _monotonic() + PACE * took


def _is_admin(caller: Caller, server: str, entry: Any) -> bool:
    """*caller* is a user of an admin group of *entry* (the server's entry as written)."""
    return entry is not None and bool(caller.user_id) and \
        caller.user_id in access_groups.admin_ids(access_groups.parse_server(caller.platform, server, entry))


def _read(path: Path) -> dict:
    from hermes_cli.config_backend import read_config_doc_readonly
    try:
        return read_config_doc_readonly(path) or {}
    except FileNotFoundError:
        return {}


def _section(raw: Any) -> dict:
    gateway = raw.get("gateway") if isinstance(raw, dict) else None
    section = gateway.get("access_groups") if isinstance(gateway, dict) else None
    return section if isinstance(section, dict) else {}


def _entry(raw: Any, platform: str, server: str) -> Any:
    servers = _section(raw).get(platform)
    if not isinstance(servers, dict):
        return None
    return next((value for key, value in servers.items() if str(key) == server), None)


def _bot_profile(caller: Caller) -> str:
    """The profile owning the bot (the default profile's file is the CLI's)."""
    return getattr(caller.runner, "_primary_profile_name", None) or "default"


# --- writing -----------------------------------------------------------------------------------------


def _change(caller: Caller, path: Path, cmd: _Command, server: str) -> str:
    from hermes_cli import config as config_module
    from hermes_cli.config import is_managed, format_managed_message
    from hermes_cli.config_backend import config_version, path_write_lock
    from hermes_cli.config import atomic_config_replace, require_readable_config_before_write
    if is_managed():
        return format_managed_message("change access groups")
    from hermes_cli import managed_scope
    if _section(managed_scope.load_managed_config()):
        return "gateway.access_groups is set by the managed configuration; /policy does not change it."
    force = _flag(cmd.options, "force") or False
    if force and not caller.owner:
        return NOT_YOURS
    with _write_lock(path):
        for _attempt in range(3):
            try:
                version = config_version(path)
            except FileNotFoundError:
                version = None
            raw = copy.deepcopy(require_readable_config_before_write(path))
            servers = _servers(raw, caller.platform)
            old = next((value for key, value in servers.items() if str(key) == server), None)
            if not caller.owner and not _is_admin(caller, server, old):  # changed since the first read
                return NOT_YOURS
            key = next((key for key in servers if str(key) == server), server)
            new, done, touched = _apply(caller, raw, copy.deepcopy(old), cmd)
            if new is None:
                servers.pop(key, None)
            else:
                servers[key] = new
                policy = access_groups.parse_server(caller.platform, server, new)
                if policy.error:
                    return f"Not written: {policy.error}."
                if not caller.owner:
                    _admin_scope(old, new, _bot_profile(caller))
                if touched and not force:
                    _require_checks(caller.platform, policy, touched, _bot_profile(caller))
            _prune(raw, caller.platform)
            # The file's version is checked and the file replaced under the lock every config.yaml writer
            # takes, in the loader's lock order. In the gateway, the next message reads the table built here.
            with access_groups.rebuilt_after(path) if caller.runner is not None else nullcontext():
                with config_module._CONFIG_LOCK, path_write_lock(path, "config"):
                    try:
                        unchanged = config_version(path) == version
                    except FileNotFoundError:
                        unchanged = version is None
                    if unchanged:
                        atomic_config_replace(path, raw)
            if unchanged:
                break
        else:
            return "config.yaml kept changing while /policy wrote it; nothing was written, try again."
    logger.info("Access groups: %s by %s for %s:%s", done, caller.user_id or "cli", caller.platform, server)
    if not caller.private:
        return f"Done: {done}."
    return f"Done: {done}.\n\n" + _status(caller, path, server, new)


@contextmanager
def _write_lock(path: Path):
    """One ``/policy`` change at a time in this process, with every other config mutation
    (``CONFIG_MUTATION_LOCK``); other processes are held off where the file is replaced."""
    from hermes_cli.config_backend import CONFIG_MUTATION_LOCK
    with CONFIG_MUTATION_LOCK:
        yield


def _servers(raw: dict, platform: str) -> dict:
    gateway = raw.setdefault("gateway", {})
    if not isinstance(gateway, dict):
        raise _Refused("Not written: gateway in config.yaml is not a mapping.")
    section = gateway.setdefault("access_groups", {})
    if not isinstance(section, dict):
        raise _Refused("Not written: gateway.access_groups is not a mapping.")
    servers = section.setdefault(platform, {})
    if not isinstance(servers, dict):
        raise _Refused(f"Not written: gateway.access_groups.{platform} is not a mapping.")
    return servers


def _prune(raw: dict, platform: str) -> None:
    section = raw["gateway"]["access_groups"]
    if not section.get(platform):
        section.pop(platform, None)


def _apply(caller: Caller, raw: dict, entry: Any, cmd: _Command) -> tuple[Any, str, set]:
    """``(new entry or None to remove it, what was done, names of the groups whose profile check the
    change asks for)``."""
    if cmd.sub == "enable":
        return _enable(caller, raw, entry, cmd)
    if entry is None:
        raise _Refused("That server is not governed: /policy enable." if caller.owner else NOT_YOURS)
    if not isinstance(entry, dict):
        raise _Refused("Not written: the server entry is not a mapping; fix config.yaml.")
    if cmd.sub == "disable":
        if cmd.words != ["confirm"]:
            raise _Refused("This removes the server's access groups; its old allowlists decide again. "
                           "Repeat with: /policy disable confirm")
        return None, "server disabled", set()
    if cmd.sub in ("pause", "resume"):
        entry["paused"] = cmd.sub == "pause"
        return entry, "server paused" if entry["paused"] else "server resumed", set()
    groups = entry.get("groups")
    if not isinstance(groups, list) or not cmd.words:
        raise _Refused(USAGE if cmd.words else "Not written: the server entry has no group list.")
    name = cmd.words[0]
    found = next((g for g in groups if isinstance(g, dict) and g.get("name") == name), None)
    if cmd.sub == "group" and len(cmd.words) == 1:
        return _group(caller, entry, groups, found, name, cmd)
    if found is None:
        raise _Refused(f"No group {name!r}.")
    if cmd.sub == "group" and cmd.words[1:] == ["remove"]:
        groups.remove(found)
        return entry, f"group {name} removed", set()
    if cmd.sub == "group" or len(cmd.words) > (3 if cmd.sub == "field" else 1):
        raise _Refused(USAGE)
    return _shared(entry, groups, found, cmd, caller.owner)


def _enable(caller: Caller, raw: dict, entry: Any, cmd: _Command) -> tuple[Any, str, set]:
    if entry is not None:
        raise _Refused("That server is already governed: /policy status.")
    users = _ids(cmd.options.get("users", "")) or ([caller.user_id] if caller.user_id else [])
    if not users and not _owners_listed(raw, caller.platform):  # the CLI knows no chat id of its user
        raise _Refused(f"Not written: {caller.platform}.allow_admin_from lists no bot owner; "
                       "name the operators with users=<id,…>.")
    operators = {"name": "operators", **({"users": users} if users else {"users_from": ["allow_admin_from"]}),
                 "profile": _bot_profile(caller), "restricted": False, "admin": True}
    return {"paused": True, "groups": [operators]}, "server enabled, paused (/policy resume admits the groups)", set()


def _shared(entry: dict, groups: list, found: dict, cmd: _Command, owner: bool) -> tuple[Any, str, set]:
    """``prompt`` and ``field``: set on *found* and every group of its profile (groups of one profile share them)."""
    shared = [g for g in groups if isinstance(g, dict) and g.get("profile") == found.get("profile")]
    if cmd.sub == "prompt":  # groups of one profile share its prompt and fields; no check reads it
        for group in shared:
            if cmd.text.lower() == "clear":
                group.pop("prompt", None)
            else:
                group["prompt"] = cmd.text
        return entry, f"prompt of {_names(shared)} {'cleared' if cmd.text.lower() == 'clear' else 'set'}", set()
    fields = copy.deepcopy(found.get("fields") or {})
    if cmd.words[1:2] == ["clear"]:
        for plugin in ([cmd.words[2]] if len(cmd.words) > 2 else list(fields)):
            _guard_fields(found.get("profile"), plugin, fields.get(plugin) or {}, {}, owner)
            fields.pop(plugin, None)
    elif cmd.fields and len(cmd.words) == 1:
        fields = _set_fields(found.get("profile"), fields, cmd.fields, owner)
    else:
        raise _Refused(USAGE)
    for group in shared:
        if fields:
            group["fields"] = copy.deepcopy(fields)
        else:
            group.pop("fields", None)
    return entry, f"fields of {_names(shared)} set", {g.get("name") for g in shared}


def _owners_listed(raw: dict, platform: str) -> bool:
    """Whether ``<platform>.allow_admin_from`` of the file names a bot owner ``users_from`` expands to,
    read as the access-group table reads it (a ``${VAR}`` there expands to nobody)."""
    return bool(access_groups.owner_ids(raw, platform, (raw,)))


def _names(groups: list) -> str:
    return ", ".join(str(g.get("name")) for g in groups)


def _group(caller: Caller, entry: dict, groups: list, found: Optional[dict], name: str,
           cmd: _Command) -> tuple[dict, str, set]:
    options, owner = cmd.options, caller.owner
    group = found if found is not None else {"name": name}
    if found is None and "profile" not in options:
        raise _Refused(f"A new group names its profile: /policy group {name} profile=<p> …")
    # A profile may serve other servers and audiences: a server admin points groups only at one this
    # server already runs a restricted group in.
    if not owner and "profile" in options \
            and options["profile"].strip() not in access_groups.restricted_profiles_in(entry):
        raise _Refused(NOT_IN_SERVER)
    for key in ("users", "roles"):
        if key in options:
            group[key] = _ids(options[key])
            if not group[key]:
                group.pop(key)
    if "profile" in options:
        if not owner and found is not None and options["profile"].strip() != found.get("profile"):
            for plugin, values in (found.get("fields") or {}).items():  # an env_name would name another .env
                _guard_fields(found.get("profile"), plugin, values if isinstance(values, dict) else {}, {}, owner)
        group["profile"] = options["profile"].strip()
    for key in ("restricted", "admin"):
        value = _flag(options, key)
        if value is not None:
            group[key] = value
    if "users_from" in options:
        group["users_from"] = [n.strip() for n in options["users_from"].split(",") if n.strip()]
        if not group["users_from"]:
            group.pop("users_from")
    # admin=true needs restricted=false (``parse_server``)
    if not owner and (group.get("restricted") is False or group.get("users_from")
                      or group.get("profile") == _bot_profile(caller)):
        raise _Refused("Only a bot owner sets restricted=false, admin=true, users_from or the bot's own profile.")
    if cmd.fields:
        group["fields"] = _set_fields(group.get("profile"), copy.deepcopy(group.get("fields") or {}), cmd.fields, owner)
    index = groups.index(found) if found is not None else len(groups)
    if (position := options.get("position")) is not None:
        if not position.strip().isdigit() or int(position) < 1:
            raise _Refused("position= takes 1 for the first group, 2 for the second, …")
        index = int(position) - 1
    if found is not None:
        groups.remove(found)
    groups.insert(min(index, len(groups)), group)
    return entry, f"group {name} {'changed' if found is not None else 'added'}", {name}


def _schema(profile: Any, plugin: str, *, owner: bool):
    """*plugin*'s field schema as registered from *profile*'s home, else (bot owners) as registered in
    this process."""
    from hermes_cli import access_fields
    from hermes_cli.profiles import get_profile_dir
    try:
        home = get_profile_dir(str(profile))
    except ValueError:  # not a profile name: no schema of its own
        home = None
    schema = access_fields.schema_for(plugin, home=home) if home is not None else None
    return (schema, home) if schema is not None or not owner else (access_fields.schema_for(plugin), None)


def _set_fields(profile: Any, fields: dict, assigned: dict, owner: bool) -> dict:
    """*fields* with ``<plugin>.<field>=<text>`` applied (empty text unsets), typed by the registered
    schema; anything that does not validate refuses the whole command."""
    from hermes_cli import access_fields
    by_plugin: dict[str, dict] = {}
    for key, text in assigned.items():
        plugin, _, name = key.rpartition(".")
        by_plugin.setdefault(plugin, {})[name] = text
    for plugin, values in by_plugin.items():
        schema, home = _schema(profile, plugin, owner=owner)
        if not plugin or schema is None:
            raise _Refused(f"Not written: no field schema of {plugin or '?'} is loaded here; run /policy where "
                           f"the plugin runs (the gateway, or hermes -p {profile}).")
        current = dict(fields.get(plugin) or {})
        for name, text in values.items():
            spec = schema.get(name)
            if spec is None:
                raise _Refused(f"Not written: {plugin}.{name} is not a registered field.")
            if text == "":
                current.pop(name, None)
            else:
                current[name] = _typed(spec.type, text, f"{plugin}.{name}")
        _guard_fields(profile, plugin, fields.get(plugin) or {}, current, owner)
        problems = access_fields.validate(plugin, current, home=home) if current else ()
        if problems:
            raise _Refused(f"Not written: {problems[0]}.")
        if current:
            fields[plugin] = current
        else:
            fields.pop(plugin, None)
    return fields


def _typed(kind: str, text: str, where: str) -> Any:
    try:
        if kind == "bool":
            if text.strip().lower() not in _BOOLS:
                raise ValueError
            return _BOOLS[text.strip().lower()]
        if kind == "int":
            return int(text)
        if kind == "float":
            return float(text)
    except ValueError:
        raise _Refused(f"Not written: {where} takes a {'true or false' if kind == 'bool' else kind} value.") from None
    if kind == "list":
        return [item.strip() for item in text.split(",") if item.strip()]
    return text


def _guard_fields(profile: Any, plugin: str, before: dict, after: dict, owner: bool) -> None:
    """A server admin changes no ``env_name`` field (it names a secret of the profile's ``.env``),
    and none whose type is unknown here."""
    if owner:
        return
    schema, _home = _schema(profile, plugin, owner=False)
    for name in set(before) | set(after):
        if before.get(name) != after.get(name) and (schema is None or getattr(schema.get(name), "type", None)
                                                     in (None, "env_name")):
            raise _Refused(f"Only a bot owner sets {plugin}.{name} (an env_name field).")


def _manageable(group: Any, bot_profile: str) -> bool:
    """A group a server admin may manage (an admin group is unrestricted)."""
    return isinstance(group, dict) and group.get("restricted", True) is not False \
        and not group.get("users_from") and group.get("profile") != bot_profile


def _admin_scope(old: Any, new: dict, bot_profile: str) -> None:
    """A server admin's change leaves every group up to the last one only a bot owner manages as it
    was: those groups decide who reaches the later ones."""
    def head(entry: Any) -> list:
        groups = entry.get("groups") if isinstance(entry, dict) else None
        groups = groups if isinstance(groups, list) else []
        last = max((i for i, g in enumerate(groups) if not _manageable(g, bot_profile)), default=-1)
        return groups[:last + 1]

    others = {k: v for k, v in (old or {}).items() if k not in ("groups", "paused")}
    if head(old) != head(new) or others != {k: v for k, v in new.items() if k not in ("groups", "paused")}:
        raise _Refused("Server admins manage the restricted groups listed after the groups a bot owner manages; "
                       "use a later position=.")


def _require_checks(platform: str, policy: access_groups.ServerPolicy, touched: set, bot_profile: str) -> None:
    failed = _failing_profiles(platform, policy, {g.profile for g in policy.groups if g.name in touched and g.restricted},
                               bot_profile)
    if failed:
        raise _Refused("Not written: " + "; ".join(f"profile {p} fails the baseline check ({'; '.join(f[:3])})"
                                                   for p, f in failed.items())
                       + ". Fix the profile, or as a bot owner add force=true.")


def _failing_profiles(platform: str, policy: access_groups.ServerPolicy, profiles: set, bot_profile: str) -> dict:
    """Profile -> findings, for each of *profiles* failing the baseline check with the restricted
    groups of *policy* that run in it; *bot_profile* owns the receiving bot."""
    from hermes_cli.profiles import get_profile_dir
    failed = {}
    for profile in sorted(profiles):
        groups = [g for g in policy.groups if g.profile == profile and g.restricted]
        try:
            result = access_check.check_restricted_profile(get_profile_dir(profile), platform=platform, groups=groups,
                                                           receiving_bot_profile=profile == bot_profile)
            ok, findings = result.ok is True, tuple(result.findings)
        except Exception as exc:  # whatever stops the check, the profile does not pass
            logger.warning("/policy: checking profile %s failed", profile, exc_info=True)
            ok, findings = False, (f"the check failed ({type(exc).__name__})",)
        if not ok:
            failed[profile] = findings or ("no finding given",)
    return failed


# --- reading -----------------------------------------------------------------------------------------


def _check_report(platform: str, server: str, entry: Any, profile: str, bot_profile: str) -> str:
    policy = access_groups.parse_server(platform, server, entry) if entry is not None else \
        access_groups.ServerPolicy(platform=platform, scope_id=server)
    failed = _failing_profiles(platform, policy, {profile}, bot_profile)
    if not failed:
        return f"Profile {profile} passes the baseline check."
    return f"Profile {profile} fails the baseline check:\n" + "\n".join(f"- {f}" for f in failed[profile])


def _notes(caller: Caller) -> list[str]:
    """The keys that govern nothing, for bot owners: they may name other servers."""
    return [f"Governs nothing: {note}." for note in access_groups.table_notes(caller.runner)] if caller.owner else []


def _status(caller: Caller, path: Path, server: str, entry: Any) -> str:
    if entry is None:
        return "\n".join([f"{caller.platform} server {server} is not governed."] + _notes(caller))
    policy = access_groups.parse_server(caller.platform, server, entry)
    enforced = access_groups.server_policy(caller.runner, caller.platform, server) if caller.runner is not None else None
    lines = [f"{caller.platform} server {server}: " + ("refused: " + policy.error if policy.error else
             ("paused (admin groups only)" if policy.paused else "active")
             + ("" if policy.enforce_checks else ", checks warn only"))]
    if enforced is not None and enforced.error and not policy.error:
        lines.append(f"Refused by this gateway: {enforced.error}.")
    if (error := access_groups.table_error(caller.runner)) is not None:
        lines.append(f"The gateway cannot read its configuration: {error}.")
    lines += _notes(caller)
    if caller.runner is None:
        lines.append(f"File: {path}")
    for index, group in enumerate(policy.groups, 1):
        who = [f"users {', '.join(sorted(group.users))}"] if group.users else []
        who += [f"roles {', '.join(sorted(group.roles))}"] if group.roles else []
        who += [f"users_from {', '.join(group.users_from)}"] if group.users_from else []
        kind = "admin" if group.admin else "unrestricted" if not group.restricted else "restricted"
        extra = [f"prompt {len(group.prompt)} chars"] if group.prompt else []
        extra += [f"{plugin}: " + ", ".join(f"{k}={str(v)[:40]}" for k, v in values.items())
                  for plugin, values in group.fields.items()]
        lines.append(f"{index}. {group.name} → {group.profile} ({kind}) · " + " · ".join(who + extra))
    for profile, findings in _failing_profiles(caller.platform, policy, {g.profile for g in policy.groups if g.restricted},
                                               _bot_profile(caller)).items():
        lines.append(f"Profile {profile} fails the baseline check: " + "; ".join(findings[:3]))
    return "\n".join(lines)


def _overview(caller: Caller, path: Path) -> str:
    servers = _section(_read(path)).get(caller.platform)
    servers = servers if isinstance(servers, dict) else {}
    lines = [f"{len(servers)} governed {caller.platform} server(s)" + (f" in {path}" if caller.runner is None else "")
             + (": /policy status server=<id> shows one." if servers else ".")]
    lines += [f"- {key}" + (" (paused)" if isinstance(value, dict) and value.get("paused") else "")
              for key, value in list(servers.items())[:25]]
    if len(servers) > 25:
        lines.append(f"… and {len(servers) - 25} more")
    if (error := access_groups.table_error(caller.runner)) is not None:
        lines.append(f"The gateway cannot read its configuration: {error}.")
    return "\n".join(lines + _notes(caller))
