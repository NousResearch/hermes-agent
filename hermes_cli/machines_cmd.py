"""``hermes machines`` CLI: manage saved machines in the shared gateway-connections registry.

Writes ``<root>/gateway-connections.json`` via :mod:`hermes_cli.gateway_connections`, so machines
added here appear in Desktop and Webapp (Settings -> Machines) and SSH machines with agent access
enabled are available to the agent via ``device="<id>"``.
"""
from __future__ import annotations

import json
import re
import sys
from typing import Any, Optional
from urllib.parse import urlsplit

from hermes_cli import gateway_connections as store
from hermes_cli.gateway_connections_normalize import (
    ConnectionStoreError,
    _split_ssh_host,
    label_key,
)
from hermes_cli.gateway_connections_ssh_transport import (
    SshEndpoint,
    SshReachError,
    _SshTimeout,
    build_exec_args,
    classify_ssh_error,
    resolve_ssh_binary,
    run_ssh,
    ssh_error_message,
    validate_key_path,
    validate_ssh_target,
)
from hermes_cli.machine_facts import facts_probe_command, hardware_summary, parse_facts, split_probe_output
from hermes_cli.machine_notes import HERMES_PRESENCE_SH, hermes_presence
from terminal_backends.remote_common import login_shell_quote, posix_exec_command, unframe_exec_output

_PROBE_SCRIPT = (
    "uname -s; uname -m; hostname; "
    "command -v hermes 2>/dev/null || true; "
) + facts_probe_command() + f"; sh -c {login_shell_quote(HERMES_PRESENCE_SH)}"


def _validate_port(port: object) -> int:
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise ConnectionStoreError(f"Unsafe SSH port: {port} (must be 1-65535).")
    return port


def parse_ssh_target(raw: str, *, explicit_port: Optional[int] = None) -> dict[str, Any]:
    """Parse ``ssh://[user@]host[:port]`` or ``[user@]host[:port]`` into validated SSH fields."""
    text = str(raw or "").strip()
    if not text:
        raise ConnectionStoreError("SSH target is required (e.g. ssh://user@host or devbox).")
    if explicit_port is not None:
        _validate_port(explicit_port)
    if "://" in text:
        try:
            parts = urlsplit(text)
        except ValueError as exc:
            raise ConnectionStoreError(f"Invalid SSH target: {exc}") from exc
        if parts.scheme.lower() != "ssh":
            raise ConnectionStoreError(f"Expected an ssh:// target, got {parts.scheme}://.")
        if parts.password is not None:
            raise ConnectionStoreError("Do not put a password in an ssh:// target; use SSH keys or ssh-agent.")
        if parts.path not in ("", "/") or parts.query or parts.fragment:
            raise ConnectionStoreError("SSH target must not include a path, query, or fragment.")
        try:
            url_port = parts.port
        except ValueError as exc:
            raise ConnectionStoreError(f"Invalid SSH port in target: {exc}") from exc
        host = parts.hostname or ""
        user = parts.username or ""
        port = explicit_port if explicit_port is not None else (_validate_port(url_port) if url_port is not None else 22)
    else:
        cleaned = re.sub(r"^ssh\s+", "", text, flags=re.IGNORECASE).strip()
        host, user, parsed_port = _split_ssh_host(cleaned)
        if not host:
            raise ConnectionStoreError("SSH target needs a host.")
        if parsed_port is not None:
            _validate_port(parsed_port)
        port = explicit_port if explicit_port is not None else (parsed_port if parsed_port is not None else 22)
    try:
        validate_ssh_target(host, user, port)
    except SshReachError as exc:
        raise ConnectionStoreError(str(exc)) from exc
    out: dict[str, Any] = {"host": host}
    if user:
        out["user"] = user
    if port != 22:
        out["port"] = port
    return out


def _resolve_entry(name_or_id: str) -> dict[str, Any]:
    reg = store.read_registry()
    needle = str(name_or_id or "").strip()
    if not needle:
        raise store.NoSuchConnection("Machine name or id is required.")
    for entry in reg["connections"]:
        if entry["id"] == needle:
            return entry
    key = label_key(needle)
    for entry in reg["connections"]:
        if label_key(entry.get("label")) == key:
            return entry
    raise store.NoSuchConnection(f'No saved machine matching "{needle}".')


def _format_target(entry: dict[str, Any]) -> str:
    kind = entry.get("kind")
    if kind == "local":
        return "this machine"
    if kind == "ssh":
        # Lazy: tools.user_device pulls in the terminal backends (~0.3 s), and this module is
        # imported by every `hermes` parser build just to register `hermes machines`.
        from tools.user_device.machines import machine_target

        return f"ssh://{machine_target(entry)}"
    return str(entry.get("url") or "")


def _probe_summary(res: dict[str, Any]) -> str:
    if res["ok"]:
        hermes_note = f"hermes: {res['hermes_path']}" if res["hermes_installed"] else "hermes: not on PATH"
        return f"{hardware_summary(res['facts'])} ({res['hostname']}) · {hermes_note}"
    return f"[{res['error_kind']}] {res['error']}"


def probe_ssh_machine(entry: dict[str, Any], *, timeout_s: float = 15.0) -> dict[str, Any]:
    """Non-interactive SSH reachability probe returning OS, arch, hostname, remote Hermes path and
    the machine's ``facts`` (saved by the caller)."""
    endpoint = SshEndpoint(
        host=str(entry.get("host") or ""),
        user=str(entry.get("user") or ""),
        port=int(entry.get("port") or 22),
        key_path=str(entry.get("keyPath") or ""),
    )
    base = {"id": entry["id"], "label": entry["label"], "target": _format_target(entry)}
    try:
        validate_ssh_target(endpoint.host, endpoint.user, endpoint.port)
        validate_key_path(endpoint.key_path)
        ssh_binary = resolve_ssh_binary(require_mux=False)
    except SshReachError as exc:
        return {**base, "ok": False, "error_kind": exc.kind, "error": str(exc)}
    args = build_exec_args(endpoint, posix_exec_command(_PROBE_SCRIPT), connect_timeout_s=timeout_s)
    try:
        result = run_ssh(ssh_binary, args, timeout_s=timeout_s + 5.0)
    except _SshTimeout as exc:
        kind = exc.stderr_kind if exc.stderr_kind != "unknown" else "timeout"
        return {**base, "ok": False, "error_kind": kind, "error": ssh_error_message(kind, endpoint)}
    if not result.ok:
        kind = classify_ssh_error(result.stderr)
        return {**base, "ok": False, "error_kind": kind, "error": ssh_error_message(kind, endpoint, result.stderr)}
    lines, fact_lines = split_probe_output(unframe_exec_output(result.stdout))
    present = hermes_presence(lines[-1:])
    lines = lines if present is None else lines[:-1]
    remote_os = lines[0] if len(lines) > 0 else ""
    arch = lines[1] if len(lines) > 1 else ""
    hostname = lines[2] if len(lines) > 2 else ""
    hermes_path = lines[3] if len(lines) > 3 and lines[3] else None
    return {
        **base,
        "ok": True,
        "os": remote_os,
        "arch": arch,
        "hostname": hostname,
        "hermes_installed": bool(hermes_path),
        "hermes_path": hermes_path,
        "hermes_present": present,
        "facts": parse_facts(remote_os, arch, hostname, fact_lines),
    }


def probe_and_save_facts(entry: dict[str, Any]) -> dict[str, Any]:
    """Probe *entry* and keep what it reported for new chats; an unreachable machine keeps its last facts."""
    result = probe_ssh_machine(entry)
    if result["ok"] and result["os"]:
        store.save_machine_facts(entry, result["facts"], result["hermes_present"])
    return result


def _emit(payload: Any, *, as_json: bool, lines: list[str]) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        for line in lines:
            print(line)


def _cmd_list(args) -> int:
    reg = store.public_registry(store.read_registry())
    rows = []
    lines = []
    for entry in reg["connections"]:
        is_primary = entry["id"] == reg["primary"]
        agent_exec = entry["kind"] == "ssh" and entry.get("agentExec") is True
        rows.append({
            "id": entry["id"],
            "label": entry["label"],
            "kind": entry["kind"],
            "target": _format_target(entry),
            "primary": is_primary,
            "agent_exec": agent_exec,
            "agent_tools_only": entry.get("agentToolsOnly") is True,
            "description": entry.get("description", ""),
            "facts": entry.get("facts", {}),
        })
        flags = []
        if is_primary:
            flags.append("primary")
        if entry["kind"] == "ssh":
            flags.append("agent:on" if agent_exec else "agent:off")
            if entry.get("agentToolsOnly"):
                flags.append("tools only")
        suffix = f"  [{', '.join(flags)}]" if flags else ""
        lines.append(f"{entry['id']:<18} {entry['kind']:<7} {_format_target(entry)}{suffix}")
        details = [hardware_summary(entry.get("facts")), entry.get("description", "")]
        lines.extend(f"{'':<18} {detail}" for detail in details if detail)
    _emit({"primary": reg["primary"], "machines": rows}, as_json=args.json, lines=lines)
    return 0


def _cmd_add(args) -> int:
    target = parse_ssh_target(args.target, explicit_port=args.port)
    key_path = str(args.key or "").strip()
    if key_path:
        try:
            validate_key_path(key_path)
        except SshReachError as exc:
            raise ConnectionStoreError(str(exc)) from exc
    payload: dict[str, Any] = {
        "kind": "ssh",
        "label": args.label,
        "agentExec": not args.no_agent,
        "description": args.description,
        **target,
    }
    if key_path:
        payload["keyPath"] = key_path
    if args.hermes_path:
        payload["remoteHermesPath"] = args.hermes_path
    if args.remote_profile:
        payload["remoteProfile"] = args.remote_profile
    entry, _reg = store.save_connection(payload)
    probe = None if args.no_test else probe_and_save_facts(entry)
    out = {"saved": entry, "probe": probe}
    lines = [
        f"Saved machine {entry['id']} ({entry['label']}) -> {_format_target(entry)} "
        f"[agent:{'on' if entry.get('agentExec') else 'off'}]"
    ]
    if probe is not None:
        prefix = "Reachable: " if probe["ok"] else "Probe failed "
        lines.append(f"{prefix}{_probe_summary(probe)}")
    _emit(out, as_json=args.json, lines=lines)
    return 0 if (probe is None or probe["ok"]) else 1


def _cmd_remove(args) -> int:
    entry = _resolve_entry(args.name)
    store.remove_connection(entry["id"])
    _emit(
        {"removed": entry["id"], "label": entry["label"]},
        as_json=args.json,
        lines=[f"Removed machine {entry['id']} ({entry['label']})."],
    )
    return 0


def _cmd_set_agent(args, *, allow: bool) -> int:
    entry = _resolve_entry(args.name)
    if entry["kind"] != "ssh":
        raise ConnectionStoreError(f'Machine "{entry["label"]}" is {entry["kind"]}, not an SSH machine.')
    updated, _reg = store.save_connection({"id": entry["id"], "kind": "ssh", "label": entry["label"],
                                           "agentExec": allow})
    state = "enabled" if allow else "disabled"
    _emit(
        {"machine": updated, "agent_exec": allow},
        as_json=args.json,
        lines=[f"Agent access {state} for {updated['id']} ({updated['label']})."],
    )
    return 0


def _cmd_describe(args) -> int:
    entry = _resolve_entry(args.name)
    if entry["kind"] != "ssh":
        raise ConnectionStoreError(f'Machine "{entry["label"]}" is {entry["kind"]}, not an SSH machine.')
    updated, _reg = store.save_connection({"id": entry["id"], "kind": "ssh", "label": entry["label"],
                                           "description": args.text})
    text = updated.get("description", "")
    _emit({"machine": updated}, as_json=args.json,
          lines=[f"{updated['id']}: {text}" if text else f"Description removed from {updated['id']}.",
                 "New chats see the change."])
    return 0


def _cmd_test(args) -> int:
    if args.name:
        entries = [_resolve_entry(args.name)]
        if entries[0]["kind"] != "ssh":
            raise ConnectionStoreError(f'Machine "{entries[0]["label"]}" is {entries[0]["kind"]}; '
                                       "`hermes machines test` probes SSH machines.")
    else:
        entries = [c for c in store.read_registry()["connections"] if c.get("kind") == "ssh"]
        if not entries:
            _emit({"results": []}, as_json=args.json, lines=["No SSH machines saved."])
            return 0
    results = [probe_and_save_facts(entry) for entry in entries]
    lines = []
    for res in results:
        tag = "OK  " if res["ok"] else "FAIL"
        lines.append(f"{tag} {res['id']:<18} {_probe_summary(res)}")
    _emit({"results": results}, as_json=args.json, lines=lines)
    return 0 if all(r["ok"] for r in results) else 1


def register_cli(parser) -> None:
    """Attach ``hermes machines`` subcommands to *parser*."""
    from hermes_cli.subcommands._shared import add_json_flag

    subs = parser.add_subparsers(dest="machines_action")

    p_list = subs.add_parser("list", aliases=["ls"], help="List saved machines")
    add_json_flag(p_list, "Output JSON")

    p_add = subs.add_parser("add", help="Add an SSH machine to the shared registry")
    p_add.add_argument("label", help="Unique machine name (e.g. devbox, homelab)")
    p_add.add_argument("target", help="SSH destination (ssh://[user@]host[:port] or [user@]host[:port])")
    p_add.add_argument("--description", default="", help="What to use it for; the agent reads this (max 200 characters)")
    p_add.add_argument("--key", default="", help="Path to an SSH private key")
    p_add.add_argument("--port", type=int, default=None, help="SSH port (overrides port in target)")
    p_add.add_argument("--hermes-path", default="", help="Path to hermes on the remote machine")
    p_add.add_argument("--remote-profile", dest="remote_profile", default="", help="Remote Hermes profile name")
    p_add.add_argument("--no-agent", action="store_true", help="Save without enabling agent tool access")
    p_add.add_argument("--no-test", action="store_true", help="Skip the SSH reachability probe after saving")
    add_json_flag(p_add, "Output JSON")

    p_rm = subs.add_parser("remove", aliases=["rm"], help="Remove a saved machine")
    p_rm.add_argument("name", help="Machine id or label")
    add_json_flag(p_rm, "Output JSON")

    p_describe = subs.add_parser("describe", help="Tell the agent what a saved SSH machine is for")
    p_describe.add_argument("name", help="Machine id or label")
    p_describe.add_argument("text", help='Description (max 200 characters); "" removes it')
    add_json_flag(p_describe, "Output JSON")

    p_test = subs.add_parser("test", aliases=["check"], help="Test SSH reachability and refresh the hardware facts the agent sees")
    p_test.add_argument("name", nargs="?", default=None, help="Machine id or label (omit to test all SSH machines)")
    add_json_flag(p_test, "Output JSON")

    p_allow = subs.add_parser("allow", help="Allow the agent to run tools on a saved SSH machine")
    p_allow.add_argument("name", help="Machine id or label")
    add_json_flag(p_allow, "Output JSON")

    p_deny = subs.add_parser("deny", help="Disable agent tool access on a saved SSH machine")
    p_deny.add_argument("name", help="Machine id or label")
    add_json_flag(p_deny, "Output JSON")


_ACTION_HANDLERS = {
    "list": _cmd_list,
    "ls": _cmd_list,
    "add": _cmd_add,
    "remove": _cmd_remove,
    "rm": _cmd_remove,
    "describe": _cmd_describe,
    "test": _cmd_test,
    "check": _cmd_test,
    "allow": lambda args: _cmd_set_agent(args, allow=True),
    "deny": lambda args: _cmd_set_agent(args, allow=False),
}


def machines_command(args) -> None:
    """Dispatch ``hermes machines <action>``."""
    action = getattr(args, "machines_action", None) or "list"
    if not hasattr(args, "json"):
        args.json = False
    handler = _ACTION_HANDLERS.get(action)
    if handler is None:
        print(f"Unknown machines action: {action}", file=sys.stderr)
        sys.exit(2)
    try:
        rc = handler(args)
    except (ConnectionStoreError, store.NoSuchConnection, store.ConnectionStoreBusy) as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2, ensure_ascii=False))
        else:
            print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    if rc != 0:
        sys.exit(rc)
