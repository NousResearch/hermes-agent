"""Declarative permission rules: ``permissions.allow`` / ``permissions.ask`` / ``permissions.deny``.

A rule is ``Tool`` or ``Tool(argument)``::

    Bash                          any terminal call
    Bash(npm run *)               terminal commands starting with "npm run " (a trailing
                                  " *" also matches the bare prefix)
    Read(~/.ssh/**)               path tools (read_file/write_file/patch/search_files)
                                  under ~/.ssh  ("**" crosses "/", "*" does not)
    Read(!~/notes/draft.md)       every read except that file (negation, "!" before the
                                  argument or before the whole rule)
    WebFetch(domain:example.com)  web calls to that host and its subdomains
                                  ("*.example.com" matches subdomains only)
    Agent(Explore)                delegate_task calls of that agent type
    mcp__github__*                any tool of that MCP server (fnmatch on the tool name)

Buckets are evaluated DENY -> ASK -> ALLOW, first match wins; specificity never changes
the sequence, so an allow can never carve into a deny. claude-code tool names are accepted
as aliases (Bash/Read/Write/Edit/MultiEdit/Grep/Glob/WebFetch); Hermes names always work.

Fail-closed: a malformed rule denies the tool it names; a malformed ``deny`` list denies
every tool; a malformed ``permissions`` section denies every tool. A malformed ``allow``
or ``ask`` list is ignored (failing closed there means not granting). Empty entries and
``#`` comments are skipped.

Dispatch enforces the deny bucket for every tool. The approval gate additionally honours
ask (forces the human gate, survives yolo/off) and allow (skips the prompt) for commands.
"""

from __future__ import annotations

import fnmatch
import logging
import os
import re
from dataclasses import dataclass
from urllib.parse import urlparse

logger = logging.getLogger("tools.approval")

_TOOL_ALIASES = {
    "agent": "delegate_task",
    "bash": "terminal",
    "read": "read_file",
    "write": "write_file",
    "edit": "write_file",
    "multiedit": "write_file",
    "grep": "search_files",
    "glob": "search_files",
    "webfetch": "web_extract",
}

_COMMAND_TOOLS = frozenset({"terminal"})
_PATH_TOOLS = frozenset({"read_file", "write_file", "patch", "search_files", "edit_file"})
_DOMAIN_TOOLS = frozenset({"web_extract"})
_AGENT_TOOLS = frozenset({"delegate_task"})

_COMMAND_ARG_KEYS = ("command", "cmd")
_PATH_ARG_KEYS = ("path", "file", "filepath", "filename")
_URL_ARG_KEYS = ("url", "urls")
_AGENT_ARG_KEYS = ("agent", "agent_type", "subagent_type")

_MAX_RULES_PER_BUCKET = 200  # a typo dumping thousands of rules must not slow every call

_DENY_ALL_RAW = "<malformed permissions.deny - every tool denied>"


@dataclass(frozen=True)
class Rule:
    raw: str
    tool: str  # normalized Hermes tool name, or an fnmatch pattern (may contain *)
    kind: str  # "tool" | "command" | "path" | "domain" | "agent" | "arg"
    pattern: str  # the argument pattern as written ("" for kind == "tool")
    negate: bool = False  # the rule matches when the pattern does NOT match
    rx: re.Pattern | None = None
    broken: str = ""  # non-empty when the rule could not be parsed (fail-closed deny)


_DENY_ALL = Rule(raw=_DENY_ALL_RAW, tool="*", kind="tool", pattern="")


def _normalize_tool(part: str) -> str:
    t = (part or "").strip().lower()
    return _TOOL_ALIASES.get(t, t)


def _compile_glob(pat: str, *, cross_slash_star: bool = False) -> re.Pattern:
    """fnmatch-style glob -> anchored regex. '*' stays inside one path segment,
    '**' crosses segments (unless ``cross_slash_star`` turns '*' into '.*')."""
    out: list[str] = []
    i = 0
    n = len(pat)
    while i < n:
        ch = pat[i]
        if ch == "*":
            if pat[i:i + 3] == "**/":
                out.append("(?:.*/)?")
                i += 3
                continue
            if pat[i:i + 2] == "**":
                out.append(".*")
                i += 2
                continue
            out.append(".*" if cross_slash_star else "[^/]*")
            i += 1
            continue
        if ch == "?" and not cross_slash_star:
            out.append("[^/]")
            i += 1
            continue
        out.append(re.escape(ch))
        i += 1
    return re.compile("^" + "".join(out) + "$", re.IGNORECASE)


def _anchored_path(pat: str) -> str:
    """gitignore-ish anchor: '~/' to home, '//' or '/' to absolute, './' to cwd, else any depth."""
    p = (pat or "").replace("\\", "/").strip()
    if p.startswith("~/"):
        home = os.path.expanduser("~").replace("\\", "/").rstrip("/")
        return home + "/" + p[2:]
    if p.startswith("//"):
        return p[2:]
    if p.startswith("/"):
        return p[1:]
    if p.startswith("./"):
        cwd = os.getcwd().replace("\\", "/").rstrip("/")
        return cwd + "/" + p[2:]
    return "**/" + p


def _compile_path(pat: str) -> re.Pattern:
    p = _anchored_path(pat)
    if p.endswith("/**"):  # the directory itself matches too
        base = _compile_glob(p[:-3]).pattern
        return re.compile(base[:-1] + "(?:$|/.*)$", re.IGNORECASE)
    return _compile_glob(p)


def _compile_command(pat: str) -> re.Pattern:
    """Prefix match: '*' matches anything; a trailing ' *' also matches the bare prefix."""
    p = (pat or "").strip()
    if p.endswith(" *"):
        core = _compile_glob(p[:-2], cross_slash_star=True).pattern
        return re.compile(core[:-1] + "(?: .*)?$", re.IGNORECASE)
    return _compile_glob(p, cross_slash_star=True)


def _host_matches(rule_host: str, host: str) -> bool:
    rule_host = (rule_host or "").lower().rstrip(".")
    host = (host or "").lower().rstrip(".")
    if not host:
        return False
    if rule_host.startswith("*."):
        return host.endswith("." + rule_host[2:])
    return host == rule_host or host.endswith("." + rule_host)


def _lenient_tool(raw: str) -> str:
    """Best-effort tool name from an unparseable rule, for the fail-closed deny."""
    s = (raw or "").strip().lstrip("!")
    i = s.find("(")
    return _normalize_tool(s[:i] if i != -1 else s) or "*"


def _parse_rule(raw) -> Rule | None:
    s = (raw or "").strip() if isinstance(raw, str) else ""
    if not s or s.startswith("#"):
        return None
    rule_negate = s.startswith("!")
    if rule_negate:
        s = s[1:].strip()
    i = s.find("(")
    if i == -1:
        tool_part, arg = s, None
    elif not s.endswith(")"):
        return Rule(raw=s, tool=_lenient_tool(s), kind="tool", pattern="",
                    broken="unbalanced parenthesis")
    else:
        tool_part, arg = s[:i].strip(), s[i + 1:-1].strip()

    tool = _normalize_tool(tool_part)
    if arg is None:
        return Rule(raw=s, tool=tool, kind="tool", pattern="", negate=rule_negate)

    arg_negate = arg.startswith("!")
    if arg_negate:
        arg = arg[1:].strip()
    negate = rule_negate or arg_negate

    try:
        if arg.startswith("domain:"):
            kind, pat = "domain", arg[len("domain:"):].strip()
            rx = re.compile(re.escape(pat.lower().rstrip(".")), re.IGNORECASE)
        elif tool in _COMMAND_TOOLS:
            kind, pat = "command", arg
            rx = _compile_command(arg)
        elif tool in _DOMAIN_TOOLS:
            kind, pat = "domain", arg
            rx = re.compile(re.escape(arg.lower().rstrip(".")), re.IGNORECASE)
        elif tool in _PATH_TOOLS:
            kind, pat = "path", arg
            rx = _compile_path(arg)
        elif tool in _AGENT_TOOLS:
            kind, pat = "agent", arg
            rx = _compile_glob(arg, cross_slash_star=True)
        else:
            kind, pat = "arg", arg
            rx = _compile_glob(arg, cross_slash_star=True)
    except re.error as exc:
        return Rule(raw=s, tool=tool, kind="tool", pattern="", broken=f"bad pattern: {exc}")
    return Rule(raw=s, tool=tool, kind=kind, pattern=pat, negate=negate, rx=rx)


def _permissions_config() -> dict:
    """The ``permissions`` section of the live config. Read-only contract: callers must
    not mutate the returned structure."""
    try:
        from hermes_cli.config import load_config_readonly
        section = load_config_readonly().get("permissions")
    except Exception as e:
        logger.warning("Failed to load permissions config: %s", e)
        return {}
    if section is None:
        return {}
    if not isinstance(section, dict):
        logger.warning("permissions config is malformed (%r) - failing closed: every tool denied", section)
        return {"deny": [_DENY_ALL_RAW]}
    return section


def _bucket_rules(bucket: str, cfg: dict | None = None) -> list[Rule]:
    section = _permissions_config() if cfg is None else cfg
    raw = section.get(bucket)
    if raw is None:
        return []
    if not isinstance(raw, list) or any(not isinstance(x, str) for x in raw):
        if bucket == "deny":
            logger.warning("permissions.%s is malformed (%r) - failing closed: every tool denied",
                           bucket, raw)
            return [_DENY_ALL]
        logger.warning("permissions.%s is malformed (%r) - bucket ignored", bucket, raw)
        return []
    rules: list[Rule] = []
    for entry in raw[:_MAX_RULES_PER_BUCKET]:
        rule = _parse_rule(entry)
        if rule is not None:
            rules.append(rule)
    return rules


def _arg_values(args, keys) -> list[str]:
    out: list[str] = []
    for k in keys:
        v = (args or {}).get(k)
        if isinstance(v, str) and v.strip():
            out.append(v)
        elif isinstance(v, list):
            out.extend(x for x in v if isinstance(x, str) and x.strip())
    return out


def _command_variants(command: str) -> list[str]:
    """The deobfuscated variants the dangerous-pattern detector uses, when available, so
    quoting tricks cannot sidestep a deny rule."""
    try:
        from tools.approval_detection import _deny_command_variants
        variants = _deny_command_variants(command)
        return list(variants) if variants else [command]
    except Exception:
        return [command]


def _path_matches(rx: re.Pattern, value: str) -> bool:
    norm = os.path.abspath(os.path.expanduser(value)).replace("\\", "/")
    return bool(rx.match(norm))


def _rule_matches(rule: Rule, tool_name: str, args) -> bool:
    t = (tool_name or "").lower()
    tool_hit = fnmatch.fnmatchcase(t, rule.tool)
    if rule.broken:
        return tool_hit or rule.tool == "*"
    if rule.kind == "tool":
        return (tool_hit != rule.negate) if rule.negate else tool_hit
    if not tool_hit:
        return False

    if rule.kind == "command":
        values: list[str] = []
        for v in _arg_values(args, _COMMAND_ARG_KEYS):
            values.extend(_command_variants(v))
        hit = any(rule.rx.match(v.strip()) for v in values)
    elif rule.kind == "path":
        hit = any(_path_matches(rule.rx, v) for v in _arg_values(args, _PATH_ARG_KEYS))
    elif rule.kind == "domain":
        hit = False
        for v in _arg_values(args, _URL_ARG_KEYS):
            host = urlparse(v if "//" in v else "//" + v).hostname or ""
            if _host_matches(rule.pattern, host):
                hit = True
                break
    elif rule.kind == "agent":
        hit = any(fnmatch.fnmatchcase(v.lower(), rule.pattern.lower())
                  for v in _arg_values(args, _AGENT_ARG_KEYS))
    else:  # arg: match the pattern against any string argument value
        hit = any(rule.rx.match(v) for v in _arg_values(args, tuple((args or {}).keys())))

    return (not hit) if rule.negate else hit


def evaluate(tool_name: str, args, *, cfg: dict | None = None) -> tuple[str, Rule] | None:
    """The first matching bucket for a tool call, or None.

    The buckets are evaluated deny -> ask_always -> ask -> allow and the first
    match wins. ``ask_always`` sits above ``ask`` because it asks for a human
    decision on EVERY attempt, while ``ask`` may be answered for the session.
    """
    for bucket in ("deny", "ask_always", "ask", "allow"):
        for rule in _bucket_rules(bucket, cfg):
            if _rule_matches(rule, tool_name, args):
                return bucket, rule
    return None


def deny_hit(tool_name: str, args, *, cfg: dict | None = None) -> str | None:
    """The raw deny rule text for a tool call, or None."""
    hit = evaluate(tool_name, args, cfg=cfg)
    if hit is not None and hit[0] == "deny":
        return hit[1].raw
    return None


def command_decision(command: str, *, cfg: dict | None = None) -> tuple[str, str] | None:
    """("deny"|"ask"|"allow", rule) for a terminal command, or None."""
    hit = evaluate("terminal", {"command": command}, cfg=cfg)
    if hit is None:
        return None
    return hit[0], hit[1].raw


# Programs whose "prefix" covers arbitrary code: a rule like ``Bash(python *)``
# would widen the blast radius far beyond the command the user approved, so no
# prefix rule is ever proposed for them.
_UNSAFE_PREFIX_PROGRAMS = frozenset({
    "sh", "bash", "zsh", "fish", "dash", "ksh", "cmd", "command", "powershell",
    "pwsh", "python", "python3", "py", "node", "nodejs", "deno", "bun", "ruby",
    "perl", "php", "xargs", "env", "sudo", "doas", "eval", "exec", "find", "awk",
    "sed", "make", "npx", "pnpm", "yarn", "docker", "kubectl",
})


def propose_amendment(command: str) -> str | None:
    """The ``permissions.allow`` rule that would cover this command, or None.

    Deterministic and conservative: the rule keeps the program and its first
    non-flag argument, so ``git push origin main`` proposes ``Bash(git push *)``.
    A shell or an interpreter can run anything, so for those the answer is None
    instead of a rule that would silently widen what the agent may do.
    """
    text = (command or "").strip()
    if not text or "\n" in text:
        return None
    parts = text.split()
    if not parts:
        return None
    exe = parts[0].rsplit("/", 1)[-1].rsplit("\\", 1)[-1].lower()
    if not exe or exe in _UNSAFE_PREFIX_PROGRAMS:
        return None
    for arg in parts[1:]:
        if not arg.startswith("-"):
            return f"Bash({exe} {arg} *)"
    return f"Bash({exe} *)"


def deny_message(rule: str) -> str:
    if rule == _DENY_ALL_RAW:
        return ("BLOCKED: the permissions.deny list in config.yaml is malformed, so every tool "
                "is denied (fail-closed). Fix or remove the permissions section, then retry.")
    return (f"BLOCKED: this call matches the permissions.deny rule '{rule}' (config.yaml). It "
            "cannot be executed via the agent - not even with --yolo or approvals.mode=off. Do "
            "NOT retry or rephrase; adjust or remove the rule if the action should be allowed.")
