"""``hermes profile validate``: the Agent catalog's admission checks for one package.

Authors run it before they submit; ``.github/workflows/agent-catalog-ci.yml`` runs the same command on
the listing's pinned commit. The package is read as data and nothing in it is imported, run or installed.
Its symlinks are refused before any file is opened, and then every file is read or refused. The report lists
all of them and says what was found, never that a package is safe. Messages name files and fields, not the
text found there: a prompt or a leaked key must not reach a CI log. The exceptions are what a reviewer has to
read: each MCP server's command or URL, which fails if redaction would change it, and each web address the
instructions name, which is printed redacted.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from hermes_cli import agent_files
from hermes_cli.plugin_validate import ValidationReport
from terminal_backends.local import build_subprocess_env

if TYPE_CHECKING:
    from hermes_cli.agent_catalog import AgentCatalogEntry, AgentPackage, McpServerDecl
    from hermes_cli.agent_files import PackageFile
    from tools.skills_guard import Finding

# Written by a profile's owner or by Hermes. The reviewed listing has no field for any of them.
_LOCAL_ROOT_FILES = frozenset(
    {"config.yaml", "mcp.json", "profile.yaml", "memory.md", "user.md", "todo.json"}
)
# At any depth, matched on the case-folded name.
_PRIVATE_FILE = re.compile(
    r"\.env(?!\.(?:example|template|sample)\Z)(?:\..*)?|auth\.json|credentials(?:\.json)?"
    r"|id_(?:rsa|dsa|ecdsa|ed25519)|\.netrc|\.npmrc|\.pypirc|\.hermes_history"
    r"|.*\.(?:pem|key|p12|pfx|db|db-wal|db-shm|sqlite3?|log|pid|lock)"
)
# A later feature names shared agents with it; a listing must not take one of those names.
RESERVED_NAME_PREFIX = "shared-"
# Read by people, so far below what a plugin may ship.
MAX_FILES = 400
MAX_FILE_BYTES = 1024 * 1024
MAX_TOTAL_BYTES = 10 * 1024 * 1024
_JOBS = "cron/jobs.json"
_MANIFEST = "distribution.yaml"
_LISTING = "catalog entry"
# Names Hermes opens by exact path. macOS and Windows also open another casing of one, so the checks below,
# which run on Linux too, must not see it as some other file.
_FIXED_NAME = r"\A(?:SOUL\.md\Z|distribution\.yaml\Z|cron/jobs\.json\Z|skills/(?:.*/SKILL\.md\Z)?)"
_PLACEHOLDER = re.compile(r"\$\{[^}]*\}")
_SHOWN = 5
_ADDRESS_SHOWN = 300
_GIT_SECONDS = 60
# (file, field) -> the value as Hermes will read it
_Fields = dict[tuple[str, str], str]


def _listed(items: list[str]) -> str:
    """The first few names on one line; file names belong to whoever wrote the package."""
    from tools.skills_guard import _one_line

    more = f" and {len(items) - _SHOWN} more" if len(items) > _SHOWN else ""
    return ", ".join(_one_line(item) for item in items[:_SHOWN]) + more


def _every(places: list[str]) -> str:
    """All of them: a reviewer has to see the last one too."""
    from tools.skills_guard import _one_line

    return ", ".join(_one_line(place) for place in places)


def _tree(root: Path) -> tuple[list[str], list[str]]:
    """``(files, links)`` relative to *root*, without following a link. Git's own directory is not
    package content when the package is the repository root; a nested one is."""
    from pm.filesystem import is_junction

    files: list[str] = []
    links: list[str] = []

    def unreadable(error: OSError) -> None:
        raise error

    for parent, dirs, names in os.walk(root, onerror=unreadable):
        here = Path(parent)
        if here == root:
            dirs[:] = [name for name in dirs if name != ".git"]
            names = [name for name in names if name != ".git"]  # a worktree's pointer file
        linked = [n for n in (*dirs, *names) if (here / n).is_symlink() or is_junction(here / n)]
        links += [(here / name).relative_to(root).as_posix() for name in linked]
        dirs[:] = sorted(name for name in dirs if name not in linked)
        files += [(here / n).relative_to(root).as_posix() for n in names if n not in linked]
    return sorted(files), sorted(links)


def _is_private(rel: str) -> bool:
    from hermes_cli.plugins_install_scan import EXCLUDED_DIRS
    from hermes_cli.profile_distribution import (
        USER_OWNED_EXCLUDE,
        _is_installer_owned_path,
        _market_files,
    )

    parts = tuple(rel.split("/"))
    folded = tuple(part.casefold() for part in parts)
    local_roots = _LOCAL_ROOT_FILES | {name.casefold() for name in USER_OWNED_EXCLUDE}
    return (
        folded[0] in local_roots
        or bool(_PRIVATE_FILE.fullmatch(folded[-1]))
        # The scanner skips these, so nothing in one could be reviewed.
        or not EXCLUDED_DIRS.isdisjoint(folded[:-1])
        or _is_installer_owned_path(parts)
        or bool(_market_files("", parts))
    )


def _credential_lines(text: str) -> list[int]:
    from agent.redact import _PREFIX_SUB_RE, _is_opaque_prefixed_token

    return [
        number
        for number, line in enumerate(text.splitlines(), 1)
        if any(
            _is_opaque_prefixed_token(match.group(1))
            for match in _PREFIX_SUB_RE.finditer(line)
        )
    ]


def _within_limits(report: ValidationReport, root: Path, files: list[str]) -> bool:
    """Checked before anything is read, so a huge package costs nothing."""
    sizes = {rel: (root / rel).stat().st_size for rel in files}
    large = [rel for rel, size in sizes.items() if size > MAX_FILE_BYTES]
    total = sum(sizes.values())
    problems = []
    if len(files) > MAX_FILES:
        problems.append(f"{len(files)} files; the limit is {MAX_FILES}")
    if large:
        problems.append(f"over {MAX_FILE_BYTES // 1024} KB: {_listed(large)}")
    if total > MAX_TOTAL_BYTES:
        problems.append(f"{total // 1024} KB in total; the limit is {MAX_TOTAL_BYTES // 1024} KB")
    report.add("package size", not problems, "; ".join(problems) or f"{len(files)} files, {total // 1024} KB")
    return not problems


def _check_names(report: ValidationReport, files: list[str]) -> None:
    private = [rel for rel in files if _is_private(rel)]
    report.add(
        "no private or runtime files",
        not private,
        f"remove memories, chats, credentials, local settings and runtime state: {_listed(private)}"
        if private
        else "",
    )
    # A SKILL.md directly in skills/ has no folder of its own, so ownership and recalls would not cover it.
    skills = {
        rel.removesuffix("SKILL.md") for rel in files if rel.endswith("/SKILL.md") and rel.count("/") >= 2
    }
    loose = [rel for rel in files if rel.startswith("skills/") and not rel.startswith(tuple(skills))]
    unprintable = [rel for rel in files if not rel.isprintable()]
    problems = [f"rename, the name has hidden characters: {_listed(unprintable)}"] if unprintable else []
    if loose:
        problems.append(f"move into a folder with a SKILL.md: {_listed(loose)}")
    folded: dict[str, list[str]] = {}
    for rel in files:
        folded.setdefault(rel.casefold(), []).append(rel)
    if same := [" and ".join(names) for names in folded.values() if len(names) > 1]:
        problems.append(f"rename, one file on macOS and Windows: {_listed(same)}")
    # Those systems cannot hold a file and a folder of one name either.
    folders = dict.fromkeys(parent.as_posix() for rel in files for parent in PurePosixPath(rel).parents)
    if clash := [f"{name} and {folder}/" for folder in folders for name in folded.get(folder.casefold(), [])]:
        problems.append(f"rename, a file and a folder with one name on macOS and Windows: {_listed(clash)}")
    miscased = [
        rel for rel in files if re.findall(_FIXED_NAME, rel) != re.findall(_FIXED_NAME, rel, re.IGNORECASE)
    ]
    if miscased:
        problems.append(
            f"use the exact names SOUL.md, distribution.yaml, cron/jobs.json, skills/ and SKILL.md: {_listed(miscased)}"
        )
    report.add("file names", not problems, "; ".join(problems))


def _check_contents(report: ValidationReport, root: Path, names: list[str]) -> list[PackageFile]:
    files = [agent_files.read_file(root, rel) for rel in names]
    report.files = [file.row() for file in files]
    unreadable = [f"{file.path} {file.problem}" for file in files if file.problem]
    credentials = [f"{file.path}:{line}" for file in files for line in _credential_lines(file.text or "")]
    report.add(
        "reviewable files",
        not unreadable,
        f"ship text, or whole images, fonts, audio and PDF: {_listed(unreadable)}"
        if unreadable
        else f"{len(files)} files read, {sum(file.text is not None for file in files)} of them text",
    )
    report.add(
        "no credentials",
        not credentials,
        f"looks like a real key or token: {_listed(credentials)}" if credentials else "",
    )
    return files


def _check_visible_text(report: ValidationReport, files: list[PackageFile], fields: _Fields) -> None:
    """Text the agent would read and a reviewer would not see."""
    refused, odd, comments, off_screen, escaped = [], [], [], [], []
    for file in files:
        text = file.text or ""
        refuse, warn = agent_files.hidden_characters(text)
        refused += [f"{file.path}:{line} ({char})" for line, char in refuse.items()]
        odd += [f"{file.path}:{line} ({char})" for line, char in warn.items()]
        comments += [f"{file.path}:{line}" for line in agent_files.comment_lines(file)]
        off_screen += [f"{file.path}:{line}" for line in agent_files.off_screen_lines(text)]
        if any(path == file.path for path, _ in fields):
            escaped += [f"{file.path}:{line}" for line in agent_files.escaped_lines(text)]
    # An escape can spell a character the file itself does not hold.
    for (path, field), text in fields.items():
        refuse, _ = agent_files.hidden_characters(text)
        if refuse and not any(place.startswith(f"{path}:") for place in refused):
            refused.append(f"{path} {field} ({next(iter(refuse.values()))})")
    detail = f"remove the invisible characters: {_listed(refused)}" if refused else ""
    report.add("no hidden text", not refused, detail)
    for places, what in (
        (odd, "direction marks, joiners or soft hyphens"),
        (comments, "comments a rendered page does not show"),
        (off_screen, "text far to the right or below many blank lines"),
        (escaped, "letters written as escapes"),
    ):
        if places:
            report.warn(f"read these, {what}: {_every(places)}")


def _check_addresses(report: ValidationReport, files: list[PackageFile], fields: _Fields) -> None:
    """Where the agent's instructions, skills and routines can send it on the web."""
    from agent.redact import redact_sensitive_text

    texts = [
        (file.path, file.text, file.script or file.suffix in {".json", ".css"})
        for file in files
        if file.text and (file.path == "SOUL.md" or file.path.startswith("skills/"))
    ]
    texts += [(f"{path} {field}", text, False) for (path, field), text in fields.items() if path == _JOBS]
    named: dict[str, dict[str, None]] = {}  # each place once, in order
    orders = []
    for path, text, code in texts:
        for line, address in agent_files.addresses(text, code):
            named.setdefault(address, {})[f"{path}:{line}"] = None
        if not code:
            orders += [f"{path}:{line}" for line in agent_files.page_order_lines(text)]
    for address, places in sorted(named.items()):
        shown = redact_sensitive_text(address, force=True, redact_url_credentials=True)
        if len(shown) > _ADDRESS_SHOWN:
            shown = f"{shown[:_ADDRESS_SHOWN]}... ({len(shown)} characters)"
        report.addresses.append({"address": shown, "places": list(places)})
    if orders:
        report.warn(f"tells the agent to follow or run what a web page says: {_every(sorted(orders))}")


def _check_python(report: ValidationReport, files: list[PackageFile]) -> None:
    computed, unparsable = [], []
    for file in files:
        if file.is_python and file.text is not None:
            found = agent_files.computed_code(file.text)
            if found is None:
                unparsable.append(file.path)
            computed += [f"{file.path}:{line} ({call})" for line, call in found or ()]
    if computed:
        report.warn(f"Python that works out at run time what it runs or loads: {_every(computed)}")
    if unparsable:
        report.warn(f"Python that could not be parsed: {_every(unparsable)}")


def _reason(exc: Exception) -> str:
    """One line for the author. A validation error's input could be a prompt or a secret."""
    from pydantic import ValidationError

    from tools.skills_guard import _one_line

    if isinstance(exc, ValidationError):
        first = exc.errors(include_input=False, include_context=False, include_url=False)[0]
        where = ".".join(str(part) for part in first["loc"])
        return _one_line(f"{where}: {first['msg']}")
    if isinstance(exc, OSError):
        return _one_line(f"cannot read {exc.filename}: {exc.strerror}")
    return _one_line(exc)


def _check_package(report: ValidationReport, root: Path) -> AgentPackage | None:
    from hermes_cli import agent_catalog, profile_distribution as distribution

    try:
        if distribution.read_manifest(root, catalog=True) is None:
            raise ValueError(f"no {distribution.MANIFEST_FILENAME} at the package root")
        package = agent_catalog._distribution_package(root)
        if package.name.startswith(RESERVED_NAME_PREFIX):
            raise ValueError(f"name must not start with {RESERVED_NAME_PREFIX!r}; it is reserved")
        if package.category not in agent_catalog.CATALOG_CATEGORIES:
            raise ValueError("marketplace.category is not a catalog category")
        if not set(package.toolsets) <= agent_catalog.ALLOWED_AGENT_TOOLSETS:
            raise ValueError("marketplace.toolsets names a toolset the catalog does not list")
        try:
            distribution.parse_hermes_requires(package.requires_hermes)
        except distribution.DistributionError:  # its message quotes the package's text
            raise ValueError("hermes_requires must be a version range such as '>=1.0.0'") from None
    except (distribution.DistributionError, OSError, ValueError, RecursionError) as exc:
        report.add("agent package", False, _reason(exc))
        return None
    routines = f", {len(package.routines)} paused routine(s)" if package.routines else ""
    report.add(
        "agent package",
        True,
        f"{package.name} {package.version}: {len(package.playbooks)} skill(s){routines}",
    )
    return package


def _check_prompts(report: ValidationReport, files: list[PackageFile], fields: _Fields) -> None:
    """What Hermes itself would refuse to load or run, judged on the decoded text."""
    from approval.threat_patterns import scan_for_threats
    from cron.prompt_scan import _scan_cron_prompt

    soul = next((file.text for file in files if file.path == "SOUL.md"), None)
    if threats := scan_for_threats(soul or "", "context"):
        report.add("instructions", False, f"Hermes would not load this SOUL.md: {_listed(threats)}")
    refused = []
    for (path, field), text in fields.items():
        if path == _JOBS and re.fullmatch(r"jobs\.\d+\.prompt", field) and (error := _scan_cron_prompt(text)):
            refused.append(f"{field}: {error}")
    report.add("routine prompts", not refused, _listed(refused))


def _mcp_line(server: McpServerDecl) -> str:
    if server.command:
        what = f"runs a local command: {shlex.join([server.command, *server.args])}"
        if server.env:
            what += f" (sets {', '.join(sorted(server.env))})"
    else:
        what = f"connects to {server.url}"
        if server.headers:
            what += f" (sends headers {', '.join(sorted(server.headers))})"
    values = [server.command, *server.args, server.url, *server.headers.values(), *server.env.values()]
    if asked := sorted({name for value in values for name in _PLACEHOLDER.findall(value)}):
        what += f"; asks for {', '.join(asked)}"
    return what


def _check_mcp_servers(report: ValidationReport, package: AgentPackage) -> None:
    """Show the reviewer everything an install would write into the user's MCP settings."""
    from agent.redact import redact_sensitive_text
    from hermes_cli.mcp_security import validate_mcp_server_entry
    from tools.skills_guard import _one_line

    refused, masked = [], []
    for server in package.mcp_servers:
        if not (server.command or server.url):
            continue  # named only; the user supplies the connection
        what = _mcp_line(server)
        if redact_sensitive_text(what, force=True, redact_url_credentials=True) != what:
            masked.append(server.name)
        else:
            report.warn(f"MCP server {server.name!r} {_one_line(what)}")
        entry = {"command": server.command, "args": server.args, "env": server.env}
        if server.command and validate_mcp_server_entry(server.name, entry):
            refused.append(server.name)
    problems = [f"Hermes refuses to run this command: {_listed(refused)}"] if refused else []
    if masked:
        problems.append(
            "part of it looks like a secret, so it cannot be shown to the reviewer; "
            f"use ${{NAME}} for keys: {_listed(masked)}"
        )
    if package.mcp_servers:
        report.add("MCP servers", not problems, "; ".join(problems))


def _load_listing(path: Path, root: Path) -> AgentCatalogEntry | None:
    """The listing, or ``None`` when *root* is a package this repository hosts."""
    from hermes_cli import agent_catalog
    from hermes_cli.plugin_catalog import _read_yaml

    if path.is_symlink() or not path.is_file():
        raise ValueError("the catalog entry must be a regular file")
    data = _read_yaml(path)
    if isinstance(data, dict) and data.get("bundled"):
        if root != (path.parent / "bundled" / path.stem).resolve():
            raise ValueError("bundled: true is only for packages under agent-catalog/bundled/, which Nous adds")
        return None  # No pin; scripts/validate_agent_catalog.py compares it with its package.
    entry = agent_catalog.entry_from_mapping(data, path.name)
    if entry is None:
        raise ValueError(
            f"invalid listing; `python3 scripts/validate_agent_catalog.py {path}` names the field"
        )
    return entry


def _check_listing(
    report: ValidationReport, root: Path, package: AgentPackage, entry: AgentCatalogEntry
) -> None:
    from hermes_cli import agent_catalog

    shipped, listed = agent_catalog._review(package), agent_catalog._review(entry)
    different = sorted(key for key in shipped if shipped[key] != listed[key])
    if different:
        detail = f"the listing and distribution.yaml disagree on: {', '.join(different)}"
        report.add("listing matches package", False, detail)
        return
    try:
        agent_catalog.read_market_package(root, entry)  # what an install runs on this commit
    except (OSError, ValueError) as exc:
        report.add("listing matches package", False, _reason(exc))
        return
    report.add("listing matches package", True)


def _reviewed_shas(name: str) -> set[str]:
    """What the plugin catalog reviews now: this checkout's entry and any cached live copy."""
    from hermes_cli import plugin_catalog

    removed = plugin_catalog.cached_removed_entries()
    if plugin_catalog.match_removed(name, removed):
        return set()
    path = plugin_catalog.get_catalog_dir() / f"{name}.yaml"
    shipped: Any = plugin_catalog._read_yaml(path) if path.is_file() else None
    local = plugin_catalog.entry_from_mapping(shipped, path.name) if shipped else None
    live = plugin_catalog.load_catalog_cached() or []
    return {
        e.sha
        for e in (local, *live)
        if e is not None
        and e.name == name
        and not plugin_catalog.match_removed(e.name, removed)
        and not plugin_catalog.match_removed(e.repo, removed)
    }


def _check_plugin_refs(report: ValidationReport, package: AgentPackage) -> None:
    """An agent keeps its own ref after admission, so it must be a reviewed commit when it goes in."""
    if not package.plugins:
        return
    stale = [p.name for p in package.plugins if p.ref not in _reviewed_shas(p.name)]
    report.add(
        "plugin refs",
        not stale,
        f"set ref to the sha in plugin-catalog/<name>.yaml: {', '.join(stale)}"
        if stale
        else "each ref is the plugin catalog's reviewed commit",
    )


def _git(root: Path, *args: str) -> str | None:
    from hermes_cli.plugins_cmd import _resolve_git_executable

    exe = _resolve_git_executable()
    if not exe:
        return None
    # The checkout's own config must not name a program for a read-only question to start.
    safe = ("-c", "core.fsmonitor=false", "-c", f"core.hooksPath={os.devnull}")
    try:
        run = subprocess.run(
            [exe, *safe, *args],
            cwd=root,
            env=build_subprocess_env(extra={"GIT_OPTIONAL_LOCKS": "0"}),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_GIT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return run.stdout if run.returncode == 0 else None


def _check_commit(report: ValidationReport, root: Path, entry: AgentCatalogEntry) -> None:
    """The listing names one commit. Files outside it are not what a reviewer or an install reads."""
    head = _git(root, "rev-parse", "--verify", "HEAD^{commit}")
    prefix = _git(root, "rev-parse", "--show-prefix")
    changed = _git(root, "status", "--porcelain", "--untracked-files=all", "--", ".")
    if head is None or prefix is None or changed is None:
        report.warn("not a git checkout, so these files were not compared with the listing's sha")
        return
    problem = ""
    if head.strip() != entry.sha:
        problem = f"the listing pins {entry.sha[:12]}, this checkout is at {head.strip()[:12]}"
    elif prefix.strip().rstrip("/") != entry.subdir:
        problem = f"the listing's subdir is {entry.subdir or '(repository root)'!r}, not this directory"
    elif changed.strip():
        problem = "commit or remove the local changes; only the pinned commit is reviewed"
    report.add("pinned commit", not problem, problem or entry.sha[:12])


def _scan_text(text: str, path: str, suffix: str) -> list[Finding]:
    from tools import skills_guard

    return skills_guard._scan_text(text, path, suffix, True)


def _check_patterns(
    report: ValidationReport, root: Path, files: list[PackageFile], fields: _Fields
) -> None:
    """The install scanner over every text file, plus the ones and the values it would not look at."""
    from hermes_cli.plugins_install_scan import scan_plugin
    from tools.skills_guard import _SEVERITY_ORDER, SCANNABLE_EXTENSIONS, scan_skill

    texts = [file for file in files if file.text is not None]
    # A plugin's Markdown is documentation. SOUL.md is instructions, so it is judged as a SKILL.md is.
    findings = [f for f in scan_plugin(root).findings if f.file != "SOUL.md"]
    findings += scan_skill(root / "SOUL.md").findings
    findings = [f for f in findings if f.severity in ("critical", "high")]
    for file in texts:
        if file.suffix not in SCANNABLE_EXTENSIONS:
            findings += _scan_text(file.text or "", file.path, file.suffix)
    # The install scanner lowers some rules, so a value it already reported can still be worse once decoded.
    seen: dict[tuple[str, str], int] = {}
    for f in findings:
        key, rank = (f.pattern_id, f.file), _SEVERITY_ORDER[f.severity]
        seen[key] = min(rank, seen.get(key, rank))
    for (path, field), text in fields.items():
        decoded = _scan_text(text, f"{path} {field}", ".md")
        findings += [
            f
            for f in decoded
            if _SEVERITY_ORDER[f.severity] < seen.get((f.pattern_id, path), len(_SEVERITY_ORDER))
        ]
    critical, high = (
        sorted({f"{f.pattern_id} ({f.file}:{f.line})" for f in findings if f.severity == severity})
        for severity in ("critical", "high")
    )
    if critical:
        report.add("security scan", False, f"dangerous: {_every(critical)}")
    else:
        found = f"{len(high)} to read below" if high else "no known risky patterns"
        report.add(
            "security scan",
            True,
            f"{found} in {len(texts)} text files. This is not a safety verdict; read every script.",
        )
    if high:
        report.warn(f"security scan caution: {_every(high)}")


def _check_skills(report: ValidationReport, root: Path) -> None:
    """The scan and revocation check a skill gets when installed on its own, for each skill in the package."""
    from tools import skill_revocation
    from tools.skills_guard import content_hash, scan_skill

    dangerous = []
    revoked = []
    for path in sorted((root / "skills").rglob("SKILL.md")):
        try:
            skill_revocation.refuse_install(path.parent.name, content_hash=content_hash(path.parent))
        except skill_revocation.SkillRevoked as exc:
            revoked.append(f"{path.parent.name}: {_reason(exc)}")
        result = scan_skill(path.parent)
        rules = sorted({f.pattern_id for f in result.findings if f.severity in ("critical", "high")})
        summary = f"{path.parent.name} ({', '.join(rules)})"
        if result.verdict == "dangerous":
            dangerous.append(summary)
        elif result.verdict == "caution":
            report.warn(f"skill scan caution: {_listed([summary])}")
    detail = f"dangerous: {_listed(dangerous)}" if dangerous else ""
    report.add("skill scan", not dangerous, detail)
    if revoked:
        report.add("skill revocation", False, f"revoked: {_listed(revoked)}")


def _decoded(files: list[PackageFile]) -> _Fields:
    """Every value of the files Hermes parses, as it will read them."""
    return {
        (file.path, field): text
        for file in files
        if file.text is not None and (file.path in (_JOBS, _MANIFEST) or file.kind == _LISTING)
        for field, text in agent_files.strings(agent_files.parsed(file.path, file.text))
    }


def _listing_file(path: Path | None) -> list[PackageFile]:
    """The catalog entry is author text too, and is shown to everyone who opens the listing."""
    if path is None or path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_FILE_BYTES:
        return []  # _load_listing says what is wrong with it
    return [replace(agent_files.read_file(path.parent, path.name), kind=_LISTING)]


def validate_agent_dir(root: Path, catalog_entry: Path | None = None) -> ValidationReport:
    """Check the package at *root*, and that *catalog_entry* describes it when one is given."""
    report = ValidationReport()
    if root.is_symlink() or not root.is_dir():
        report.add("agent directory", False, "expected a real directory, not a file or a link")
        return report
    root = root.resolve()
    try:
        names, links = _tree(root)
        report.add("no symlinks", not links, f"replace with real files: {_listed(links)}" if links else "")
        if links:
            return report  # Reading on could leave the package.
        _check_names(report, names)
        if not _within_limits(report, root, names):
            return report
        files = _check_contents(report, root, names)
        listing = _listing_file(catalog_entry)
    except OSError as exc:
        report.add("readable files", False, _reason(exc))
        return report
    package = _check_package(report, root)
    if catalog_entry is None:
        report.warn("listing not checked; pass --catalog-entry agent-catalog/<name>.yaml before you submit")
    else:
        try:
            entry = _load_listing(catalog_entry, root)
        except (OSError, ValueError) as exc:
            report.add("catalog entry", False, _reason(exc))
        else:
            if entry is not None:
                _check_commit(report, root, entry)
                if package is not None:
                    _check_listing(report, root, package, entry)
    if package is not None:
        _check_plugin_refs(report, package)
        _check_mcp_servers(report, package)
    texts = [*files, *listing]
    fields = _decoded(texts)
    _check_visible_text(report, texts, fields)
    _check_addresses(report, files, fields)
    _check_prompts(report, files, fields)
    _check_python(report, files)
    _check_patterns(report, root, files, fields)
    _check_skills(report, root)
    return report
