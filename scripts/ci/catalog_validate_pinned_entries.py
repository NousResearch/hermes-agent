#!/usr/bin/env python3
"""Clone each changed catalog entry at its pinned sha and validate the plugin it names.

The supply-chain half of the plugin-catalog admission gate. For every entry path in
``$CHANGED_FILES`` (newline-separated) it refuses, in order:

* an entry file that is a symlink or missing;
* unusable PR-controlled fields (``catalog_entry_fields.py``);
* a repo that does not clone, or a pin that is not a reachable commit object;
* a subdir or any symlink in the clone that resolves outside the pinned clone;
* a subdir with no ``plugin.yaml``/``plugin.yml``/``plugin.json``;
* with ``--require-sdk-for-added``, a new native Python package, or a model-provider package it
  declares, without public SDK declarations (``--warn-sdk-for-added`` warns loudly instead);
* a failing ``hermes plugins validate --install-deps --catalog-entry <entry>``: the entry's
  maintainer-reviewed ``reviewed_scan_findings`` leave the scan verdict at this pin exactly as they
  do for a catalog install, each one printed with its reason; one that no longer occurs warns.
  When the entry's own ``requires_hermes``
  excludes the core it is validated against (an entry capped below this core loads on the older
  Hermes it names, not on this one), only the capability probe, the one check that imports the
  pin on this core, may fail; every other admission check must pass, and the PASS line names the
  reason;
* an ``attested_binaries`` path that is not a regular file, or has no build-provenance attestation
  from the entry's repo at the pinned sha (README rule 17);
* an unscannable payload: compiled binary, bytecode or archive hiding either (README rule 17);
* a self-updater (README rule 3).

With ``--agents`` the entries are agent-catalog ones. The clone and confinement checks are the same, then
``hermes profile validate --catalog-entry`` judges the package; it reads files and runs none of them.
An agent packaged in this repository (``agent-catalog/bundled/``) is judged where it is.
The log lists every file and web address, links every script, and links the changes since the listing's last pin.
Every caution, declared MCP servers included, is also a ``::warning`` for the reviewer.

Entries arrive in the environment, not on stdin, and every child runs with stdin closed:
``hermes plugins validate`` executes plugin-declared install code that could otherwise read stdin
and silently drain the remaining entry list. Run it with ``python3 -I``: cwd is the PR tree.

Exit 0 = every entry passed, 1 = at least one failed (one ``::error file=<entry>::`` line each).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from collections.abc import Callable
from functools import cache
from pathlib import Path
from urllib.parse import quote, urlsplit

_FIELDS_SCRIPT = Path(__file__).resolve().with_name("catalog_entry_fields.py")
_MANIFESTS = ("plugin.yaml", "plugin.yml", "plugin.json")
# A GitHub fetch. The pattern itself is plain (grep -E): the ajv exemption is applied in Python
# afterward, in _file_fetches_github, so it cannot be gamed by quoting/spacing of the ajv
# declaration (grep lookbehinds were brittle across minifiers) and cannot hide a real fetch that
# merely shares a line with the inert ajv id.
_SELF_UPDATE_FETCH = r"releases/latest|releases/download|raw\.githubusercontent\.com|codeload\.github\.com"
# ajv's bundled meta-schema declares its own identifier as `$id`/`$ref` = this URL. The string is
# matched by value against a schema ajv already holds in memory; it never drives a request. It is
# inert ONLY as a JSON-schema declaration -- `[$ or "]id/ref : "<url>"` -- so the same literal
# reused as an executable fetch base (new URL('/evil', ajvUrl)) is not exempt. The match is
# lexical: a declared id read back as a fetch base (new URL(p, s.$id)) is not caught, and
# escaped-JSON or backtick spellings stay flagged. "#" is the only terminator, so a traversal like
# .../data.json#/../../evil (or out of lib/refs) is a different, non-exempt URL and still counts.
_AJV_ID = "https://raw.githubusercontent.com/ajv-validator/ajv/master/lib/refs/data.json#"
_AJV_DECLARATION = re.compile(
    r"""["$](?:id|ref)["']?\s*:\s*["']""" + re.escape(_AJV_ID) + r"""["']""")
_GITHUB_FETCH = re.compile(_SELF_UPDATE_FETCH)


def _file_fetches_github(path: str) -> bool:
    # True when the file fetches from GitHub for real. ajv's inert meta-schema DECLARATION is
    # removed first (any quoting/spacing); whatever raw.githubusercontent / release URL remains is
    # a real fetch. Reading the file as text mirrors what grep -l would have matched.
    try:
        text = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return True  # unreadable here means the grep already flagged it; keep it flagged
    return bool(_GITHUB_FETCH.search(_AJV_DECLARATION.sub("", text)))


_SELF_UPDATE_WRITE = (r"writeTextFile|renamePath|writeFile\(|writeFileSync|renameSync|copyFileSync"
                      r"|cpSync|createWriteStream")
_SCRIPT_GLOBS = ("*.js", "*.mjs", "*.cjs", "*.ts", "*.jsx", "*.tsx", "*.mts", "*.cts")
# Maintainer-reviewed exceptions to the self-updater gate: a file that downloads a THIRD-PARTY tool
# pinned by checksum (not the plugin's own code) and unpacks it into its cache, or a file the grep
# misreads because it fetches nothing (a URL it only records, a test with a fake fetch). Keyed by
# repo + pinned sha + path + the file's sha256, so a re-pin or any edit to the file is gated
# again. It lives under scripts/ci/, which an entry PR may not touch (catalog_changed_entries.py).
_SELF_UPDATER_ALLOWLIST = Path(__file__).resolve().with_name("catalog_self_updater_allowlist.json")
# 600s: listed repos reach >1 GB (hermes-jackal-verified 1.43 GB, hindsight 741 MB); 120s would
# false-fail a re-pin on a slow runner.
_CLONE_SECONDS = 600
_CLONE_ATTEMPTS = 3
_CLONE_RETRY_SECONDS = 10
_VALIDATE_SECONDS = 600
_ATTEST_SECONDS = 120
_PROVENANCE = "https://slsa.dev/provenance/v1"


class EntryRejected(Exception):
    """The entry fails the gate; the message is the ``::error`` text."""


def _run(argv: list[str], timeout: int | None = None, **kwargs) -> subprocess.CompletedProcess:
    if argv[0] == "hermes":
        # Dependency installation and the capability probe must not inherit the attestation token.
        kwargs["env"] = {k: v for k, v in os.environ.items() if k not in {"GH_TOKEN", "GITHUB_TOKEN"}}
    if timeout is not None:
        argv = ["timeout", str(timeout), *argv]
    try:
        return subprocess.run(argv, stdin=subprocess.DEVNULL, check=False, **kwargs)
    except OSError:
        return subprocess.CompletedProcess(argv, 127, b"", b"")


def _substituted(output: bytes) -> str:
    # Shell command-substitution semantics the log lines were built with: NULs dropped, trailing
    # newlines stripped.
    return os.fsdecode(output.replace(b"\0", b"")).rstrip("\n")


_FIELDS = ("REPO", "SHA", "SUBDIR", "ATTESTED", "DEFAULT", "PLATFORMS", "REQUIRES_HERMES", "BAD")
# Flip to True (or pass --fail-on-default-rebuild) to make default: true venv rebuilds a hard CI error.
_FAIL_ON_DEFAULT_PLUGIN_REBUILD = False


def _read_fields(entry: str) -> dict[str, str]:
    """The entry's clone source from the isolated field reader; any malformed answer rejects it."""
    failed = dict.fromkeys(_FIELDS, "") | {"BAD": "catalog entry parser failed"}
    parsed = _run(["python3", "-I", str(_FIELDS_SCRIPT), entry], stdout=subprocess.PIPE)
    if parsed.returncode != 0:
        return failed
    try:
        fields = json.loads(parsed.stdout)
    except ValueError:
        return failed
    if not isinstance(fields, dict) or set(fields) != set(_FIELDS) \
            or not all(isinstance(value, str) for value in fields.values()):
        return failed
    return fields


def is_confined(path: str, root: str) -> bool:
    """Whether ``path``, with every symlink resolved, is ``root`` or lies under it."""
    resolved = os.path.realpath(path)
    return resolved == root or resolved.startswith(root + "/")


def escaping_symlink(clone_dir: str) -> str | None:
    """The first symlink anywhere in the clone (``.git`` aside) that resolves outside it.

    An unreadable directory counts as escaping: the walk cannot prove it confined.

    Confinement is per-symlink across the whole clone: the walk does not descend into a
    symlinked directory, so an allowed in-clone link like plugin/ext -> ../lib would otherwise
    hide lib/evil -> /outside from a plugin-dir-only scan while reads through it still escape
    the pin.
    """
    unreadable: list[str] = []
    for parent, dirnames, filenames in os.walk(clone_dir, onerror=lambda e: unreadable.append(e.filename)):
        names = dirnames + filenames
        if parent == clone_dir:
            names = [name for name in names if name != ".git"]
            dirnames[:] = [name for name in dirnames if name != ".git"]
        for name in names:
            link = os.path.join(parent, name)
            if os.path.islink(link) and not is_confined(link, clone_dir):
                return link
    return unreadable[0] if unreadable else None


def _checkout_pin(repo: str, sha: str, clone_dir: str) -> None:
    # Full clone (no --depth 1): the pinned sha may not be the branch tip.
    for attempt in range(1, _CLONE_ATTEMPTS + 1):
        returncode = _run(["git", "clone", repo, clone_dir], timeout=_CLONE_SECONDS).returncode
        if returncode == 0:
            break
        # This gate blocks merges, so ride out a short outage at the host. Not a clone that hit
        # its limit (124): repeating it would use up the job's own time limit.
        if returncode == 124 or attempt == _CLONE_ATTEMPTS:
            raise EntryRejected(f"clone failed for {repo}")
        time.sleep(_CLONE_RETRY_SECONDS)
    # The pin must name a commit object -- a tag-object sha would peel to a commit the reviewer
    # never declared as the pin.
    kind = _run(["git", "-C", clone_dir, "cat-file", "-t", sha],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    if _substituted(kind.stdout) != "commit":
        raise EntryRejected(f"pinned sha {sha} is not a commit object in {repo}")
    # SUPPLY-CHAIN GATE: the pinned sha must be reachable in the repo.
    if _run(["git", "-C", clone_dir, "checkout", "--detach", sha]).returncode != 0:
        raise EntryRejected(f"pinned sha {sha} is not reachable in {repo}")


def _check_confinement(clone_dir: str, plugin_dir: str, subdir: str) -> None:
    # A symlinked directory inside the clone could still point outside it, so confine the
    # resolved path under the clone, not the lexical one.
    if not is_confined(plugin_dir, clone_dir):
        raise EntryRejected(f"subdir '{subdir}' resolves outside the pinned clone")
    if escaping_symlink(clone_dir) is not None:
        raise EntryRejected("a symlink in the repo resolves outside the pinned clone")


def _check_attested(attested: str, plugin_dir: str, repo: str, sha: str) -> None:
    # A plugin that needs a native component lists it under attested_binaries (README rule 17).
    # Each must have been built by THIS repo at the pinned commit; a verified one is removed from
    # the clone, so the payload scan that follows ignores it and any other binary still fails.
    # Provenance says where a file came from, not what it does: every check that reads the
    # plugin's files (the self-updater grep) must run before this removes any of them.
    owner_repo = repo.removeprefix("https://github.com/").removesuffix(".git").removesuffix("/")
    for path in filter(None, attested.split("\n")):
        binary = f"{plugin_dir}/{path}"
        if os.path.islink(binary) or not os.path.isfile(binary):
            raise EntryRejected(f"attested_binaries path is not a regular file: {path}")
        verify = ["gh", "attestation", "verify", binary, "--repo", owner_repo,
                  "--source-digest", sha, "--predicate-type", _PROVENANCE]
        if _run(verify, timeout=_ATTEST_SECONDS).returncode != 0:
            raise EntryRejected(f"no build-provenance attestation for {path} at "
                                f"{owner_repo}@{sha} (README rule 17)")
        os.remove(binary)


def _check_payloads(plugin_dir: str) -> None:
    # UNSCANNABLE-PAYLOAD GATE (README rule 17). A reviewer and the install scanner must be able
    # to read everything shipped at the pin as source: no compiled binaries (by header),
    # committed bytecode, or archives hiding either.
    scanner = os.path.join(os.environ["GITHUB_WORKSPACE"], "scripts/scan_plugin_payloads.py")
    scan = _run(["python3", scanner, plugin_dir], stdout=subprocess.PIPE)
    if scan.returncode != 0:
        # Filenames are repo-controlled: strip newlines so none can forge a workflow command in
        # the log.
        found = _substituted(scan.stdout).replace("\n", ";")
        raise EntryRejected(f"unscannable executable payload (README rule 17): {found}")


def _allowlisted(path: str, plugin_dir: str, repo: str, sha: str) -> bool:
    rel = os.path.relpath(path, plugin_dir)
    try:
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return False
    return any(row.get("repo") == repo and row.get("sha") == sha and row.get("path") == rel
               and row.get("sha256") == digest
               for row in json.loads(_SELF_UPDATER_ALLOWLIST.read_text(encoding="utf-8-sig")))


def _check_self_updater(plugin_dir: str, repo: str = "", sha: str = "") -> None:
    # SELF-UPDATER GATE (README rule 3): the pin is the only update path. A desktop bundle that
    # both fetches from GitHub AND writes/renames plugin files is a self-updater; either half
    # alone is fine (a plugin may read the API, or manage its own data files). NUL-delimited
    # both ways: committed filenames with spaces or newlines must not split into grep options
    # or forged log lines.
    includes = [f"--include={glob}" for glob in _SCRIPT_GLOBS]
    # grep -E gives a cheap first cut of files mentioning any GitHub-fetch URL; _file_fetches_github
    # then drops those whose only match is ajv's inert meta-schema DECLARATION. NUL-delimited so
    # committed filenames with spaces or newlines cannot split into grep options or forge log lines.
    candidates = _run(["grep", "-rlZE", _SELF_UPDATE_FETCH, *includes, plugin_dir],
                      stdout=subprocess.PIPE).stdout
    real = b"\0".join(p for p in candidates.split(b"\0")
                      if p and _file_fetches_github(os.fsdecode(p)))
    if not real:
        return
    writers = subprocess.run(["xargs", "-r0", "grep", "-lZE", _SELF_UPDATE_WRITE],
                             input=real, stdout=subprocess.PIPE, check=False,
                             timeout=_VALIDATE_SECONDS).stdout
    flagged = [p for p in writers.split(b"\0")
               if p and not _allowlisted(os.fsdecode(p), plugin_dir, repo, sha)]
    found = _substituted(b"\0".join(flagged)).replace("\n", " ")
    if found:
        raise EntryRejected("self-updating code in catalog build (fetches GitHub AND writes "
                            f"plugin files): {found}")


def _workspace_root() -> Path:
    workspace = os.environ.get("GITHUB_WORKSPACE")
    if workspace:
        return Path(workspace).resolve()
    return Path(__file__).resolve().parents[2]


def _import_from_workspace() -> None:
    root = _workspace_root()
    ci_dir = str(Path(__file__).resolve().parent)
    for path_entry in (str(root), ci_dir):
        if path_entry not in sys.path:
            sys.path.append(path_entry)


def core_version() -> str:
    """The release the checked-out Hermes reports, as an install by catalog name compares it."""
    _import_from_workspace()
    from hermes_cli.plugins_manifest import running_hermes_version

    return running_hermes_version()


# The admission check that imports the pin and runs register() on this core. Every other check in
# `hermes plugins validate` reads the pinned files (manifest, scanner, core overrides, Desktop SDK use).
_LOAD_CHECKS = frozenset({"capability probe"})


def _printable(text: object) -> str:
    # Author text shows its control and invisible characters as escapes, so it cannot recolor, erase or
    # hide part of the log.
    return "".join(c if c.isprintable() else c.encode("unicode_escape", "surrogatepass").decode("ascii")
                   for c in str(text))


def _report_line(text: object) -> str:
    # One line, and no "::" anywhere in it, so no part of it can be read as a workflow command.
    return "  " + _printable(str(text).replace("\r", " ").replace("\n", " ")).replace("::", ": :")


_Packages = frozenset[tuple[str, str]]


def _package(repo: str, subdir: str) -> tuple[str, str]:
    url = urlsplit(repo)
    host, path = url.netloc.lower().removesuffix(":443"), url.path.rstrip("/")
    # GitHub ignores owner/repo case. Other HTTPS servers and git subdirectories need not.
    if host in {"github.com", "www.github.com"}:
        host, path = "github.com", path.lower()
    return url._replace(netloc=host, path=path.removesuffix(".git")).geturl(), subdir


def _base_packages() -> _Packages:
    """Match catalog_changed_entries.py's merge parent, including entries renamed or removed by the PR."""
    _import_from_workspace()
    from catalog_entry_fields import source_fields
    from ruamel.yaml import YAML

    result = _run(["git", "archive", "--format=tar", "HEAD^1:plugin-catalog", "--", "*.yaml"],
                  cwd=_workspace_root(), stdout=subprocess.PIPE)
    if result.returncode:
        raise EntryRejected("cannot read plugin-catalog at the PR base (HEAD^1)")
    packages = set()
    with tarfile.open(fileobj=io.BytesIO(result.stdout), mode="r:") as catalog:
        for member in catalog:
            if not member.isfile() or "/" in member.name or member.name == "removed.yaml":
                continue
            source = catalog.extractfile(member)
            if source is None:
                raise EntryRejected("cannot read base catalog entry")
            fields = source_fields(YAML(typ="safe").load(source.read()))
            if fields["BAD"]:
                raise EntryRejected(f"invalid base catalog entry: {member.name}")
            packages.add(_package(fields["REPO"], fields["SUBDIR"]))
    return frozenset(packages)


def _warn_sdk_required_soon(name: str, issues: list[str]) -> None:
    """Annotate the run and its summary page; the name and issues are plugin-controlled."""
    title = "Python SDK required soon"
    name, *lines = [_report_line(text).strip() for text in (name, *issues)]
    rest = (
        f"is not on hermes_sdk yet ({len(issues)} issue(s)). This is only a warning for now. Starting "
        "January 31, 2027, catalog CI rejects new and updated Python plugins that do not use hermes_sdk. Please "
        "migrate before then: see apps/docs/content/en/developer-guide/plugins/sdk-guide.md, and set "
        "requires_hermes in your manifest so older installs do not load the plugin. If the SDK lacks a seam you "
        "need, reach out early (https://discord.gg/NousResearch) and open an issue: "
        "https://github.com/NousResearch/hermes-agent/issues/new?template=feature_request.yml"
    )
    print(f"::warning title={title}::{_escape_gha_data(f'New Python plugin {name} {rest}')}")
    for line in lines:
        print(f"  {line}")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary:
        return
    # Code spans keep plugin text from rendering as markdown; a backtick would end the span early.
    name, *lines = [f"`{text.replace('`', chr(39))}`" for text in (name, *lines)]
    page = ["> [!WARNING]", f"> **{title}**", ">", f"> New Python plugin {name} {rest}", ">",
            *(f"> - {line}" for line in lines)]
    with open(summary, "a", encoding="utf-8", errors="replace") as out:
        out.write("\n".join(page) + "\n\n")


def _requires_sdk(plugin_dir: Path, repo: str, subdir: str, base: Callable[[], _Packages], *,
                  entry: str = "", warn_only_for_added: bool = False) -> bool:
    _import_from_workspace()
    from hermes_cli.plugin_sdk.admission import sdk_applicable, sdk_issues
    from hermes_cli.plugins_manifest import companion_providers
    from pm.plugin_declarations import native_manifest_file, read_native_manifest

    # A plugin without Python of its own (Desktop only) can still ship model-provider packages.
    try:
        manifest = native_manifest_file(plugin_dir)
        declared = read_native_manifest(manifest).get("provides_model_providers") if manifest else None
        companions = companion_providers(declared, plugin_dir)
    except ValueError as exc:
        print(_report_line(exc))
        raise EntryRejected("invalid plugin manifest or model provider companion") from None
    if not sdk_applicable(plugin_dir) and not companions:
        return False
    issues = sdk_issues(plugin_dir)
    issues += [f"{name}: {issue}" for name in companions for issue in sdk_issues(plugin_dir / name)]
    if _package(repo, subdir) in base():
        if issues:
            print(
                "::warning::Existing Python plugin is not on hermes_sdk yet "
                f"({len(issues)} issue(s)); see apps/docs/content/en/developer-guide/plugins/sdk-guide.md. "
                "Starting January 31, 2027, catalog CI rejects updates to Python plugins that do not use hermes_sdk."
            )
            for issue in issues:
                print(_report_line(issue))
        return False
    if warn_only_for_added:
        if issues:
            _warn_sdk_required_soon(entry or subdir or repo, issues)
        return False
    # A version cap may excuse a failed import, never an unsupported source declaration.
    if issues:
        for issue in issues:
            print(_report_line(issue))
        raise EntryRejected("new Python plugins must use the public hermes_sdk API")
    return True


def _json_report(command: list[str]) -> tuple[int, list[str], dict]:
    """Run a validate command with ``--json``, print its checks and warnings and return
    (exit code, failed checks, the report)."""
    label = " ".join(command[:3])
    run = _run(command, timeout=_VALIDATE_SECONDS, stdout=subprocess.PIPE)
    out = os.fsdecode(run.stdout or b"")
    # The report is printed last, its "{" alone at column 0; the dependency sync may print first.
    try:
        report = json.loads(out[out.rfind("\n{") + 1:])
        checks, warnings = report["checks"], report.get("warnings") or []
        failed = [check["name"] for check in checks if not check["ok"]]
    except (ValueError, KeyError, TypeError, AttributeError):
        raise EntryRejected(f"{label} gave no readable report") from None
    # The report the plain run prints, for the reviewer: caution scan findings pass admission and
    # are read here. Details are plugin-controlled (_report_line neutralises them).
    for check in checks:
        print(_report_line(f"{'✓' if check['ok'] else '✗'} {check['name']} — {check.get('detail') or ''}"))
    for warning in warnings:
        print(_report_line(f"⚠ {warning}"))
    return run.returncode, failed, {**report, "warnings": warnings}


def _validate_without_load(plugin_dir: str, entry: str) -> None:
    """``hermes plugins validate`` for a pin capped below this core: only the load may fail."""
    returncode, failed, _ = _json_report(
        ["hermes", "plugins", "validate", "--json", "--install-deps", "--catalog-entry", entry, plugin_dir])
    static = [str(name).replace("\n", " ") for name in failed if name not in _LOAD_CHECKS]
    if static:
        raise EntryRejected(f"hermes plugins validate failed: {', '.join(static)}")
    if returncode != 0 and not failed:
        raise EntryRejected("hermes plugins validate failed")


def core_excluded(requires_hermes: str, version: str) -> str:
    """Why the entry's ``requires_hermes`` excludes this core, or ``""`` when it admits it."""
    _import_from_workspace()
    from hermes_cli.plugins_manifest import version_satisfies

    if not requires_hermes or version_satisfies(requires_hermes, version):
        return ""
    return f"the entry requires hermes {requires_hermes}; this core is {version}"


def _escape_gha_property(value: str) -> str:
    """Escape a GitHub Actions workflow-command property value (e.g. ``file=...``)."""
    return (
        value.replace("%", "%25")
        .replace("\r", "%0D")
        .replace("\n", "%0A")
        .replace(":", "%3A")
        .replace(",", "%2C")
    )


def _escape_gha_data(value: str) -> str:
    """Escape a GitHub Actions workflow-command message body."""
    return value.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _check_default_venv_rebuild(
    entry: str,
    plugin_dir: str,
    *,
    platforms: list[str] | None = None,
    fail_on_rebuild: bool = False,
) -> None:
    """Warn (or fail when *fail_on_rebuild* is set) if a ``default: true`` plugin triggers a PM venv rebuild."""
    root = _workspace_root()
    _import_from_workspace()
    from catalog_default_plugin_lint import check_default_plugin_venv_rebuild

    try:
        result = check_default_plugin_venv_rebuild(
            Path(plugin_dir),
            project_root=root,
            platforms=platforms or None,
        )
    except (OSError, ValueError) as exc:
        detail = str(exc).replace("\r", " ").replace("\n", " ")
        message = f"default: true plugin could not be checked for venv rebuild impact: {detail}"
        if fail_on_rebuild:
            raise EntryRejected(message) from exc
        print(f"::warning file={_escape_gha_property(entry)}::{_escape_gha_data(message)}")
        return

    if not result.triggers_rebuild:
        return

    reason = result.reason.replace("\r", " ").replace("\n", " ")
    guidance = result.guidance.replace("\r", " ").replace("\n", " ")
    summary = f"default: true plugin triggers a PM venv rebuild ({reason}). {guidance}"
    if fail_on_rebuild:
        raise EntryRejected(summary)
    print(f"::warning file={_escape_gha_property(entry)}::{_escape_gha_data(summary)}")
    print(
        f"⚠ default: true venv rebuild warning for {entry}:\n"
        f"  Trigger: {reason}\n"
        f"  Impact & how to avoid: {guidance}",
        file=sys.stderr,
    )


def _clone_entry(fields: dict[str, str], workroot: str) -> str:
    """The entry's directory inside a confined clone at its pin."""
    # Check before echo: a rejected value must never reach the log, where a newline in it would
    # smuggle workflow commands like ::error::.
    if fields.get("BAD"):
        raise EntryRejected(fields["BAD"])
    repo, sha, subdir = fields.get("REPO", ""), fields.get("SHA", ""), fields.get("SUBDIR", "")
    print(_printable(f"repo={repo} sha={sha} subdir={subdir}"))

    clone_dir = os.path.realpath(tempfile.mkdtemp(prefix="tmp.", dir=workroot))
    _checkout_pin(repo, sha, clone_dir)
    package_dir = f"{clone_dir}/{subdir}" if subdir else clone_dir
    _check_confinement(clone_dir, package_dir, subdir)
    return package_dir


def _github(repo: str) -> str:
    """The repository's github.com page, or "" for another host."""
    page = _package(repo, "")[0]
    return page if page.startswith("https://github.com/") else ""


def _print_change(entry: str, fields: dict[str, str]) -> None:
    """What the listing pinned before this PR (the merge's first parent), with a link to the difference."""
    _import_from_workspace()
    from catalog_entry_fields import source_fields
    from ruamel.yaml import YAML, YAMLError

    show = _run(["git", "show", f"HEAD^1:./{entry}"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    if show.returncode:
        print("New listing: no earlier version of this entry.")
        return
    try:
        old = source_fields(YAML(typ="safe").load(show.stdout))
    except YAMLError:
        old = {"BAD": "unparseable"}
    if old["BAD"]:
        print("::warning::The earlier version of this entry named no usable repository.")
        return
    if _package(old["REPO"], old["SUBDIR"]) != _package(fields["REPO"], fields["SUBDIR"]):
        moved = [" ".join(filter(None, (row["REPO"], row["SUBDIR"]))) for row in (old, fields)]
        print(f"::warning file={_escape_gha_property(entry)}::"
              + _escape_gha_data(_printable(f"The source changed from {moved[0]} to {moved[1]}")))
    if _package(old["REPO"], "") == _package(fields["REPO"], "") and old["SHA"] != fields["SHA"]:
        page = _github(fields["REPO"])
        between = f"{old['SHA']}...{fields['SHA']}"
        print(f"Changes since the last review: {page}/compare/{between}" if page else f"Changed: {between}")


def _print_inventory(report: dict, fields: dict[str, str]) -> None:
    """Every file the package ships and every web address it names. A script also gets a link to it at the
    pinned commit."""
    rows = report.get("files") or []
    print(f"Files ({len(rows)}):")
    for row in rows:
        marks = "".join(f", {mark}" for mark in ("script", "executable") if row[mark])
        print(_report_line(f"{row['path']} ({row['type']}, {row['size']} bytes{marks})"))
    scripts = [row["path"] for row in rows if row["script"] or row["executable"]]
    print(f"Scripts to read ({len(scripts)}):")
    page = _github(fields["REPO"]) if fields["REPO"] else ""
    for path in scripts:
        place = "/".join(filter(None, (page, "blob", fields["SHA"], fields["SUBDIR"], quote(path))))
        print(f"  {place}" if page else _report_line(path))
    named = report.get("addresses") or []
    print(f"Web addresses ({len(named)}):")
    for row in named:
        print(_report_line(f"{row['address']} ({', '.join(row['places'])})"))


def validate_agent_entry(entry: str, workroot: str) -> None:
    """Run every gate on one agent entry; raises EntryRejected on the first failure."""
    if os.path.islink(entry) or not os.path.isfile(entry):
        raise EntryRejected("catalog entry must be a regular file")
    fields = _read_fields(entry)
    bundled = Path(entry).parent / "bundled" / Path(entry).stem
    command = ["hermes", "profile", "validate", "--json"]
    # An entry that names a repo is always judged at its pin, whatever else is in this checkout.
    in_tree = not fields["REPO"] and bundled.is_dir()
    package = str(bundled) if in_tree else _clone_entry(fields, workroot)
    if not in_tree:
        _print_change(entry, fields)
    returncode, failed, report = _json_report([*command, "--catalog-entry", entry, package])
    _print_inventory(report, fields)
    for warning in report["warnings"]:
        print(f"::warning file={_escape_gha_property(entry)}::{_escape_gha_data(_printable(warning))}")
    if returncode != 0 or failed:
        names = ", ".join(str(name).replace("\n", " ") for name in failed)
        raise EntryRejected(f"hermes profile validate failed: {names}")


def validate_entry(entry: str, workroot: str, *, core_version: str,
                   fail_on_default_rebuild: bool = False,
                   base_packages: Callable[[], _Packages] | None = None,
                   warn_only_for_added: bool = False) -> str:
    """Run every gate on one entry; raises EntryRejected on the first failure.

    Returns why the capability probe was not required to pass (the entry's ``requires_hermes``
    excludes ``core_version``), or ``""`` when it was.
    """
    # A symlinked or missing entry file is not a catalog entry.
    if os.path.islink(entry) or not os.path.isfile(entry):
        raise EntryRejected("catalog entry must be a regular file")
    fields = _read_fields(entry)
    plugin_dir = _clone_entry(fields, workroot)
    repo, sha, subdir = fields["REPO"], fields["SHA"], fields["SUBDIR"]
    # Native plugin.yaml OR portable Agent Plugins v1 plugin.json (#81196; native manifest wins
    # when both exist).
    if not any(os.path.isfile(f"{plugin_dir}/{name}") for name in _MANIFESTS):
        raise EntryRejected(f"no plugin.yaml or plugin.json at subdir '{subdir}' of {repo}@{sha}")
    # Manifest schema + declared-vs-registered capability check, on this core. An entry capped
    # below it (pinned code that needs core modules this release dropped) is installed only by the
    # older Hermes it names, so its import here may fail; every check that reads files still gates.
    strict = base_packages is not None and _requires_sdk(
        Path(plugin_dir), repo, subdir, base_packages, entry=entry, warn_only_for_added=warn_only_for_added)
    skipped = core_excluded(fields["REQUIRES_HERMES"], core_version)
    if skipped:
        _validate_without_load(plugin_dir, entry)
    else:
        validate = ["hermes", "plugins", "validate", "--install-deps", "--catalog-entry", entry]
        if strict:
            validate.append("--require-sdk")
        if _run([*validate, plugin_dir], timeout=_VALIDATE_SECONDS).returncode != 0:
            raise EntryRejected("hermes plugins validate failed")
    _check_self_updater(plugin_dir, repo, sha)
    _check_attested(fields["ATTESTED"], plugin_dir, repo, sha)
    _check_payloads(plugin_dir)
    if fields.get("DEFAULT") == "true":
        platforms = list(filter(None, fields.get("PLATFORMS", "").split("\n")))
        _check_default_venv_rebuild(
            entry,
            plugin_dir,
            platforms=platforms,
            fail_on_rebuild=fail_on_default_rebuild,
        )
    return skipped


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate changed catalog entries at their pins.")
    parser.add_argument("--agents", action="store_true", help="the entries are agent-catalog ones")
    parser.add_argument(
        "--fail-on-default-rebuild",
        action="store_true",
        default=_FAIL_ON_DEFAULT_PLUGIN_REBUILD,
        help="fail the gate instead of warning when a default: true plugin triggers a PM venv rebuild",
    )
    sdk = parser.add_mutually_exclusive_group()
    sdk.add_argument(
        "--require-sdk-for-added", action="store_true",
        help="require hermes_sdk for native Python packages absent from the base catalog (HEAD^1)",
    )
    sdk.add_argument(
        "--warn-sdk-for-added", action="store_true",
        help="warn loudly instead of rejecting new native Python packages not yet on hermes_sdk "
             "(until enforcement starts on January 31, 2027)",
    )
    args = parser.parse_args(argv)
    base_packages = cache(_base_packages) if args.require_sdk_for_added or args.warn_sdk_for_added else None
    # Line-buffered so log lines interleave with the children's output in order.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(line_buffering=True, errors="surrogateescape")
    failed = False
    workroot = os.path.realpath(tempfile.mkdtemp(prefix="tmp."))
    version = "" if args.agents else core_version()
    for entry in filter(None, os.environ["CHANGED_FILES"].split("\n")):
        # A reviewer has to see an agent's whole report, so it is never folded away.
        print(f"validate {entry}" if args.agents else f"::group::validate {entry}")
        try:
            if args.agents:
                validate_agent_entry(entry, workroot)
                print(f"✅ PASS: {entry}")
                continue
            skipped = validate_entry(entry, workroot, core_version=version,
                                     fail_on_default_rebuild=args.fail_on_default_rebuild,
                                     base_packages=base_packages,
                                     warn_only_for_added=args.warn_sdk_for_added)
            if skipped:
                print(f"::notice file={_escape_gha_property(entry)}::capability probe not required on this "
                      f"core: {_escape_gha_data(skipped)}")
                print(f"✅ PASS: {entry} (capability probe not required: {skipped})")
            else:
                print(f"✅ PASS: {entry}")
        except EntryRejected as rejected:
            print(f"::error file={entry}::{_printable(rejected)}")
            failed = True
        if not args.agents:
            print("::endgroup::")
    shutil.rmtree(workroot)

    if failed:
        print("❌ FAIL: one or more catalog entries failed pinned-source validation")
        return 1
    print("✅ PASS: all changed catalog entries validated at their pinned shas")
    return 0


if __name__ == "__main__":
    sys.exit(main())
