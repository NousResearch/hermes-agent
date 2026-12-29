"""Syntax-lint and LSP-diagnostics collaborator for ``tools.builtin.files.operations``.

``Linter`` takes a ``Shell`` collaborator (no mixin inheritance); module
constants and in-process linters are pure functions importable from this module.
"""

import json
import os
import re
import shutil
import subprocess
import tomllib
from typing import TYPE_CHECKING, Callable, Optional

from agent.lsp import deferred as _lsp_deferred
from agent.lsp.check import check_edit as _lsp_check_edit
from agent.lsp.check import handles_extension as _lsp_handles_extension
from agent.lsp.check import resolve_server as _lsp_resolve_server
from agent.lsp.manager import ResolveResult, parse_trusted_workspaces
from agent.lsp.workspace import is_trusted_workspace, operator_workspace_roots
from hermes_cli._subprocess_compat import windows_hide_flags
import hermes_cli.config as _hermes_config
import hermes_constants
from terminal_backends.local import _IS_WINDOWS, _msys_to_windows_path, hermes_subprocess_env
from tools.builtin.files.models import ExecuteResult, LintResult
from utils.text import strip_ansi

if TYPE_CHECKING:
    from tools.builtin.files.operations import Shell

# Shell linters by extension (external toolchain). ``.tsx`` is deliberately absent:
# it hits the "No linter" skip and LSP covers it when enabled.
# ``{edition}`` in the .rs command is filled per-file by ``_rust_edition_flag``
# (see it for WHY): bare ``rustfmt`` defaults to edition 2015 and phantom-rejects
# 2018+ syntax (``async fn`` &c.) that the crate's real edition accepts.
LINTERS = {
    '.js': 'node --check {file} 2>&1',
    '.ts': 'npx --no-install tsc --noEmit {file} 2>&1',
    '.go': 'go vet {file} 2>&1',
    '.rs': 'rustfmt --check{edition} {file} 2>&1',
}

# Node linters Hermes runs on the host (local backend) under its PM-managed Node,
# never the user's: the terminal PATH puts the user's dirs first, and ``npx tsc``
# re-execs ``env node`` through that PATH. ``--no-install``: with no ``tsc``
# available locally the lint is skipped; a write never fetches a package.
_MANAGED_NODE_LINTERS = {'.js': ('node', '--check'), '.ts': ('npx', '--no-install', 'tsc', '--noEmit')}

# Per-file shell linters that flood phantom errors on real projects (single-file
# ``tsc`` ignores tsconfig, ``go vet`` fails outside a module, ``rustfmt --check``
# is style-only): skipped when a language server will check the file instead
# (``agent.lsp.check.resolve_server``). node --check is file-local and correct so always runs.
_SHELL_LINTER_LSP_REDUNDANT = frozenset({'.ts', '.go', '.rs'})

# Shell linters that resolve the toolchain from the checkout they run in: ``npx tsc`` runs the
# repo's ``node_modules/.bin/tsc`` and rustup honours its ``rust-toolchain.toml``.  Skipped on a local backend in an untrusted workspace.
_SHELL_LINTER_RUNS_PROJECT_TOOLCHAIN = frozenset({'.ts', '.rs'})

# Output substrings (case-insensitive) meaning the linter binary exists but could
# not run → ``skipped`` so the write isn't flagged and the LSP tier still runs.
_LINTER_UNUSABLE_PATTERNS = {
    'npx': (
        'this is not the tsc command you are looking for',  # tsc not installed locally
        'could not determine executable to run',
        'not found in npm registry',
        'npx canceled due to missing packages',  # npx --no-install when tsc is not installed locally
    ),
    'rustfmt': (
        'no input filename given',  # outside a Cargo project
        'error: not a workspace',
    ),
    'go': (
        'cannot find package',  # outside a module / GOPATH
        'go: cannot find main module',
    ),
}


# ``npx --no-install`` with no local ``tsc`` and the registry unreachable.  A whole npm error line
# only: a tsc diagnostic may quote these codes, or the line itself, mid-line.
_NPM_OFFLINE = re.compile(r'^npm (?:error|err!) code (?:enotcached|enotfound|eai_again)\s*$', re.MULTILINE)


def _file_operand(path: str) -> str:
    """``path`` as a command argument that is read as a file: a relative name starting with ``-`` or
    ``@`` gets a ``./`` prefix.  The linters and ``cat`` otherwise take it for an option or (``tsc``)
    a response file, and ``tsc`` has no ``--`` separator to say otherwise."""
    return f"./{path}" if path.startswith(("-", "@")) else path


def _read_toml(path: str) -> dict:
    """Parse ``path`` as TOML; ``{}`` on any read/parse failure (edition stays unknown)."""
    try:
        with open(path, 'rb') as f:
            return tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError):
        return {}


def _cargo_edition(cargo_toml: str) -> str | None:
    """``package.edition`` from ``cargo_toml``, resolving ``workspace = true`` to
    the workspace-root manifest's ``workspace.package.edition``. None if unset or
    unreadable (callers add no ``--edition``)."""
    edition = _read_toml(cargo_toml).get('package', {}).get('edition')
    if isinstance(edition, str):
        return edition
    if not (isinstance(edition, dict) and edition.get('workspace') is True):
        return None
    # edition.workspace = true: the value lives in the workspace-root manifest,
    # the nearest up-tree Cargo.toml carrying a [workspace] table.
    d = os.path.dirname(os.path.dirname(os.path.abspath(cargo_toml)))
    while True:
        data = _read_toml(os.path.join(d, 'Cargo.toml'))
        if 'workspace' in data:
            ws = data['workspace'].get('package', {}).get('edition')
            return ws if isinstance(ws, str) else None
        parent = os.path.dirname(d)
        if parent == d:
            return None
        d = parent


def _rust_edition_flag(path: str) -> str:
    """The `` --edition <X>`` rustfmt needs to parse ``path``, or ``''`` to add none.

    rustfmt resolves edition as: ``--edition`` > an ``edition`` in an up-tree
    ``rustfmt.toml`` > its own default of 2015 — it never reads ``Cargo.toml``.
    So a crate whose code is 2018+ (``async fn`` &c.) is parse-rejected under the
    2015 default unless we pass the edition. We read the crate's real edition from
    the nearest ``Cargo.toml`` and pass it, except when an ``rustfmt.toml`` already
    sets one (rustfmt honors that; overriding it would be wrong). No edition found
    anywhere: add nothing, keeping rustfmt's prior behavior.
    """
    d = os.path.dirname(os.path.abspath(path))
    cargo_toml: str | None = None
    while True:
        for cfg in ('rustfmt.toml', '.rustfmt.toml'):
            p = os.path.join(d, cfg)
            if os.path.isfile(p) and 'edition' in _read_toml(p):
                return ''  # rustfmt reads this itself; don't override
        if cargo_toml is None and os.path.isfile(os.path.join(d, 'Cargo.toml')):
            cargo_toml = os.path.join(d, 'Cargo.toml')
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    edition = _cargo_edition(cargo_toml) if cargo_toml else None
    return f' --edition {edition}' if edition else ''


def _looks_like_linter_unusable(base_cmd: str, output: str) -> bool:
    """True iff ``output`` from ``base_cmd`` (first word of the linter cmd) says the tool itself couldn't run."""
    patterns = _LINTER_UNUSABLE_PATTERNS.get(base_cmd)
    if not patterns:
        return False
    lower = strip_ansi(output).lower()
    return any(p in lower for p in patterns) or (base_cmd == 'npx' and _NPM_OFFLINE.search(lower) is not None)


def _lint_json_inproc(content: str) -> tuple[bool, str]:
    """In-process JSON syntax check. Returns (ok, error_message)."""
    try:
        json.loads(content)
        return True, ""
    except json.JSONDecodeError as e:
        return False, f"JSONDecodeError: {e.msg} (line {e.lineno}, column {e.colno})"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def _lint_yaml_inproc(content: str) -> tuple[bool, str]:
    """In-process YAML syntax check; ``__SKIP__`` when ruamel.yaml is missing. Syntax-only
    (``YAML.parse``), NOT ``safe_load``: loading rejects valid multi-doc streams and
    app tags (``!Sub``, ``!vault``), and this is a fail-closed WRITE gate."""
    try:
        from ruamel.yaml import YAML
        from ruamel.yaml.error import YAMLError
    except ImportError:
        return True, "__SKIP__"
    try:
        for _event in YAML(typ="safe").parse(content):
            pass
        return True, ""
    except YAMLError as e:
        return False, f"YAMLError: {e}"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def _lint_toml_inproc(content: str) -> tuple[bool, str]:
    """In-process TOML syntax check (stdlib tomllib)."""
    try:
        tomllib.loads(content)
        return True, ""
    except Exception as e:  # TOMLDecodeError is a ValueError subclass
        return False, f"{type(e).__name__}: {e}"


def _lint_python_inproc(content: str) -> tuple[bool, str]:
    """Compile without executing: parsing alone misses errors such as break outside a loop.

    Check the original bytes so Python honors the file's encoding declaration.
    """
    try:
        compile(content.encode("utf-8", "surrogateescape"), "<edit>", "exec", dont_inherit=True)
        return True, ""
    except SyntaxError as e:
        loc = f" (line {e.lineno}, column {e.offset})" if e.lineno else ""
        return False, f"{type(e).__name__}: {e.msg}{loc}"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


# In-process linters, preferred over shell linters (no subprocess). Each returns
# (ok, error); error ``"__SKIP__"`` = unavailable dependency, counts as "no linter".
LINTERS_INPROC: dict[str, Callable[[str], tuple[bool, str]]] = {
    '.py': _lint_python_inproc,
    '.json': _lint_json_inproc,
    '.yaml': _lint_yaml_inproc,
    '.yml': _lint_yaml_inproc,
    '.toml': _lint_toml_inproc,
}

# Extensions where write_file REFUSES on a parse failure. ``.py`` is excluded on
# purpose: test fixtures use ``*.py`` paths as a stand-in for arbitrary text, so
# Python keeps the non-blocking lint-delta report.
_FAIL_CLOSED_INPROC_EXTS = frozenset({'.json', '.yaml', '.yml', '.toml'})


class Linter:
    """Post-write syntax lint and LSP diagnostics collaborator backed by a ``Shell``."""

    def __init__(self, shell: "Shell") -> None:
        self.shell = shell

    def check(self, path: str, content: Optional[str] = None, lsp: Optional[ResolveResult] = None) -> LintResult:
        """Syntax-check ``path`` using in-process linters first, then the shell table.  ``lsp`` = the
        write's ``lsp_route`` answer (None: ask when it is needed)."""
        ext = os.path.splitext(path)[1].lower()
        inproc = LINTERS_INPROC.get(ext)
        if inproc is not None:
            if content is None:
                read_result = self.shell.run(f"cat {self.shell.quote(_file_operand(path))} 2>/dev/null")
                if read_result.exit_code != 0:
                    return LintResult(skipped=True, message=f"Failed to read {path} for lint")
                content = read_result.stdout or ""
            ok, err = inproc(content)
            if err == "__SKIP__":
                return LintResult(skipped=True, message=f"No linter available for {ext} (missing dependency)")
            return LintResult(success=ok, output="" if ok else err)
        if ext not in LINTERS:
            return LintResult(skipped=True, message=f"No linter for {ext} files")
        # Single-file tsc can't read tsconfig.json and floods phantom TS2307/TS2339
        # errors the delta filter misreports as "pre-existing"; let the LSP tier speak.
        if ext == '.ts' and self._has_ancestor_tsconfig(path):
            return LintResult(skipped=True, message=(
                "Project tsconfig.json detected — per-file tsc skipped "
                "(single-file tsc can't resolve project aliases/globals; "
                "use the LSP tier or `tsc -p tsconfig.json` for real "
                "diagnostics)."
            ))
        if ext in _SHELL_LINTER_LSP_REDUNDANT and (lsp.runnable if lsp is not None else self._lsp_will_handle(path)):
            return LintResult(skipped=True, message=f"LSP server handles {ext} — shell linter skipped")
        if ext in _SHELL_LINTER_RUNS_PROJECT_TOOLCHAIN and self._local_workspace_untrusted():
            return LintResult(skipped=True, message=(
                f"{LINTERS[ext].split()[0]} skipped: untrusted workspace (add it to lsp.trusted_workspaces to lint {ext} here)"))
        if ext in _MANAGED_NODE_LINTERS and self._lsp_local_only():
            base_cmd = _MANAGED_NODE_LINTERS[ext][0]
            result = self._run_managed_node_linter(ext, path)
            if result is None:
                return LintResult(skipped=True, message=f"{base_cmd} not available (Hermes-managed Node not installed)")
        else:
            linter_cmd = LINTERS[ext]
            base_cmd = linter_cmd.split()[0]
            if not self.shell.has_command(base_cmd):
                return LintResult(skipped=True, message=f"{base_cmd} not available")
            # Native Windows binaries need C:/... not MSYS /c/... (→ phantom ENOENT).
            # {edition} (only the .rs command has it) carries the crate's edition
            # so rustfmt doesn't parse under its 2015 default; see _rust_edition_flag.
            cmd = linter_cmd.replace("{file}", self.shell.quote_native(_file_operand(path)))
            if "{edition}" in cmd:
                cmd = cmd.replace("{edition}", _rust_edition_flag(path))
            result = self.shell.run(cmd, timeout=30)
        if result.exit_code != 0 and _looks_like_linter_unusable(base_cmd, result.stdout):
            cleaned = strip_ansi(result.stdout).strip()
            # Collapse to one line — the npx banner is multi-line ASCII art.
            first_line = next((ln.strip() for ln in cleaned.splitlines() if ln.strip()), cleaned[:120])
            return LintResult(skipped=True, message=f"{base_cmd} not usable: {first_line[:200]}")
        return LintResult(success=result.exit_code == 0, output=result.stdout.strip())

    def _run_managed_node_linter(self, ext: str, path: str) -> Optional[ExecuteResult]:
        """Run the ``ext`` Node linter on the host under PM's Node; None when PM has none."""

        tool, *args = _MANAGED_NODE_LINTERS[ext]
        executable = shutil.which(tool, path=hermes_constants.with_hermes_node_path({"PATH": ""})["PATH"])
        if executable is None:
            return None
        cwd = self.shell.cwd
        if _IS_WINDOWS:
            path, cwd = _msys_to_windows_path(path), cwd and _msys_to_windows_path(cwd)
        try:
            proc = subprocess.run(
                [executable, *args, _file_operand(path)], cwd=cwd or None, env=hermes_constants.with_hermes_node_path(hermes_subprocess_env()),
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", timeout=30, creationflags=windows_hide_flags(), check=False)
        except subprocess.TimeoutExpired:
            return ExecuteResult(stdout=f"{tool} timed out after 30s", exit_code=124)
        return ExecuteResult(stdout=proc.stdout or "", exit_code=proc.returncode)

    def delta(self, path: str, pre_content: Optional[str],
              post_content: Optional[str] = None, lsp: Optional[ResolveResult] = None) -> LintResult:
        """Post-write lint; when it fails and ``pre_content`` is known, report only
        errors this edit introduced (pre-existing lines filtered out). Semantic
        (LSP) diagnostics are a separate channel — see ``lsp_diagnostics``.
        Only the in-process linters lint ``pre_content``: a shell linter reads the file on disk, which
        already holds the edit, so its errors are reported as they are."""
        post = self.check(path, content=post_content, lsp=lsp)
        if post.success or post.skipped or pre_content is None:
            return post
        if os.path.splitext(path)[1].lower() not in LINTERS_INPROC:
            return post
        pre = self.check(path, content=pre_content)
        if pre.success or pre.skipped or not pre.output:
            return post  # pre-write was clean (or unlintable): all post errors are new
        # Single-error parsers stop at the first error, so if every post error already
        # existed we can't prove the edit is clean — say nothing new was introduced.
        pre_lines = {ln.strip() for ln in pre.output.splitlines() if ln.strip()}
        post_lines = [ln for ln in post.output.splitlines() if ln.strip() and ln.strip() not in pre_lines]
        if not post_lines:
            return LintResult(success=False, output=post.output, message=(
                "Pre-existing lint errors — this edit didn't introduce new ones but the file is still broken."))
        return LintResult(success=False, output=(
            "New lint errors introduced by this edit "
            "(pre-existing errors filtered out):\n" + "\n".join(post_lines)
        ))

    def _lsp_local_only(self) -> bool:
        """True iff the backend's files are the host's (``uses_host_filesystem``). LSP servers run on
        the host and can't see files inside Docker/Modal/SSH/Daytona or a confining local sandbox."""
        return self.shell.host_fs

    def _local_workspace_untrusted(self) -> bool:
        """True iff on a local backend the linter's cwd lies outside every trusted workspace
        (``workspace.is_trusted_workspace``): ``npx`` and rustup resolve the toolchain from there, not
        from the linted file's directory.  Sandboxed backends answer False: their toolchain is not the host's."""
        if not self._lsp_local_only():
            return False
        lsp_cfg = _hermes_config.load_config_readonly().get("lsp")
        trusted = parse_trusted_workspaces(lsp_cfg.get("trusted_workspaces") if isinstance(lsp_cfg, dict) else None)
        return not is_trusted_workspace(self.shell.cwd, trusted, operator_workspace_roots())

    def handles_extension(self, ext: str) -> bool:
        """True iff a language server claims ``ext``: decides whether pre-write content is worth capturing."""
        return _lsp_handles_extension(ext, local=self._lsp_local_only())

    def _has_ancestor_tsconfig(self, path: str) -> bool:
        """True iff a tsconfig.json exists in ``path``'s directory or any ancestor.
        Host-side walk, local backend only: on a remote backend this answers False so
        the shell linter still runs — never suppress lint on a probe that couldn't answer."""
        if not self._lsp_local_only():
            return False
        try:
            d = os.path.dirname(os.path.abspath(path))
            while not os.path.isfile(os.path.join(d, "tsconfig.json")):
                parent = os.path.dirname(d)
                if parent == d:
                    return False
                d = parent
            return True
        except OSError:
            return False

    def _lsp_will_handle(self, path: str) -> bool:
        """True iff a language server will check ``path`` (a runnable binary included), asked for the
        extensions ``lsp_route`` covers; False sends the file to the shell linter."""
        route = self.lsp_route(path)
        return route is not None and route.runnable

    def lsp_route(self, path: str) -> Optional[ResolveResult]:
        """Which language server would check ``path`` now, for the extensions whose shell lint depends
        on it.  ``write_file`` asks once and hands the answer for this same path to ``delta`` and
        ``lsp_diagnostics``, so the lint skip and the check agree.  None for every other extension (the
        check asks for itself after the lint) and on a backend whose files the host-side servers cannot see."""
        if os.path.splitext(path)[1].lower() not in _SHELL_LINTER_LSP_REDUNDANT or not self._lsp_local_only():
            return None
        return _lsp_resolve_server(path)

    def record_write(self, path: str, content: str) -> None:
        """Note every successful host-side file-tool write, lint verdict or not: a queued late LSP
        verdict about the file is dropped only once it changes outside the file tools
        (``agent.lsp.deferred.pop_notes``)."""
        if self._lsp_local_only():
            _lsp_deferred.record_write(os.path.abspath(path), content)

    def lsp_diagnostics(self, path: str, *, pre_content: Optional[str] = None,
                        post_content: Optional[str] = None, started: Optional[float] = None,
                        resolved: Optional[ResolveResult] = None) -> str:
        """Formatted LSP diagnostics this edit introduced (``agent.lsp.check.check_edit``); "" on a
        backend whose files the host-side servers cannot see."""
        if not self._lsp_local_only():
            return ""
        return _lsp_check_edit(path, pre_content=pre_content, post_content=post_content, started=started,
                               resolved=resolved)
