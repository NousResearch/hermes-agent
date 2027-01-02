#!/usr/bin/env python3
"""Fail when a user ``config.yaml`` is read by anything but the config backend.

Every read of ``<hermes home>/config.yaml`` must go through ``hermes_cli.config_backend``
(``get_config_backend()`` / the path helpers there) so a non-file backend (design §4.1, D10) sees
every reader. A direct ``open`` / ``read_text`` / ``yaml.safe_load`` / ``fast_safe_load`` /
``load_yaml_file_readonly`` / ``stat`` of a config path silently keeps reading the local file —
the reader twin of the #92554 writer class, which regrew each time a new caller picked the raw
primitive again.

Flags, in the scanned trees:

* ``open(p)``, ``p.open()``, ``p.read_text()``, ``p.read_bytes()``, ``p.stat()``,
  ``p.exists()``, ``p.is_file()``, ``os.stat(p)``, ``os.path.exists(p)``, ``os.path.isfile(p)``,
  ``os.path.getmtime(p)``, ``os.path.getsize(p)``, ``load_yaml_file_readonly(p)``,
  ``fast_safe_load(p)``, ``yaml.load(p)`` / ``safe_load`` / ``full_load`` / ``unsafe_load`` /
  ``compose`` (and their ``*_all`` forms) and any ``*_load_yaml*`` / ``*_read_yaml*`` helper
  call, where ``p`` is a config path: an expression naming ``config.yaml``,
  any ``*config_path()`` call (``get_config_path()``, ``_active_config_path()``), or a local name / parameter bound to one
  (``cfg_path = home / "config.yaml"`` then ``open(cfg_path)``);
* ``atomic_roundtrip_yaml_update`` / ``atomic_roundtrip_yaml_save`` / ``atomic_write_text`` of a
  config path (the bypass writers; route them through ``write_config_document`` /
  ``write_config_key``).

Existence checks count: for a backend whose user layer is not a local file, "no local
config.yaml" must never mean "use defaults" (design §4.2) — ``config_exists()`` asks the backend.

Suppress a true false positive with ``# config-reader: ok — <why>`` on the call's line; a
marker without a reason after the dash does not suppress.

Usage: python3 scripts/check_config_yaml_readers.py [paths...]
"""
from __future__ import annotations

import ast
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
from hermes_agent.compat.paths import current_path, original_path
DEFAULT_TREES = (
    "hermes_cli", "agent", "gateway", "tui_gateway", "cron", "awareness", "plugins", "tools", "browser", "speech", "approval", "bots", "terminal_backends", "acp_adapter", "pm",
    "cli.py", "utils", "hermes_constants.py", "hermes_logging.py", "hermes_time.py", "run_agent.py",
    "model_tools.py", "batch_runner.py")
# The backend module itself, and the on-disk primitives it wraps.
ALLOWED_FILES = {ROOT / current_path("hermes_cli/config_backend.py"), ROOT / current_path("utils/files.py")}
# Modules whose ``config_path`` / ``path`` names are their OWN config file, never a hermes
# config.yaml (the name heuristic would flag every line of them).
FOREIGN_CONFIG_FILES = {
    "plugins/memory/openviking": "OpenViking's own ovcli config",
    "agent/proxy_sources/iron_proxy.py": "iron-proxy's proxy.yaml",
}
SUPPRESS = "# config-reader: ok"
# The escape must carry its reason: ``# config-reader: ok — <why>`` (``-`` / ``--`` accepted).
SUPPRESS_RE = re.compile(r"# config-reader: ok\s*(?:—|--?)\s*\S")

# An expression that evaluates to a user config.yaml path.
CONFIG_PATH_EXPR_RE = re.compile(r"""["']config\.yaml["']|\w*config_path\(\)""")
# Parameters that conventionally carry the user config path.
CONFIG_PARAM_NAMES = {"config_path", "cfg_path", "config_yaml_path"}
# Any match requires at least one of these substrings in the source text.
_PREFILTER_NEEDLES = ("config.yaml", "config_path", "cfg_path", "config_yaml_path")
PATH_METHOD_READS = {"open", "read_text", "read_bytes", "stat", "exists", "is_file"}
FUNC_READS = {
    "exists", "isfile", "open", "getmtime", "getsize", "stat", "load_yaml_file_readonly", "fast_safe_load",
    # Every PyYAML entry point that parses a stream, not just safe_load.
    "safe_load", "safe_load_all", "full_load", "full_load_all", "unsafe_load", "unsafe_load_all",
    "load_all", "compose", "compose_all",
    # Byte reads and file copies of the user layer (pm snapshots/digests, shutil.copy*).
    "read_bytes_or_none", "file_digest", "copy", "copy2", "copyfile"}
PATH_KEYWORDS = {"file", "path", "filename", "stream", "src", "fp"}
BYPASS_WRITERS = {"atomic_roundtrip_yaml_update", "atomic_roundtrip_yaml_save", "atomic_write_text"}
YAML_HELPER_RE = re.compile(r"(load|read)_yaml|yaml_(load|read)")


def _func_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    return None


_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
# Each binds its own names: a comprehension's target never leaks into the enclosing function.
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef, *_COMPREHENSIONS)


def _scope_nodes(scope: ast.AST):
    """Nodes of *scope* without descending into nested function/class/comprehension scopes."""
    stack = list(ast.iter_child_nodes(scope))
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, _SCOPES):
            stack.extend(ast.iter_child_nodes(node))


class _Scanner:
    def __init__(self, path: Path, *, src: str | None = None, tree: ast.Module | None = None):
        self.path = path
        self.src = path.read_text(encoding="utf-8-sig") if src is None else src
        self._tree = tree
        self.lines = re.split(r"\r\n|\r|\n", self.src)  # the tokenizer's line breaks, not splitlines()'s
        self._blines: dict[int, bytes] = {}
        # Prefix counts of lines that can match CONFIG_PATH_EXPR_RE or any prefilter needle,
        # for O(1) span checks (skips entire functions that have no inherited config names and
        # mention no config needle). Normalizing non-ASCII lines via NFKD keeps the prefilter
        # active and conservative under PEP 3131 NFKC identifier normalization.
        expr_prefix = [0]
        any_prefix = [0]
        expr_acc = 0
        any_acc = 0
        for ln in self.lines:
            ln_norm = ln if ln.isascii() else unicodedata.normalize("NFKD", ln)
            if "config.yaml" in ln_norm or "config_path(" in ln_norm:
                expr_acc += 1
                any_acc += 1
            elif any(n in ln_norm for n in _PREFILTER_NEEDLES):
                any_acc += 1
            expr_prefix.append(expr_acc)
            any_prefix.append(any_acc)
        self._expr_prefix = expr_prefix
        self._any_prefix = any_prefix
        self.rel = path.relative_to(ROOT).as_posix()
        self.problems: list[str] = []

    def _bline(self, idx: int) -> bytes:
        b = self._blines.get(idx)
        if b is None:
            b = self.lines[idx].encode("utf-8")
            self._blines[idx] = b
        return b

    def _span_may_match_expr(self, node: ast.AST) -> bool:
        start, end = getattr(node, "lineno", None), getattr(node, "end_lineno", None)
        if start is None or end is None:
            return False
        return self._expr_prefix[end] > self._expr_prefix[start - 1]

    def _span_has_any_needle(self, node: ast.AST) -> bool:
        start, end = getattr(node, "lineno", None), getattr(node, "end_lineno", None)
        if start is None or end is None:
            return True
        # A def/class line comes after its decorators, which the scope's walk also visits.
        start = min([start, *(d.lineno for d in getattr(node, "decorator_list", ()))])
        return self._any_prefix[end] > self._any_prefix[start - 1]

    def seg(self, node: ast.AST) -> str:
        # ast.get_source_segment re-splits the whole file per call (quadratic on config.py).
        start, end = getattr(node, "lineno", None), getattr(node, "end_lineno", None)
        if start is None or end is None:
            return ""
        # col offsets are UTF-8 byte offsets.
        c0, c1 = node.col_offset, node.end_col_offset
        if start == end:
            return self._bline(start - 1)[c0:c1].decode("utf-8", "replace")
        mid = [self._bline(i) for i in range(start, end - 1)]
        return b"\n".join([self._bline(start - 1)[c0:], *mid, self._bline(end - 1)[:c1]]).decode("utf-8", "replace")

    def is_config_path(self, node: ast.AST, names: set[str]) -> bool:
        if names:
            if isinstance(node, (ast.Name, ast.Attribute)) and self.seg(node) in names:
                return True
            if isinstance(node, ast.Call) and _func_name(node.func) in {"Path", "str", "expanduser", "resolve"}:
                inner = node.args[0] if node.args else (node.func.value if isinstance(node.func, ast.Attribute) else None)
                if inner is not None and self.is_config_path(inner, names):
                    return True
            if isinstance(node, ast.BoolOp):
                return any(self.is_config_path(v, names) for v in node.values)
        if not self._span_may_match_expr(node):
            return False
        return bool(CONFIG_PATH_EXPR_RE.search(self.seg(node)))

    def config_names(self, scope: ast.AST, inherited: set[str], scope_nodes: list[ast.AST] | None = None) -> set[str]:
        names = set(inherited)
        if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for a in (*scope.args.posonlyargs, *scope.args.args, *scope.args.kwonlyargs):
                if a.arg in CONFIG_PARAM_NAMES:
                    names.add(a.arg)
        nodes = scope_nodes if scope_nodes is not None else list(_scope_nodes(scope))
        # Until no new name binds, so alias chains (`a = home / "config.yaml"; b = a; c = b`) of any length bind.
        while True:
            before = len(names)
            for node in nodes:
                if isinstance(node, ast.Assign):
                    pairs = [(t, node.value) for t in node.targets]
                elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value is not None:
                    pairs = [(node.target, node.value)]
                elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
                    # `for p in (home / "config.yaml", ...)` binds p to each element.
                    elts = node.iter.elts if isinstance(node.iter, (ast.Tuple, ast.List, ast.Set)) else [node.iter]
                    pairs = [(node.target, e) for e in elts]
                else:
                    continue
                for target, value in pairs:
                    self._bind(target, value, names)
            if len(names) == before:
                return names

    def class_attrs(self, cls: ast.ClassDef, inherited: set[str]) -> set[str]:
        """``self.<attr>`` bound to a config path in any method: every method of the class sees it."""
        methods = (n for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)))
        return {name for m in methods for name in self.config_names(m, inherited) if name.startswith("self.")}

    def _bind(self, target: ast.AST, value: ast.AST, names: set[str]) -> None:
        """Add *target* (a name, ``self.attr``, or an unpacked tuple element) when *value* is a config path."""
        if isinstance(target, (ast.Tuple, ast.List)):
            if isinstance(value, (ast.Tuple, ast.List)) and len(value.elts) == len(target.elts):
                for t, v in zip(target.elts, value.elts):
                    self._bind(t, v, names)
            return
        if isinstance(target, (ast.Name, ast.Attribute)) and self.is_config_path(value, names):
            names.add(self.seg(target))

    def flag(self, node: ast.Call, why: str) -> None:
        line = self.lines[node.lineno - 1]
        if SUPPRESS_RE.search(line):
            return
        if SUPPRESS in line:
            why = f"{why}; the escape needs a reason (`{SUPPRESS} — <why>`)"
        self.problems.append(f"{self.rel}:{node.lineno}: {why} — go through hermes_cli.config_backend")

    def check_call(self, node: ast.Call, names: set[str]) -> None:
        name = _func_name(node.func)
        if name is None:
            return
        receiver = node.func.value if isinstance(node.func, ast.Attribute) else None
        # The path is the first positional argument, or a path-bearing keyword (`open(file=p)`).
        first = node.args[0] if node.args else next(
            (k.value for k in node.keywords if k.arg in PATH_KEYWORDS), None)
        if name in BYPASS_WRITERS and first is not None and self.is_config_path(first, names):
            self.flag(node, f"bypass write of a config path ({self.seg(first)})")
            return
        if name in PATH_METHOD_READS and receiver is not None and self.is_config_path(receiver, names):
            self.flag(node, f"direct {name}() of a config path ({self.seg(receiver)})")
            return
        # Unbound form: ``Path.read_text(p)`` / ``Path.exists(p)``.
        if (name in PATH_METHOD_READS and isinstance(receiver, ast.Name) and receiver.id == "Path"
                and first is not None and self.is_config_path(first, names)):
            self.flag(node, f"direct Path.{name}() of a config path ({self.seg(first)})")
            return
        is_reader = name in FUNC_READS or YAML_HELPER_RE.search(name) is not None
        if name == "load" and receiver is not None and "yaml" in self.seg(receiver).lower():
            is_reader = True
        # `p.open()` is a Path method (handled above); `io.open(p)` / `builtins.open(p)` are the builtin.
        qualified_builtin = isinstance(receiver, ast.Name) and receiver.id in {"io", "builtins", "os"}
        if (is_reader and first is not None and (receiver is None or name != "open" or qualified_builtin)
                and self.is_config_path(first, names)):
            self.flag(node, f"direct {name}() of a config path ({self.seg(first)[:60]})")

    def scan(self) -> list[str]:
        if self._tree is not None:
            tree = self._tree
        else:
            try:
                tree = ast.parse(self.src)
            except SyntaxError:
                return []

        def walk(scope: ast.AST, inherited: set[str]) -> None:
            if not inherited and not isinstance(scope, ast.Module) and not self._span_has_any_needle(scope):
                return
            nodes = list(_scope_nodes(scope))
            names = self.config_names(scope, inherited, nodes)
            if isinstance(scope, ast.ClassDef):
                names |= self.class_attrs(scope, names)
            for node in nodes:
                if isinstance(node, ast.Call):
                    self.check_call(node, names)
                if isinstance(node, _SCOPES):
                    walk(node, names)

        walk(tree, set())
        return self.problems


def _has_config_needle(src: str) -> bool:
    haystack = src if src.isascii() else unicodedata.normalize("NFKD", src)
    return any(needle in haystack for needle in _PREFILTER_NEEDLES)


def scan_file(path: Path, *, src: str | None = None, tree: ast.Module | None = None) -> list[str]:
    if src is None:
        src = path.read_text(encoding="utf-8-sig")
    if not _has_config_needle(src):
        return []
    return _Scanner(path, src=src, tree=tree).scan()


def run_check(
    argv: list[str] | None = None,
    *,
    read_text=None,
    parse_ast=None,
) -> tuple[int, str]:
    targets = [ROOT / a for a in (argv or [])] or [ROOT / current_path(t) for t in DEFAULT_TREES]
    files: list[Path] = []
    for t in targets:
        if t.is_dir():
            files.extend(p for p in t.rglob("*.py") if "node_modules" not in p.parts and "tests" not in p.parts)
        elif t.suffix == ".py" and t.exists():
            files.append(t)
        elif not t.exists():
            return 2, f"{t} does not exist: a scan target that moved would be skipped in silence"
    problems: list[str] = []
    for f in sorted(set(files)):
        resolved = f.resolve()
        if resolved in ALLOWED_FILES:
            continue
        rel = resolved.relative_to(ROOT).as_posix() if resolved.is_relative_to(ROOT) else ""
        original = original_path(rel)
        if any(original == p or original.startswith(p + "/") for p in FOREIGN_CONFIG_FILES):
            continue
        src = read_text(f) if read_text is not None else f.read_text(encoding="utf-8-sig")
        if not _has_config_needle(src):
            continue
        tree = parse_ast(f) if parse_ast is not None else None
        problems.extend(_Scanner(f, src=src, tree=tree).scan())
    if problems:
        lines = ["config.yaml must only be read through hermes_cli.config_backend:", *(f"  {p}" for p in problems)]
        return 1, "\n".join(lines)
    return 0, f"check_config_yaml_readers: OK ({len(files)} files)"


def main(argv: list[str]) -> int:
    rc, output = run_check(argv)
    print(output, file=sys.stderr if rc != 0 else sys.stdout)
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
