"""Module renames recorded by a move commit: the paths ``git mv`` changed, as dotted module names."""
from __future__ import annotations

import ast
import functools
import re
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath


def current_name(name: str, renames: dict[str, str]) -> str | None:
    """The new name for ``name`` by its longest dotted prefix that is a key of ``renames``."""
    parts = name.split(".")
    for size in range(len(parts), 0, -1):
        old = ".".join(parts[:size])
        if old in renames:
            return renames[old] + name[len(old):]
    return None


def emptied_folders(tree: Iterable[str], paths: Iterable[tuple[str, str]]) -> frozenset[str]:
    """Folders the move took away: those above a moved file whose every tracked file moved.

    ``tree`` is every tracked path before the move. A folder that keeps one file stayed, however many left it.
    """
    moved = {old for old, _ in paths}
    kept = {str(parent) for path in tree if path not in moved for parent in PurePosixPath(path).parents}
    above = {str(parent) for old in moved for parent in PurePosixPath(old).parents}
    return frozenset(above - kept - {"."})


@dataclass(frozen=True)
class MovedPaths:
    """What a move took away, as path text: the files it renamed and the folders it emptied."""
    paths: tuple[tuple[str, str], ...]
    emptied: frozenset[str]

    @functools.cached_property
    def path_pattern(self) -> re.Pattern | None:
        """Path-shaped text that starts with the top-level name of a moved path; ``find_path`` checks it."""
        tops = sorted({PurePosixPath(old).parts[0] for old, _ in self.paths}, key=len, reverse=True)
        return re.compile(r"(?<![\w/.-])((?:" + "|".join(map(re.escape, tops)) + r")(?:/[\w.-]+)*/?)") if tops else None

    @functools.cached_property
    def old_tree(self) -> frozenset[str]:
        """Every old file path this move renamed and every folder it emptied."""
        return frozenset(old for old, _ in self.paths) | self.emptied

    def find_path(self, text: str) -> tuple[str, str] | None:
        """(old, new) for the first moved file or folder ``text`` names: a top-level file, a folder followed by a file
        or folder that moved with it (``tools/registry.py``, ``tools/environments/``; never ``tools/list``), or the
        whole string being a moved folder (``"tools/"``)."""
        if self.path_pattern is None:
            return None
        if text.endswith("/") and text[:-1] in self.old_tree and "/" not in text[:-1]:
            return text, self.new_path.get(text, "")
        for match in self.path_pattern.finditer(text):
            parts = match.group(1).rstrip("/").split("/")
            for size in range(len(parts), 0, -1):
                old = "/".join(parts[:size])
                if old in self.old_tree and (size > 1 or old.endswith(".py")):
                    folder = not old.endswith(".py")
                    return old + "/" * folder, self.new_path.get(old + "/" * folder, "")
        return None

    @functools.cached_property
    def new_path(self) -> dict[str, str]:
        return dict(self.old_paths())

    @functools.cached_property
    def folders(self) -> frozenset[str]:
        """The name of the outermost file or folder each moved path lost: ``tools`` for a package that moved whole,
        ``model_tools.py`` for a root file, ``blueprints.py`` for a file that left a folder that stays."""
        out = set()
        for old, _ in self.paths:
            parts = PurePosixPath(old).parts
            out.add(next(parts[size - 1] for size in range(1, len(parts) + 1)
                         if "/".join(parts[:size]) in self.old_tree))
        return frozenset(out)

    @functools.cached_property
    def departed_files(self) -> frozenset[str]:
        """Names of the files that left a folder that stays. The folder's own name names nothing that moved, so a
        path join that ends in one of these is the only trace of the old place, whatever holds the folder."""
        return frozenset(PurePosixPath(old).name for old, _ in self.paths
                         if PurePosixPath(old).parent != PurePosixPath(".")
                         and str(PurePosixPath(old).parent) not in self.emptied)

    def old_paths(self) -> list[tuple[str, str]]:
        """Old -> new path text a by-path literal can carry: each moved file and each moved directory."""
        pairs = {old: new for old, new in self.paths if old.endswith(".py")}
        for old, new in self.paths:
            old_dir, new_dir = str(PurePosixPath(old).parent), str(PurePosixPath(new).parent)
            if old_dir in self.emptied and old_dir != new_dir:
                pairs[old_dir + "/"] = new_dir + "/"
        return sorted(pairs.items(), key=lambda item: -len(item[0]))


def renamed_paths(repo: Path, commit: str) -> list[tuple[str, str]]:
    """Old -> new paths of every file ``commit`` renamed, ``__init__.py`` files paired by their directory.

    Git pairs renames by content, so two empty or identical ``__init__.py`` files can be paired across
    packages, and git never pairs empty files at all. Each one is paired through the move of its
    directory's other files instead; git's own pair is kept only when that directory has no other file.
    """
    status = git(repo, "diff", "-M", "--name-status", f"{commit}^", commit)
    moved, inits, deleted, added = [], [], [], set()
    for line in status.splitlines():
        kind, *paths = line.split("\t")
        if kind.startswith("R") and PurePosixPath(paths[0]).name == "__init__.py":
            inits.append((paths[0], paths[1]))
            deleted.append(paths[0])
            added.add(paths[1])
        elif kind.startswith("R"):
            moved.append((paths[0], paths[1]))
        elif kind == "D":
            deleted.append(paths[0])
        elif kind == "A":
            added.add(paths[0])
    directories = {}
    for old, new in moved:
        old_dir, new_dir = PurePosixPath(old).parent, PurePosixPath(new).parent
        while str(old_dir) not in (".", str(new_dir)) and old_dir.name == new_dir.name:
            directories.setdefault(str(old_dir), str(new_dir))
            old_dir, new_dir = old_dir.parent, new_dir.parent
    git_pairs = dict(inits)
    for old in deleted:
        if PurePosixPath(old).name != "__init__.py":
            continue
        old_dir = str(PurePosixPath(old).parent)
        new = f"{directories[old_dir]}/__init__.py" if old_dir in directories else git_pairs.get(old)
        if new in added:
            moved.append((old, new))
    return moved


def moved_modules(repo: Path, commit: str) -> dict[str, tuple[str, str]]:
    """Old dotted name -> (new dotted name, new path) of every ``.py`` file ``commit`` renamed."""
    old_packages = _packages(repo, f"{commit}^")
    new_packages = _packages(repo, commit)
    modules = {}
    for old_path, new_path in renamed_paths(repo, commit):
        if old_path.endswith(".py") and new_path.endswith(".py"):
            old, new = _module_name(old_path, old_packages), _module_name(new_path, new_packages)
            if old != new:
                modules[old] = (new, new_path)
    return modules


def module_renames(repo: Path, commit: str) -> dict[str, str]:
    """Old -> new dotted module names for the ``.py`` files ``commit`` renamed.

    A moved package maps once by its prefix; its modules that kept their place under it add no entry.
    """
    renames = {old: new for old, (new, _) in moved_modules(repo, commit).items()}
    for old in sorted(renames, key=len, reverse=True):
        others = {key: value for key, value in renames.items() if key != old}
        if current_name(old, others) == renames[old]:
            del renames[old]
    return renames


#: Tails a defaults source matches under a checkout that nests the tree (the ``*`` in the glob).
DEFAULTS_TAILS = ("hermes_cli/config_defaults/__init__.py", "hermes_cli/config_defaults.py")


def config_keys(root: Path) -> frozenset[str]:
    """Every dotted key path of ``DEFAULT_CONFIG`` (``agent``, ``agent.max_turns``, ...), read by AST.

    Reads the ``hermes_cli/config_defaults/`` package (and any tree still holding the flat file).
    A bare ``Name`` value (``"dashboard": DASHBOARD_DEFAULTS``) resolves to a module-level dict,
    this module first, then the module its ``from`` import names; a value or ``**spread`` calling
    a module-level factory (``_aux``) expands through that factory's own literals. AST-only: the
    tool reads trees at arbitrary checkouts, so ``hermes_cli`` is never imported. Raises when no
    source is tracked or the key set is empty — a silently-empty set is what took the config-key
    guard off every rewrite tool after PR #178 moved the flat file into the package.
    """
    sources = git(root, "ls-files", *[f"*{tail}" for tail in DEFAULTS_TAILS]).split()
    if not sources:
        raise SystemExit("config_keys: git ls-files tracked no "
                         + " or ".join(f"*{tail}" for tail in DEFAULTS_TAILS) + f" under {root}")
    trees: dict[str, ast.Module | None] = {}
    keys: set[str] = set()
    for source in sources:
        keys |= _source_config_keys(root, source, trees)
    if not keys:
        raise SystemExit(f"config_keys: no DEFAULT_CONFIG keys found in {' '.join(sources)} under {root}")
    return frozenset(keys)


def _source_config_keys(root: Path, source: str, trees: dict) -> set[str]:
    """Every dotted key of the DEFAULT_CONFIG one tracked source defines, following its names."""
    tree = _parse(root, source, trees)
    root_node = _bindings(tree)[0].get("DEFAULT_CONFIG") if tree else None
    if root_node is None:
        return set()
    base = next((source[: -len(tail)] for tail in DEFAULTS_TAILS if source.endswith(tail)), "")
    keys: set[str] = set()
    pending: list[tuple[str, str, ast.expr, frozenset]] = [("", source, root_node, frozenset())]
    while pending:
        prefix, module, node, seen = pending.pop()
        for key, item, where, deeper in _dict_entries(root, base, module, node, seen, trees):
            keys.add(prefix + key)
            if item is not None:
                pending.append((f"{prefix}{key}.", where, item, deeper))
    return keys


def _dict_entries(root: Path, base: str, module: str, node: ast.expr, seen: frozenset,
                  trees: dict) -> list[tuple[str, ast.expr | None, str, frozenset]]:
    """(key, value, defining module, guards) per key ``node`` contributes here; value None is a leaf.

    Besides dict literals: a bare ``Name`` and a ``**spread`` resolve through their defining
    expression (dict literal, another name, a factory call), so the set matches the runtime dict.
    ``guards`` grows with each resolution — it is the cycle stop, carried per entry because a
    resolved name's children must keep remembering the name they came through.
    """
    if isinstance(node, ast.Dict):
        out = []
        for key, item in zip(node.keys, node.values):
            if key is None:  # **spread: the spread's own keys land at this level
                out.extend(_dict_entries(root, base, module, item, seen, trees))
            elif isinstance(key, ast.Constant) and isinstance(key.value, str):
                out.append((key.value, item, module, seen))
        return out
    name = (node.id if isinstance(node, ast.Name) else
            node.func.id if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) else None)
    if name is None or (module, name) in seen:
        return []
    target = _lookup(root, base, module, name, seen, trees)
    if target is None:
        return []
    where, found = target
    if isinstance(found, ast.FunctionDef) and isinstance(node, ast.Call):
        return _factory_entries(where, found, node, seen | {(module, name)})
    if isinstance(found, ast.Dict):
        return _dict_entries(root, base, where, found, seen | {(module, name)}, trees)
    return []


def _lookup(root: Path, base: str, module: str, name: str, seen: frozenset,
            trees: dict) -> tuple[str, ast.expr | ast.FunctionDef] | None:
    """(module path, value) of a module-level name: same module first, then its ``from`` imports."""
    tree = _parse(root, module, trees)
    if tree is None:
        return None
    assigns, funcs, imports = _bindings(tree)
    if name in assigns:
        return module, assigns[name]
    if name in funcs:
        return module, funcs[name]
    dotted = imports.get(name)
    if not dotted:
        return None
    rel = base + dotted.replace(".", "/")
    for path in (f"{rel}.py", f"{rel}/__init__.py"):
        if _parse(root, path, trees) is not None and (path, name) not in seen:
            return _lookup(root, base, path, name, seen | {(path, name)}, trees)
    return None


def _factory_entries(where: str, func: ast.FunctionDef, call: ast.Call, seen: frozenset,
                     ) -> list[tuple[str, ast.expr | None, str, frozenset]]:
    """Keys a call to a small dict factory builds: the literal ``d = {...}``, each ``d[k] = ...``
    whose ``if``-guarded parameter the call does not pass False for, and each keyword bound to
    ``**extra`` — the shape of ``hermes_cli/config_defaults_auxiliary._aux``. A factory built any
    other way contributes no keys here; the parent key is recorded either way.
    """
    params = [a.arg for a in (*func.args.posonlyargs, *func.args.args, *func.args.kwonlyargs)]
    defaults = {a.arg: d for a, d in zip(func.args.kwonlyargs, func.args.kw_defaults) if d}
    passed = {kw.arg: kw.value for kw in call.keywords if kw.arg}
    literal: list[tuple[str, ast.expr]] = []
    guarded: list[tuple[str, ast.expr, str]] = []
    spreads_extra = False
    var: str | None = None
    for stmt in func.body:
        if _dict_assign(stmt):
            var = stmt.targets[0].id
            literal += [(k.value, v) for k, v in zip(stmt.value.keys, stmt.value.values)
                        if isinstance(k, ast.Constant) and isinstance(k.value, str)]
        elif var and isinstance(stmt, ast.If) and isinstance(stmt.test, ast.Name):
            guarded += [(sub.targets[0].slice.value, sub.value, stmt.test.id)
                        for sub in stmt.body if _dict_set(sub, var)]
        elif var and _merges_extra(stmt, func):
            spreads_extra = True
    entries = [(key, value, where, seen) for key, value in literal]
    for key, value, guard in guarded:
        chosen = passed.get(guard, defaults.get(guard))
        if chosen is None or not isinstance(chosen, ast.Constant) or chosen.value:
            entries.append((key, value, where, seen))
    if spreads_extra:
        entries += [(key, None, where, seen) for key in passed if key not in params]
    return entries


def _dict_assign(stmt: ast.stmt) -> bool:
    """True for ``name = {literal dict}``; the factory's base keys come from it."""
    return (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)
            and isinstance(stmt.value, ast.Dict))


def _dict_set(stmt: ast.stmt, var: str) -> bool:
    """True for ``var["key"] = value`` — a conditionally added factory key inside an if."""
    return (isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Subscript)
            and isinstance(stmt.targets[0].value, ast.Name) and stmt.targets[0].value.id == var
            and isinstance(stmt.targets[0].slice, ast.Constant)
            and isinstance(stmt.targets[0].slice.value, str))


def _merges_extra(stmt: ast.stmt, func: ast.FunctionDef) -> bool:
    """True for ``var.update(extra)`` where extra is the factory's ``**extra`` parameter."""
    kwarg = func.args.kwarg.arg if func.args.kwarg else None
    call = stmt.value if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call) else None
    return (bool(kwarg) and call is not None and isinstance(call.func, ast.Attribute)
            and call.func.attr == "update" and len(call.args) == 1
            and isinstance(call.args[0], ast.Name) and call.args[0].id == kwarg)


def _bindings(tree: ast.Module | None) -> tuple[dict, dict, dict]:
    """Module-level ``name = value``, ``def name``, and ``from X import name`` -> X, by name."""
    assigns: dict[str, ast.expr] = {}
    funcs: dict[str, ast.FunctionDef] = {}
    imports: dict[str, str] = {}
    for node in tree.body if tree else ():
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    assigns[target.id] = node.value
        elif isinstance(node, ast.FunctionDef):
            funcs[node.name] = node
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for alias in node.names:
                imports[alias.asname or alias.name] = node.module
    return assigns, funcs, imports


def _parse(root: Path, source: str, trees: dict) -> ast.Module | None:
    """Parsed module, read once per path per walk; None when the file is not there to read."""
    if source not in trees:
        file = root / source
        trees[source] = ast.parse(file.read_text(encoding="utf-8-sig")) if file.is_file() else None
    return trees[source]


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                          text=True, timeout=120).stdout


def _packages(repo: Path, commit: str) -> set[str]:
    files = git(repo, "ls-tree", "-r", "--name-only", commit).splitlines()
    return {str(PurePosixPath(f).parent) for f in files if PurePosixPath(f).name == "__init__.py"}


def _module_name(path: str, packages: set[str]) -> str:
    """Dotted name of a ``.py`` path; the import root is the nearest parent directory without ``__init__.py``."""
    parts = list(PurePosixPath(path).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    root = len(parts) - 1
    while root > 0 and "/".join(parts[:root]) in packages:
        root -= 1
    return ".".join(parts[root:])
