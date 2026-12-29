"""Decision-owner and explicit-time AST rules (``HX019``–``HX024``).

All six rules share one AST walk per file (``_Index``) cached on ``ctx``:
- ``HX019`` (``wall_duration``): wall-clock duration comparison in one function.
- ``HX020`` (``bypassed_clock``): ambient clock read inside a function/class given its time.
- ``HX021`` (``foreign_deadline``): comparing another module's armed deadline field to a clock.
- ``HX022`` (``fact_construction``): building a frozen compaction fact outside its declared owners.
- ``HX023`` (``projection_shape``): rebuilding ``usage_fields()`` key shape outside its owner.
- ``HX024`` (``identity_grammar``): spelling an owned execution/session ID prefix outside its owner.
"""

from __future__ import annotations

import ast
import subprocess
import warnings
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TypeGuard

from scripts.code_health.gitio import read_file
from scripts.code_health.py_ast import _FUNCS, Ctx, _dotted
from scripts.code_health.py_rules_sleep import _duration

WALL = frozenset({"time.time", "time.time_ns"})
CLOCKS = WALL | frozenset({
    "time.monotonic",
    "time.monotonic_ns",
    "time.perf_counter",
    "hermes_time.deadline_clock",
})

FACT_MODULES: dict[str, frozenset[str]] = {
    "agent.compaction.facts": frozenset({
        "agent/compaction/facts.py",
        "agent/compaction/ui/display.py",
    }),
    "agent.compaction.decision": frozenset({
        "agent/compaction/decision.py",
        "agent/compaction/turn/admission.py",
        "agent/compaction/turn/preflight_flow.py",
        "agent/compaction/modes/prepared.py",
        "agent/compaction/session.py",
    }),
}
SHAPES: dict[tuple[str, str], frozenset[str]] = {
    ("agent/compaction/facts.py", "usage_fields"): frozenset({"agent/compaction/facts.py"}),
}
GRAMMAR_OWNER = "persistence/workers/vocabulary.py"
GRAMMARS: dict[str, frozenset[str]] = {
    "admission-worker:": frozenset({GRAMMAR_OWNER}),
    "/child:": frozenset({GRAMMAR_OWNER}),
}

DecisionVocab = tuple[
    frozenset[tuple[str, str]],
    tuple[tuple[frozenset[str], frozenset[str], str], ...],
]

_SCOPES = (*_FUNCS, ast.Lambda, ast.ClassDef)
_BUCKETS = (ast.Import, ast.ImportFrom, ast.Call, ast.Assign, ast.Dict, ast.ClassDef)


class _Scope:
    __slots__ = ("node", "own", "owner")

    def __init__(self, node: ast.AST, owner: str) -> None:
        self.node = node
        self.owner = owner
        self.own: list[ast.AST] = []


class _Index:
    """Single walk per AST: buckets key node types and records per-scope owned nodes."""

    def __init__(self, tree: ast.Module) -> None:
        self.by: dict[type[ast.AST], list[tuple[ast.AST, str]]] = {t: [] for t in _BUCKETS}
        self.strings: list[tuple[ast.Constant, str]] = []
        self.funcs: list[_Scope] = []
        self.scope_of: dict[int, _Scope] = {}
        self.top = _Scope(tree, "<module>")
        stack: list[tuple[ast.AST, _Scope]] = [(tree, self.top)]
        while stack:
            node, scope = stack.pop()
            kind = type(node)
            if node is not tree:
                scope.own.append(node)
            if kind in self.by:
                self.by[kind].append((node, scope.owner))
            elif isinstance(node, ast.Constant) and type(node.value) is str:
                self.strings.append((node, scope.owner))
            if isinstance(node, _SCOPES):
                scope = self._enter_scope(node, kind, scope)
            self._push_children(node, scope, stack)

    def _enter_scope(self, node: ast.AST, kind: type[ast.AST], parent: _Scope) -> _Scope:
        owner = parent.owner
        if kind is not ast.Lambda:
            name = getattr(node, "name", "")
            owner = name if owner == "<module>" else f"{owner}.{name}"
        child = self.scope_of[id(node)] = _Scope(node, owner)
        if isinstance(node, _FUNCS):
            self.funcs.append(child)
        return child

    @staticmethod
    def _push_children(
        node: ast.AST,
        scope: _Scope,
        stack: list[tuple[ast.AST, _Scope]],
    ) -> None:
        for field_name in node._fields:
            value = getattr(node, field_name, None)
            if type(value) is list:
                stack.extend((item, scope) for item in value if isinstance(item, ast.AST))
            elif isinstance(value, ast.AST) and not isinstance(value, ast.expr_context):
                stack.append((value, scope))

    def own(self, fn: ast.AST) -> list[ast.AST]:
        return self.scope_of[id(fn)].own


@dataclass
class _ClockScan:
    wall_duration: tuple[int, ...]
    bypassed_clock: tuple[int, ...]
    armed: frozenset[str]
    candidates: tuple[tuple[str, int], ...]


def _clock_names(ix: _Index) -> dict[str, str]:
    out: dict[str, str] = {}
    for node, _ in ix.by[ast.Import]:
        assert isinstance(node, ast.Import)
        for alias in node.names:
            prefix = alias.asname or alias.name
            for clock in CLOCKS:
                if clock.startswith(alias.name + "."):
                    out[f"{prefix}.{clock.split('.')[1]}"] = clock
    for node, _ in ix.by[ast.ImportFrom]:
        assert isinstance(node, ast.ImportFrom)
        if node.level or not node.module:
            continue
        for alias in node.names:
            clock = f"{node.module}.{alias.name}"
            if clock in CLOCKS:
                out[alias.asname or alias.name] = clock
    return out


def _reads(node: ast.AST, names: dict[str, str], wanted: frozenset[str]) -> TypeGuard[ast.Call]:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, (ast.Name, ast.Attribute))
        and names.get(_dotted(node.func)) in wanted
    )


def _instant(
    node: ast.AST,
    names: dict[str, str],
    local: dict[str, str],
    wanted: frozenset[str],
) -> str | None:
    if _reads(node, names, wanted):
        return "at"
    if isinstance(node, ast.Name):
        return local.get(node.id)
    if isinstance(node, ast.NamedExpr):
        return _instant(node.value, names, local, wanted)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        return _binop_instant(node, names, local, wanted)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in ("max", "min", "int", "float", "round")
    ):
        kinds = {k for arg in node.args if (k := _instant(arg, names, local, wanted))}
        return kinds.pop() if len(kinds) == 1 else None
    return None


def _binop_instant(
    node: ast.BinOp,
    names: dict[str, str],
    local: dict[str, str],
    wanted: frozenset[str],
) -> str | None:
    left = _instant(node.left, names, local, wanted)
    right = _instant(node.right, names, local, wanted)
    if left == right == "at":
        return "span" if isinstance(node.op, ast.Sub) else None
    if isinstance(node.op, ast.Add) and "at" in (left, right):
        return "at"
    if left == "at" and (right == "span" or _duration(node.right)):
        return "at"
    if "span" in (left, right) and "at" not in (left, right):
        return "span"
    return None


def _local_instants(
    own: list[ast.AST],
    names: dict[str, str],
    wanted: frozenset[str],
) -> dict[str, str]:
    bound: dict[str, list[ast.AST | None]] = defaultdict(list)
    plain: dict[int, ast.AST] = {}
    for node in own:
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                plain[id(target)] = node.value
    for node in own:
        if isinstance(node, ast.arg):
            bound[node.arg].append(None)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bound[node.id].append(plain.get(id(node)))
    local: dict[str, str] = {}
    while True:
        nxt: dict[str, str] = {}
        for var, values in bound.items():
            kinds = {
                _instant(v, names, local, wanted) if v is not None else None
                for v in values
            }
            if len(kinds) == 1:
                kind = next(iter(kinds))
                if kind is not None:
                    nxt[var] = kind
        if nxt == local:
            return local
        local = nxt


def _params(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> Iterator[tuple[ast.arg, ast.expr]]:
    args = fn.args
    pos = [*args.posonlyargs, *args.args]
    yield from zip(pos[len(pos) - len(args.defaults):], args.defaults)
    for param, default in zip(args.kwonlyargs, args.kw_defaults):
        if default is not None:
            yield param, default


def _fallbacks(own: list[ast.AST], names: dict[str, str], param: str) -> set[int]:
    ok: set[int] = set()
    for node in own:
        if isinstance(node, ast.If) and ast.unparse(node.test) == f"{param} is None":
            ok |= {
                id(stmt.value)
                for stmt in node.body
                if isinstance(stmt, ast.Assign)
                and _reads(stmt.value, names, CLOCKS)
                and ast.unparse(stmt.targets[0]) == param
            }
            continue
        sides = _fallback_sides(node, param)
        if not sides:
            continue
        clocked = [side for side in sides if _reads(side, names, CLOCKS)]
        if clocked and any(ast.unparse(side) in (param, f"float({param})") for side in sides):
            ok |= {id(side) for side in clocked}
    return ok


def _fallback_sides(node: ast.AST, param: str) -> tuple[ast.expr, ...] | None:
    if isinstance(node, ast.IfExp) and any(
        isinstance(x, ast.Name) and x.id == param for x in ast.walk(node.test)
    ):
        return (node.body, node.orelse)
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or) and len(node.values) == 2:
        return tuple(node.values)
    return None


def _external_wall_sub(own: list[ast.AST], names: dict[str, str]) -> set[int]:
    return {
        id(node.right)
        for node in own
        if isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Sub)
        and _reads(node.right, names, WALL)
        and not _reads(node.left, names, WALL)
    }


def _field(node: ast.AST) -> tuple[str, str] | None:
    if isinstance(node, ast.BoolOp):
        return _field(node.values[0])
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return node.value.id, node.attr
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "getattr"
        and len(node.args) > 1
        and isinstance(node.args[0], ast.Name)
        and isinstance(node.args[1], ast.Constant)
        and isinstance(node.args[1].value, str)
    ):
        return node.args[0].id, node.args[1].value
    return None


def _has_clock(node: ast.AST, names: dict[str, str], local: dict[str, str]) -> bool:
    return any(
        _reads(item, names, CLOCKS)
        or (isinstance(item, ast.Name) and local.get(item.id) == "at")
        for item in ast.walk(node)
    )


def _arms(value: ast.AST, names: dict[str, str], local: dict[str, str]) -> bool:
    return any(
        isinstance(item, ast.BinOp)
        and isinstance(item.op, ast.Add)
        and _has_clock(item, names, local)
        for item in ast.walk(value)
    )


def _armed_in(own: list[ast.AST], names: dict[str, str], local: dict[str, str]) -> set[str]:
    assigns = [node for node in own if isinstance(node, ast.Assign)]
    arming = [node for node in assigns if _arms(node.value, names, local)]
    armed_vars = {
        target.id
        for node in arming
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    direct = {id(node) for node in arming}
    out: set[str] = set()
    for node in assigns:
        flat = [
            item
            for target in node.targets
            for item in (target.elts if isinstance(target, ast.Tuple) else [target])
        ]
        fields = {
            f[1]
            for target in flat
            if (f := _field(target)) is not None and f[0] not in ("self", "cls")
        }
        if not fields:
            continue
        uses_armed = bool(
            armed_vars
            and any(isinstance(b, ast.Name) and b.id in armed_vars for b in ast.walk(node.value))
        )
        if id(node) in direct or uses_armed:
            out |= fields
    return out


def _class_bypassed_clock(ix: _Index, names: dict[str, str]) -> list[int]:
    lines: list[int] = []
    for cls, _ in ix.by[ast.ClassDef]:
        assert isinstance(cls, ast.ClassDef)
        init = next(
            (m for m in cls.body if isinstance(m, _FUNCS) and m.name == "__init__"),
            None,
        )
        if init is None:
            continue
        given = {names[u] for _, d in _params(init) if (u := ast.unparse(d)) in names}
        if not given:
            continue
        banned = WALL if given <= WALL else CLOCKS
        for method in cls.body:
            if not isinstance(method, _FUNCS):
                continue
            own = ix.own(method)
            allowed = _external_wall_sub(own, names)
            lines.extend(
                n.lineno
                for n in own
                if _reads(n, names, banned) and id(n) not in allowed
            )
    return lines


def _scan_clocks(ix: _Index) -> _ClockScan:
    names = _clock_names(ix)
    if not names:
        return _ClockScan((), (), frozenset(), ())
    wall_lines: list[int] = []
    bypass_lines = _class_bypassed_clock(ix, names)
    armed: set[str] = set()
    candidates: list[tuple[str, int]] = []
    for scope in ix.funcs:
        fn = scope.node
        assert isinstance(fn, _FUNCS)
        own = scope.own
        got = {names[_dotted(n.func)] for n in own if _reads(n, names, CLOCKS)}
        if not got:
            continue
        compares = [n for n in own if isinstance(n, ast.Compare)]
        if bool(got & WALL) and compares:
            wall_local = _local_instants(own, names, WALL)
            for cmp in compares:
                kinds = [_instant(x, names, wall_local, WALL) for x in (cmp.left, *cmp.comparators)]
                if "span" in kinds or kinds.count("at") > 1:
                    wall_lines.append(cmp.lineno)
        bypass_lines.extend(_func_bypassed_clock(fn, own, names))
        local = _local_instants(own, names, CLOCKS)
        armed |= _armed_in(own, names, local)
        candidates.extend(_foreign_candidates(own, compares, names, local))
    filtered = tuple((field, line) for field, line in candidates if field not in armed)
    return _ClockScan(tuple(wall_lines), tuple(bypass_lines), frozenset(armed), filtered)


def _func_bypassed_clock(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    own: list[ast.AST],
    names: dict[str, str],
) -> list[int]:
    given = [(param.arg, ast.unparse(default)) for param, default in _params(fn)]
    has_clock_default = any(default in names for _, default in given) and fn.name != "__init__"
    allowed: set[int] = set()
    for param, _ in given:
        allowed |= _fallbacks(own, names, param)
    if not (has_clock_default or allowed):
        return []
    allowed |= _external_wall_sub(own, names)
    return [n.lineno for n in own if _reads(n, names, CLOCKS) and id(n) not in allowed]


def _foreign_candidates(
    own: list[ast.AST],
    compares: list[ast.Compare],
    names: dict[str, str],
    local: dict[str, str],
) -> list[tuple[str, int]]:
    if not compares:
        return []
    alias = {
        target.id: field
        for node in own
        if isinstance(node, ast.Assign) and (field := _field(node.value)) is not None
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    out: list[tuple[str, int]] = []
    for cmp in compares:
        sides = [cmp.left, *cmp.comparators]
        for side in sides:
            field = alias.get(side.id) if isinstance(side, ast.Name) else _field(side)
            if (
                field is not None
                and field[0] not in ("self", "cls")
                and any(_has_clock(other, names, local) for other in sides if other is not side)
            ):
                out.append((field[1], cmp.lineno))
    return out


def _get_index_and_clocks(tree: ast.Module, ctx: Ctx) -> tuple[_Index, _ClockScan]:
    raw = ctx.raw_tree if ctx.raw_tree is not None else tree
    key = id(raw)
    cached = ctx._decision_cache.get(key)
    if cached is not None:
        return cached
    ix = _Index(raw)
    clocks = _scan_clocks(ix)
    ctx._decision_cache[key] = (ix, clocks)
    return ix, clocks


def load_vocabulary(repo: Path, tree: str | None) -> DecisionVocab:
    """Derive frozen fact classes and payload key shapes from their declaring modules."""
    facts: set[tuple[str, str]] = set()
    shapes: list[tuple[frozenset[str], frozenset[str], str]] = []
    parsed: dict[str, ast.Module] = {}
    vocab_files = tuple(dict.fromkeys([
        *(mod.replace(".", "/") + ".py" for mod in FACT_MODULES),
        *(path for path, _ in SHAPES),
    ]))
    for rel in vocab_files:
        text = read_file(repo, tree, rel)
        if text is None:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            parsed[rel] = ast.parse(text)
    for mod in FACT_MODULES:
        mod_tree = parsed.get(mod.replace(".", "/") + ".py")
        if mod_tree is None:
            continue
        for node in mod_tree.body:
            if isinstance(node, ast.ClassDef) and any(
                "frozen=True" in ast.unparse(dec) for dec in node.decorator_list
            ):
                facts.add((mod, node.name))
    for (path, fn_name), owners in SHAPES.items():
        mod_tree = parsed.get(path)
        if mod_tree is None:
            continue
        for node in ast.walk(mod_tree):
            if isinstance(node, _FUNCS) and node.name == fn_name:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Dict) and len(sub.keys) > 2:
                        keys = frozenset(
                            k.value for k in sub.keys
                            if isinstance(k, ast.Constant) and isinstance(k.value, str)
                        )
                        if len(keys) >= 3:
                            shapes.append((keys, owners, fn_name))
    return frozenset(facts), tuple(shapes)


def make_armed_field_checker(repo: Path, tree: str | None) -> Callable[[str], bool]:
    """Return a cached predicate answering whether any non-test module in ``tree`` arms ``field``."""
    cache: dict[str, bool] = {}

    def is_armed(field: str) -> bool:
        if field in cache:
            return cache[field]
        cmd = ["git", "grep", "-l", "-F", "--", field]
        if tree is not None:
            cmd.extend([tree, "--", "*.py"])
        else:
            cmd.extend(["--", "*.py"])
        proc = subprocess.run(
            cmd,
            cwd=repo,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=30,
            check=False,
        )
        found = False
        if proc.returncode == 0:
            prefix = f"{tree}:" if tree is not None else ""
            for line in proc.stdout.splitlines():
                rel = line[len(prefix):] if prefix and line.startswith(prefix) else line
                if rel.startswith("tests/") or "/tests/" in rel:
                    continue
                text = read_file(repo, tree, rel)
                if text is None:
                    continue
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", SyntaxWarning)
                        mod_tree = ast.parse(text)
                except SyntaxError:
                    continue
                if field in _scan_clocks(_Index(mod_tree)).armed:
                    found = True
                    break
        cache[field] = found
        return found

    return is_armed


def wall_duration(tree: ast.Module, ctx: Ctx) -> Iterable[int]:
    _, clocks = _get_index_and_clocks(tree, ctx)
    return clocks.wall_duration


def bypassed_clock(tree: ast.Module, ctx: Ctx) -> Iterable[int]:
    _, clocks = _get_index_and_clocks(tree, ctx)
    return clocks.bypassed_clock


def foreign_deadline(tree: ast.Module, ctx: Ctx) -> Iterable[int]:
    _, clocks = _get_index_and_clocks(tree, ctx)
    if not clocks.candidates or ctx.is_armed_field is None:
        return ()
    return [line for field, line in clocks.candidates if ctx.is_armed_field(field)]


def fact_construction(tree: ast.Module, ctx: Ctx) -> Iterable[int]:
    if ctx.decision_vocab is None:
        return ()
    facts = ctx.decision_vocab[0]
    if not facts:
        return ()
    ix, _ = _get_index_and_clocks(tree, ctx)
    mods: dict[str, str] = {}
    names: dict[str, tuple[str, str]] = {}
    for node, _ in ix.by[ast.ImportFrom]:
        assert isinstance(node, ast.ImportFrom)
        if not node.module or node.level:
            continue
        for alias in node.names:
            if (node.module, alias.name) in facts:
                names[alias.asname or alias.name] = (node.module, alias.name)
            full = f"{node.module}.{alias.name}"
            if full in FACT_MODULES:
                mods[alias.asname or alias.name] = full
    for node, _ in ix.by[ast.Import]:
        assert isinstance(node, ast.Import)
        for alias in node.names:
            if alias.name in FACT_MODULES:
                mods[alias.asname or alias.name] = alias.name
    if not names and not mods:
        return ()
    for node, _ in ix.by[ast.Assign]:
        assert isinstance(node, ast.Assign)
        if isinstance(node.value, ast.Name) and node.value.id in names:
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names[target.id] = names[node.value.id]
    return _fact_call_lines(ix, ctx.path, names, mods, facts)


def _fact_call_lines(
    ix: _Index,
    path: str,
    names: dict[str, tuple[str, str]],
    mods: dict[str, str],
    facts: frozenset[tuple[str, str]],
) -> list[int]:
    def resolve(expr: ast.AST) -> tuple[str, str] | None:
        if isinstance(expr, ast.Name):
            return names.get(expr.id)
        if isinstance(expr, ast.Attribute):
            mod = mods.get(ast.unparse(expr.value))
            if mod and (mod, expr.attr) in facts:
                return mod, expr.attr
        return None

    lines: list[int] = []
    for node, _ in ix.by[ast.Call]:
        assert isinstance(node, ast.Call)
        hit = resolve(node.func)
        if hit is None and isinstance(node.func, ast.Attribute):
            hit = resolve(node.func.value)
        fn = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", "")
        if hit is None and fn not in ("isinstance", "issubclass", "cast"):
            hit = next((c for arg in node.args if (c := resolve(arg)) is not None), None)
        if hit is not None and path not in FACT_MODULES[hit[0]]:
            lines.append(node.lineno)
    return lines


def projection_shape(tree: ast.Module, ctx: Ctx) -> Iterable[int]:
    if ctx.decision_vocab is None:
        return ()
    shapes = ctx.decision_vocab[1]
    if not shapes:
        return ()
    ix, _ = _get_index_and_clocks(tree, ctx)
    lines: list[int] = []
    for keys, owners, _ in shapes:
        if ctx.path in owners:
            continue
        lines.extend(_shape_hits_for_keys(ix, keys))
    return lines


def _shape_hits_for_keys(ix: _Index, keys: frozenset[str]) -> list[int]:
    lines: list[int] = []
    for node, _ in ix.by[ast.Dict]:
        assert isinstance(node, ast.Dict)
        if len(node.keys) > 2:
            matched = keys & {
                k.value for k in node.keys
                if isinstance(k, ast.Constant) and isinstance(k.value, str)
            }
            if len(matched) >= 3:
                lines.append(node.lineno)
    for node, _ in ix.by[ast.Call]:
        assert isinstance(node, ast.Call)
        if len(node.keywords) > 2:
            matched = keys & {kw.arg for kw in node.keywords if kw.arg is not None}
            if len(matched) >= 3:
                lines.append(node.lineno)
    subs: dict[tuple[str, str], dict[str, int]] = defaultdict(dict)
    for node, owner in ix.by[ast.Assign]:
        assert isinstance(node, ast.Assign)
        for target in node.targets:
            if (
                isinstance(target, ast.Subscript)
                and isinstance(target.slice, ast.Constant)
                and isinstance(target.slice.value, str)
                and target.slice.value in keys
            ):
                subs[(owner, ast.unparse(target.value))][target.slice.value] = node.lineno
    for got in subs.values():
        if len(got) >= 3:
            lines.append(min(got.values()))
    return lines


def identity_grammar(tree: ast.Module, ctx: Ctx) -> Iterable[int]:
    ix, _ = _get_index_and_clocks(tree, ctx)
    spelled = [
        node
        for node, _ in ix.strings
        if isinstance(node.value, str)
        and any(g in node.value and ctx.path not in owners for g, owners in GRAMMARS.items())
    ]
    if not spelled:
        return ()
    skip: set[int] = set()
    for scope in (ix.top, *ix.scope_of.values()):
        body = getattr(scope.node, "body", None)
        if (
            type(body) is list
            and body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
        ):
            skip.add(id(body[0].value))
    for node, _ in ix.by[ast.Call]:
        assert isinstance(node, ast.Call)
        fn = node.func
        name = fn.id if isinstance(fn, ast.Name) else getattr(fn, "attr", "")
        base = ast.unparse(fn.value) if isinstance(fn, ast.Attribute) else ""
        if name.endswith(("Error", "Exception")) or base in ("logger", "log", "logging"):
            skip |= {id(item) for arg in node.args for item in ast.walk(arg)}
    return [node.lineno for node in spelled if id(node) not in skip]
