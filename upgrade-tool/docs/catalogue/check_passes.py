"""Validate PASSES.md against membership tables and static registration declarations.

A registration has one unconditional single-name assignment (optionally with a type annotation).
Enforces syntax only; it does not decide what arbitrary Python does.
"""

import argparse
import ast
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from hermes_upgrade.lib.notice_text import template_names

HERE = Path(__file__).resolve().parent
AREAS = 'config credentials cron gateway home-layout kanban other-stores state-backfills state-fts state-schema'.split()
ID = r'[a-z][a-z0-9]*(?:-[a-z0-9]+)*'
TARGETS = ('0.20.1 0.20.2 0.20.3 0.20.4 0.20.5 0.20.6 0.21.0 0.21.1 0.21.2 0.21.3 0.21.4 0.21.5 0.21.6 0.21.7 '
           '0.22.0 0.22.2 0.22.1 0.22.3 0.22.4 0.22.5 0.22.6 0.22.7 0.23.0 0.23.1 0.23.2 0.23.3 0.23.4 0.23.5 0.23.6 1.0.0 1.0.1 1.0.2').split()


def membership(directory, problems):
    cells = {}
    for area in AREAS:
        text = (directory / (area + '.md')).read_text(encoding='utf-8')
        section = re.search(r'(?ms)^## 5\..*?(?=^## 6\.)', text)
        table = re.search(r'(?m)(?:^\|[^\n]*\|\s*?$(?:\n|\Z))+', section[0]) if section else None
        if not table:
            problems.append(f'{area}: no membership table'); continue
        rows = [[c.strip().strip('`') for c in r[1:-1].split('|')] for r in table[0].strip().splitlines()]
        if rows[0][1:] != TARGETS:
            problems.append(f'{area}: wrong targets'); continue
        for rid, *variants in rows[2:]:
            if not re.fullmatch(ID, rid) or rid in cells or len(variants) != len(TARGETS):
                problems.append(f'{area}: invalid/duplicate row {rid}'); continue
            for i, v in enumerate(variants):
                if v and v not in ['0.20.0', *TARGETS[:i+1]]:
                    problems.append(f'{area}: invalid variant {rid}@{TARGETS[i]}={v}')
            cells[rid] = variants
    return cells


def parse(text, problems):
    defs = re.findall(rf'(?m)^### Pass `({ID})`$', text)
    if len(set(defs)) != len(defs): problems.append('duplicate pass definition')
    for name, body in re.findall(rf'(?ms)^### Pass `({ID})`\n(.*?)(?=^##|\Z)', text):
        if (not re.match(r'Datum: (fixed|family|tree) \S[^\n]*\n', body)
                or len(re.findall(r'(?m)^Datum:', body)) != 1):
            problems.append(f'{name}: expected exactly one datum directly below the heading')
    seq = defaultdict(dict); orders = {}; seen = set(); pending = None
    for n, line in enumerate(text.splitlines(), 1):
        if pending is None:
            if not line.startswith(('```sequence', '```order')): continue
            match = re.fullmatch(rf'```(?:sequence pass=({ID})|order)', line)
            if not match:
                problems.append(f'line {n}: malformed block'); continue
            pending = match[1] or '@order'
            if pending in seen: problems.append(f'line {n}: duplicate block {pending}')
            seen.add(pending)
            if pending != '@order' and pending not in defs: problems.append(f'undefined pass {pending}')
        elif line == '```': pending = None
        else:
            try:
                span, body = line.split(': ', 1); first, *rest = span.split('..'); last = rest[0] if rest else first
                a, b = TARGETS.index(first), TARGETS.index(last)
                slots = body.split()
                if a > b or len(rest) > 1 or not slots or not all(
                    re.fullmatch(ID if pending == '@order' else rf'{ID}(?:/{ID})?', slot) for slot in slots
                ):
                    raise ValueError('invalid range or slot')
            except ValueError:
                problems.append(f'line {n}: invalid range or slot'); continue
            for t in TARGETS[a:b+1]:
                m = orders if pending == '@order' else seq[pending]
                if t in m: problems.append(f'{t}: overlapping spans for {pending}')
                m[t] = slots
    if pending: problems.append(f'unclosed block {pending}')
    if set(defs) != set(seq): problems.append(f'pass list/block mismatch: {sorted(set(defs)^set(seq))}')
    return seq, orders


_REGISTRATIONS = frozenset({'BINDING', 'NOTICES', 'HOLDS'})


def _named_globals(node):
    value = node.value
    if isinstance(value, ast.Name):
        return value.id
    if (isinstance(node, ast.Subscript) and isinstance(value, ast.Call)
            and isinstance(value.func, ast.Name) and value.func.id == 'globals'
            and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str)):
        return node.slice.value
    return None


def _module_nodes(node):
    yield node
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        children = (child for field, value in ast.iter_fields(node) if field != 'body'
                    for child in (value if isinstance(value, list) else [value]) if isinstance(child, ast.AST))
    elif isinstance(node, ast.Lambda):
        children = iter((node.args,))
    elif isinstance(node, ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp):
        # Comprehension targets are local, but a named expression binds the enclosing scope.
        for child in ast.walk(node):
            if isinstance(child, ast.NamedExpr):
                yield child.target
        return
    else:
        children = ast.iter_child_nodes(node)
    for child in children:
        yield from _module_nodes(child)


def _module_table(node):
    return (isinstance(node, ast.Attribute) and node.attr == 'modules'
            and isinstance(node.value, ast.Name) and node.value.id == 'sys')


def _module_object(node):
    return isinstance(node, ast.Subscript) and _module_table(node.value)


def _dynamic(node):
    if isinstance(node, ast.Call):
        func = node.func
        name = (func.id if isinstance(func, ast.Name) else func.attr
                if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
                and func.value.id == 'builtins' else None)
        if name in {'globals', 'vars', 'exec', 'eval'}:
            return f'{name}() is not allowed in registration modules'
        if name == 'setattr' and node.args and _module_object(node.args[0]):
            return 'setattr on a module object is not allowed'
    if isinstance(node, ast.Subscript | ast.Attribute) and isinstance(node.ctx, ast.Store | ast.Del):
        if _module_table(node.value) or _module_object(node.value) or _module_table(node):
            return 'writes through sys.modules are not allowed'
    return None


def _bindings(tree):
    allowed = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target = stmt.targets[0]
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            target = stmt.target
        else:
            continue
        if isinstance(target, ast.Name):
            allowed[id(target)] = stmt
    for node in _module_nodes(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store | ast.Del):
            yield node, node.id, id(node) in allowed
        elif isinstance(node, ast.Subscript | ast.Attribute) and isinstance(node.ctx, ast.Store | ast.Del):
            yield node, _named_globals(node), False
        elif isinstance(node, ast.Import | ast.ImportFrom):
            for alias in node.names:
                yield node, alias.asname or alias.name.split('.', 1)[0], False
        elif isinstance(node, ast.Global):
            for name in node.names:
                yield node, name, False
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.ExceptHandler):
            yield node, node.name, False
        elif isinstance(node, ast.MatchAs | ast.MatchStar):
            yield node, node.name, False
        elif isinstance(node, ast.MatchMapping):
            yield node, node.rest, False


def _literal_integer_names(node):
    if not isinstance(node, ast.Tuple):
        raise ValueError('integer names must be a literal tuple')
    names = ast.literal_eval(node)
    if not all(isinstance(name, str) for name in names) or len(set(names)) != len(names):
        raise ValueError('integer names must be unique strings')
    return set(names)


def _check_notice_fields(stmt, name, templates, label, problems):
    value = stmt.value
    registrations = []
    if name == 'NOTICES' and isinstance(value, ast.Dict):
        for key, call in zip(value.keys, value.values, strict=True):
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                kw = {kw.arg: kw.value for kw in call.keywords} if isinstance(call, ast.Call) else {}
                # The one string field (api.SESSION_ID_NOTICE): only a literal True declares it.
                session = kw.get('names_session')
                fields = {'session_id'} if isinstance(session, ast.Constant) and session.value is True else set()
                if session is not None and not fields:
                    problems.append(f'{label}:{stmt.lineno}: {key.value}: names_session must be a literal True')
                registrations.append((key.value, kw.get('integer_names'), 'integers' in kw, fields))
    if name == 'BINDING' and isinstance(value, ast.Call):
        declared_results = set()
        named_results = set()
        for kw in value.keywords:
            if kw.arg == 'result_notice_ids' and isinstance(kw.value, ast.Tuple):
                declared_results.update(node.value for node in kw.value.elts
                                        if isinstance(node, ast.Constant) and isinstance(node.value, str))
            if kw.arg == 'result_notice_integer_names':
                if not isinstance(kw.value, ast.Dict):
                    problems.append(f'{label}:{stmt.lineno}: result notice names must be a literal mapping')
                    continue
                for key, names in zip(kw.value.keys, kw.value.values, strict=True):
                    if isinstance(key, ast.Constant) and isinstance(key.value, str):
                        named_results.add(key.value)
                        registrations.append((key.value, names, bool(templates.get(key.value)), set()))
                    else:
                        problems.append(f'{label}:{stmt.lineno}: result notice IDs must be literal strings')
        if named_results - declared_results or any(templates.get(id) for id in declared_results - named_results):
            problems.append(f'{label}:{stmt.lineno}: result notice integer names do not match declared result IDs')
    for id, names, supplier, fields in registrations:
        try:
            declared = _literal_integer_names(names) if names is not None else set()
            if declared | fields != templates.get(id, set()) or declared & fields or bool(declared) != supplier:
                raise ValueError('declared notice integer names do not match the template and supplier')
        except (ValueError, SyntaxError) as exc:
            problems.append(f'{label}:{stmt.lineno}: {id}: {exc}')


def check_registrations(root: Path, problems: list[str]) -> None:
    source = root / 'src/hermes_upgrade'
    plan = source / 'passes/plan.py'
    templates = {}
    if plan.is_file():
        for stmt in ast.parse(plan.read_text(encoding='utf-8')).body:
            if isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'NOTICES'
                                                    for t in stmt.targets):
                templates = {id: template_names(row[-1]) for id, row in ast.literal_eval(stmt.value).items()}
    for path in sorted((*source.glob('passes/*.py'), *source.glob('routines/*/__init__.py'))):
        label = path.relative_to(root)
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(label))
        first = {}
        for node in ast.walk(tree):
            if message := _dynamic(node):
                problems.append(f'{label}:{node.lineno}: {message}')
            if isinstance(node, ast.Global):
                for name in set(node.names) & (_REGISTRATIONS | {'__getattr__'}):
                    problems.append(f'{label}:{node.lineno}: global {name} is not allowed')
        for node, name, plain in sorted(_bindings(tree), key=lambda entry: (entry[0].lineno, entry[0].col_offset)):
            if name == '__getattr__':
                problems.append(f'{label}:{node.lineno}: module __getattr__ is not allowed')
                continue
            if name not in _REGISTRATIONS:
                continue
            if not plain:
                problems.append(f'{label}:{node.lineno}: {name} must use a plain module-level assignment')
            elif name in first:
                problems.append(f'{label}:{node.lineno}: duplicate {name} assignment (first at {first[name]})')
            else:
                first[name] = node.lineno
        if path != plan:
            for stmt in tree.body:
                for name, lineno in first.items():
                    if stmt.lineno == lineno:
                        _check_notice_fields(stmt, name, templates, label, problems)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', choices=TARGETS)
    parser.add_argument('--root', type=Path, default=HERE.parent.parent, help='upgrade-tool checkout to check')
    args = parser.parse_args()
    directory = args.root / 'docs/catalogue'
    problems = []
    check_registrations(args.root, problems)
    cells = membership(directory, problems)
    seq, orders = parse((directory / 'PASSES.md').read_text(encoding='utf-8'), problems)
    for i,t in enumerate(TARGETS):
        actual = {p: m[t] for p,m in seq.items() if t in m}; owner = {}; order = orders.get(t, [])
        if Counter(order) != Counter(actual.keys()): problems.append(f'{t}: order mismatch {order} vs {list(actual)}')
        for p,slots in actual.items():
            if len(slots) != len(set(slots)): problems.append(f'{t}: duplicate slot in {p}')
            for slot in slots:
                rid = slot.partition('/')[0]
                if owner.setdefault(rid,p) != p: problems.append(f'{t}: {rid} in {owner[rid]} and {p}')
        expected = {r for r,v in cells.items() if v[i]}; missing=expected-owner.keys(); extra=owner.keys()-expected
        if missing or extra: problems.append(f'{t}: missing={sorted(missing)} extra={sorted(extra)}')
        if not args.target or t == args.target:
            print(f'{t}: {len(actual)} passes, {sum(map(len,actual.values()))} slots')
        if args.target == t:
            for p in order:
                print(p)
                for slot in actual.get(p,[]): print(f'  {slot} @ {cells.get(slot.partition("/")[0],["?"]*32)[i]}')
    print('\n'.join(problems) if problems else 'no problems'); return int(bool(problems))


if __name__ == '__main__':
    sys.exit(main())
