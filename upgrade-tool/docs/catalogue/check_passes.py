"""Validate PASSES.md against the ten target-membership tables; no Hermes imports."""

import argparse
import ast
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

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


# registry._build reads the plan tables and BINDING/HOLDS/NOTICES/VARIANTS. Binding consumes
# the groups supplied by passes, whose slot routines may also export declared schema tables.
_REGISTRATIONS = frozenset({
    'BINDING', 'HOLDS', 'NOTICES', 'VARIANTS', 'GROUPS', 'SCHEMAS', 'LOAD', 'PASSES', 'PLANS',
})


def _names(target):
    if isinstance(target, ast.Name):
        yield target.id
    elif isinstance(target, ast.Tuple | ast.List):
        for item in target.elts:
            yield from _names(item)
    elif isinstance(target, ast.Starred):
        yield from _names(target.value)


def check_registrations(root: Path, problems: list[str]) -> None:
    source = root / 'src/hermes_upgrade'
    for path in sorted((*source.glob('passes/*.py'), *source.glob('routines/*/__init__.py'))):
        label = path.relative_to(root)
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(label))
        first = {}
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign):
                targets = stmt.targets
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                targets = (stmt.target,)
            else:
                continue
            names = {name for target in targets for name in _names(target)} & _REGISTRATIONS
            value = stmt.value
            if value is None:
                continue
            reads = {node.id for node in ast.walk(value) if isinstance(node, ast.Name)
                     and isinstance(node.ctx, ast.Load)}
            for name in sorted(names):
                line = first.setdefault(name, stmt.lineno)
                if line != stmt.lineno and name not in reads:
                    problems.append(f'{label}:{stmt.lineno}: duplicate {name} assignment (first at line {line})')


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
