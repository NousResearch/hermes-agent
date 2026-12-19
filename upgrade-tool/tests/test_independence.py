"""Check every Python source without importing it; smoke-test runtime imports in isolation."""

import ast
import re
import subprocess
import sys
import tomllib
from importlib.util import resolve_name
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
PACKAGE = SRC / 'hermes_upgrade'
FORBIDDEN = {'hermes_cli', 'hermes_constants', 'hermes_state', 'run_agent', 'tui_gateway'}
# What a migration package may import from hermes_upgrade besides itself.
MIGRATION_API = ('hermes_upgrade.engine.api', 'hermes_upgrade.lib', 'hermes_upgrade.routines',
                 'hermes_upgrade.passes', 'hermes_upgrade.detect')
DISTRIBUTIONS = {'ruamel.yaml': 'ruamel', 'pyyaml': 'yaml', 'pytest': 'pytest', 'ruff': 'ruff',
                 'python-dateutil': 'dateutil', 'pytz': 'pytz'}
MUTATORS = {'append', 'extend', 'insert', 'remove', 'pop', 'clear', 'sort', 'reverse',
            '__setitem__', '__delitem__', '__iadd__', '__imul__'}


def allowed_modules() -> set[str]:
    with (ROOT / 'pyproject.toml').open('rb') as file:
        project = tomllib.load(file)
    allowed = {'hermes_upgrade', *sys.stdlib_module_names}
    for group in [project['project']['dependencies'], *project['dependency-groups'].values()]:
        for requirement in group:
            if isinstance(requirement, str):  # include-group tables contain no distribution names
                match = re.match(r'[\w.-]+', requirement)
                assert match, f'Invalid dependency: {requirement}'
                allowed.add(DISTRIBUTIONS[match[0].lower()])
    return allowed


def check(source: str, path: Path, allowed: set[str]) -> list[str]:
    nodes = list(ast.walk(ast.parse(source, filename=str(path))))
    package = '.'.join(path.parent.relative_to(SRC).parts) if path.is_relative_to(PACKAGE) else ''
    migration = '.'.join(package.split('.')[:3]) if package.startswith('hermes_upgrade.migrations.m_') else ''
    errors: list[str] = []
    aliases: dict[str, str] = {}

    def dotted(node: ast.expr) -> str:
        if isinstance(node, ast.Name):
            return aliases.get(node.id, node.id)
        if isinstance(node, ast.Attribute):
            return f'{dotted(node.value)}.{node.attr}'
        return ''

    def report(line: int, name: str, reason: str) -> None:
        errors.append(f'{path}:{line}: {name} ({reason})')

    def target(line: int, name: str) -> None:
        top = name.partition('.')[0]
        if top in FORBIDDEN:
            report(line, name, 'hermes-agent import')
        elif top not in allowed or not all(p.isidentifier() for p in name.split('.')):
            report(line, name, 'not an allowed module')
        elif migration and top == 'hermes_upgrade' and not any(
            name == prefix or name.startswith(prefix + '.')
            for prefix in (migration, *MIGRATION_API)
        ):
            report(line, name, 'outside migration API')

    for node in nodes:
        if isinstance(node, ast.Import):
            for item in node.names:
                target(node.lineno, item.name)
                if item.asname:
                    aliases[item.asname] = item.name
        elif isinstance(node, ast.ImportFrom):
            base = '.' * node.level + (node.module or '')
            if node.level:
                try:
                    base = resolve_name(base, package)
                except ImportError:
                    report(node.lineno, base, 'relative import outside hermes_upgrade')
                    continue
            for item in node.names:
                full = f'{base}.{item.name}'
                aliases[item.asname or item.name] = full
                # Account for both `from module import symbol` and `from parent import module`.
                target(node.lineno, full if migration and item.name != '*' else base)

    for node in nodes:
        if isinstance(node, ast.Call):
            name = dotted(node.func)
            if name in {'importlib.import_module', '__import__', 'builtins.__import__'}:
                arg = next(iter(node.args), next((k.value for k in node.keywords if k.arg == 'name'), None))
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    target(node.lineno, arg.value)
                else:
                    report(node.lineno, name, 'dynamic import needs a literal module')
            parent, _, method = name.rpartition('.')
            if parent == 'sys.path' and method in MUTATORS:
                report(node.lineno, name, 'sys.path mutation')
        elif (isinstance(node, (ast.Attribute, ast.Subscript, ast.Name))
              and isinstance(node.ctx, (ast.Store, ast.Del))
              and dotted(node.value if isinstance(node, ast.Subscript) else node) == 'sys.path'):
            report(node.lineno, 'sys.path', 'sys.path mutation')
    return errors


def test_source_independence() -> None:
    allowed = allowed_modules()
    paths = (path for dirname in ('src', 'tests', 'tools') for path in sorted((ROOT / dirname).rglob('*.py')))
    errors = []
    for path in paths:
        # A test may import a helper module that sits next to it (pytest puts that directory on sys.path).
        in_tests = path.is_relative_to(ROOT / 'tests')
        siblings = {p.stem for p in path.parent.glob('*.py')} if in_tests else set()
        siblings.update({'harness'} if path.is_relative_to(ROOT / 'tests/lib') else ())
        siblings.update({'harness'} if path.is_relative_to(ROOT / 'tests/detect') else ())
        siblings.update({'harness'} if path.is_relative_to(ROOT / 'tests/cli') else ())
        if any(path.is_relative_to(ROOT / 'tests' / area) for area in ('passes', 'routines')):
            siblings.add('harness')
        errors += check(path.read_text(encoding='utf-8'), path, allowed | siblings)
    assert not errors, '\n' + '\n'.join(errors)


@pytest.mark.parametrize('snippet', [
    'import requests', 'from run_agent import Agent', 'from . import sibling',
    'import importlib as il; il.import_module(name)',
    'from importlib import import_module as load; load(name)',
    '__import__("hermes_cli")', '__import__(name=x)', 'import sys as s; s.path.insert(0, ".")',
    'sys.path.append(".")', 'sys.path.extend([])', 'sys.path = []', 'sys.path[:] = []', 'sys.path += []',
])
def test_checker_rejects(snippet: str) -> None:
    assert check(snippet, ROOT / 'tests' / 'probe.py', allowed_modules())


def test_migration_boundaries() -> None:
    path = PACKAGE / 'migrations' / 'm_example' / 'step.py'
    for snippet in ('from ..m_other import step', 'import hermes_upgrade.engine.txn',
                    'from hermes_upgrade.engine import txn', 'from ... import migrations'):
        assert check(snippet, path, allowed_modules())
    for snippet in ('from . import helper', 'from ...engine.api import Step',
                    'from hermes_upgrade.lib import yamlio', 'import sys', 'import ruamel.yaml'):
        assert not check(snippet, path, allowed_modules())


def test_standalone_lock_policy() -> None:
    # uv takes resolver settings from the nearest [tool.uv]; without one here a copy outside the
    # Hermes checkout sees a different policy than the lock records and re-resolves (offline: fails).
    with (ROOT / 'pyproject.toml').open('rb') as file:
        policy = tomllib.load(file)['tool']['uv']
    with (ROOT / 'uv.lock').open('rb') as file:
        options = tomllib.load(file).get('options', {})
    days = re.fullmatch(r'(\d+) days?', policy['exclude-newer'])
    assert days, policy['exclude-newer']
    assert options.get('exclude-newer-span') == f'P{days[1]}D'
    assert options.get('exclude-newer-package', {}) == policy.get('exclude-newer-package', {})


SPAWN_EVENTS = frozenset({
    'subprocess.Popen', 'os.system', 'os.popen', 'os.fork', 'os.forkpty', 'os.startfile',
    '_winapi.CreateProcess', 'pty.spawn',
})


def test_isolated_imports(tmp_path: Path) -> None:
    modules = []
    for path in sorted(PACKAGE.rglob('*.py')):
        parts = path.relative_to(SRC).with_suffix('').parts
        modules.append('.'.join(parts[:-1] if parts[-1] == '__init__' else parts))
    # -S also prevents editable-install .pth hooks from bringing the checkout back.
    # Preserve the isolated interpreter's own stdlib/dynload entries, then add only our two roots.
    import sysconfig

    dependencies = {sysconfig.get_path('purelib'), sysconfig.get_path('platlib')}
    # Importing must not try to start a process (platform.architecture() runs `file`, for one).
    # The hook records attempts, so a caller that catches the failure is still caught here.
    script = (
        'import sys\nspawned = []\n'
        'def audit(event, args):\n'
        '    if event in SPAWN or event.startswith(("os.exec", "os.spawn", "os.posix_spawn")):\n'
        '        spawned.append((event, repr(args[:2])[:200]))  # program and argv; never the environment\n'
        f'SPAWN = {sorted(SPAWN_EVENTS)!r}\nsys.addaudithook(audit)\n'
        f'sys.path[:0] = {[str(SRC)]!r}\nsys.path.extend({sorted(dependencies)!r})\n'
    )
    script += '\n'.join(f'import {module}' for module in modules)
    script += '\nassert not spawned, spawned\n'
    # -B: -I ignores PYTHONDONTWRITEBYTECODE, and this test must not write into the source tree.
    result = subprocess.run([sys.executable, '-I', '-B', '-W', 'error', '-S', '-c', script],
                            cwd=tmp_path, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
