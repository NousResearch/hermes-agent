#!/usr/bin/env python3
"""Block new chat diagnostics that bypass display.suppress_warning_notifications.

Like check_profile_scope_patterns.py, judge changed source/sink lines, not legacy
violations. AST provenance follows constants (including static imports), local
aliases and helper returns, string concatenation, f-strings and format calls. This is not a general inter-module
call graph or an i18n-key classifier. Tool JSON results and terminal output are not
chat sinks. Returns in gateway/platform adapters and named reply/response handlers
are replies; explicit send/send_message/edit_message/_send_* calls are sinks in all
scanned packages. Classification belongs to producers, never runtime glyph matching.

Use emit_warning, warning_text, DiagnosticText or present_notification, or a
warning_notifications_enabled gate that dominates the sink. Requested results use
an inline '# warning-policy: requested-outcome <reason>' on the sink or literal.

    python scripts/check_warning_notices.py --base origin/main [--head HEAD]
    python scripts/check_warning_notices.py --files gateway/example.py
    python scripts/check_warning_notices.py --all --json inventory.json
"""
from __future__ import annotations

import argparse
import ast
import difflib
import io
import json
import re
import subprocess
import sys
import tokenize
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if __name__ == '__main__':
    sys.path.insert(0, str(ROOT))

from scripts.code_health import gitio


def _default_base(root: Path, head: str | None) -> str:
    # An index snapshot is a tree: derive its merge base from HEAD, but scan the tree itself.
    tip = gitio.commit_or_none(root, head) if head else None
    return gitio.default_base(root, tip or 'HEAD')


FIX_HINT = ('Use emit_warning / warning_text, DiagnosticText / present_notification, or gate the reply '
            'with warning_notifications_enabled(event.source.platform); for a requested result use '
            '# warning-policy: requested-outcome <reason>.')
CONTROLLED = frozenset({'emit_warning', 'emit_media_warning', 'warning_text', 'DiagnosticText',
                       'TerminalFailureText', 'render_notification', 'present_notification'})
MARKER = re.compile(r'#\s*warning-policy:\s*requested-outcome\b(.*)')
# ⏳ is also progress, so require refusal language. ⏸ is a paused-FIFO diagnostic.
GLYPHS = ('⚠', '❌', '🚫', '⛔', '⏸')
REFUSAL = re.compile(r'too many|refus|reject|cannot|can.t|unable|not (?:saved|accepted)|queue.{0,12}full', re.IGNORECASE)


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    rule: str
    function: str
    text: str
    source_lines: tuple[tuple[str, int], ...] = ()


def lint_path(rel: str) -> bool:
    parts = Path(rel).parts
    return (rel.endswith('.py') and bool(parts) and parts[0] in
            {'gateway', 'agent', 'cron', 'tools', 'plugins'} and not
            {'tests', '__pycache__', 'node_modules', '.venv', 'venv'}.intersection(parts)
            and rel != 'gateway/host_attach.py'  # startup verdicts printed by the CLI, not chat
            and not Path(rel).name.startswith('test_'))


def _name(node: ast.AST) -> str:
    return node.id if isinstance(node, ast.Name) else getattr(node, 'attr', '')


def _span(node: ast.AST) -> set[int]:
    start = getattr(node, 'lineno', 0)
    return set(range(start, (getattr(node, 'end_lineno', start) or start) + 1))


def _warning(text: str) -> bool:
    text = text.lstrip()
    return text.startswith(GLYPHS) or (text.startswith('⏳') and bool(REFUSAL.search(text)))


class Scanner:
    """Small, conservative intra-function provenance analysis, with lexical policy gates."""

    def __init__(self, rel: str, text: str, reader=None, depth=0):
        self.rel, self.text = rel, text
        self.reader, self.depth = reader, depth
        self.tree = ast.parse(text)
        self.parents = {child: parent for parent in ast.walk(self.tree) for child in ast.iter_child_nodes(parent)}
        self.owners = {}
        self.imports = {}
        for statement in ast.walk(self.tree):
            if isinstance(statement, ast.ImportFrom):
                for alias in statement.names:
                    if alias.name.isupper():
                        self.imports.setdefault(alias.asname or alias.name, []).append((statement, alias.name))
        self.functions = {n.name: n for n in self.tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        self.helper_calls = {n.func.id for n in ast.walk(self.tree) if isinstance(n, ast.Call)
                             and isinstance(n.func, ast.Name) and n.func.id in self.functions}
        self.references = {}
        self.definitions = Counter()
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Name):
                self.references.setdefault(node.id, []).append(node)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self.definitions[node.name] += 1
            if isinstance(node, ast.arg):
                self.definitions[node.arg] += 1
        self.arguments = {}
        self.markers = {}
        line_tokens: dict[int, list[str]] = {}
        for token in tokenize.generate_tokens(io.StringIO(text).readline):
            if token.type == tokenize.COMMENT and (match := MARKER.search(token.string)):
                self.markers[token.start[0]] = match.group(1).strip()
            elif token.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT,
                                    tokenize.COMMENT, tokenize.ENDMARKER):
                line_tokens.setdefault(token.start[0], []).append(token.string)
        # Lines holding nothing but closing delimiters: a marker there belongs to the enclosing sink.
        self.delimiter_lines = {line for line, toks in line_tokens.items() if set(toks) <= {')', ']', '}', ','}}
        self.source_markers = {rel: self.markers}
        self.assignments = [n for n in ast.walk(self.tree) if isinstance(n, (ast.Assign, ast.AnnAssign))]
        self.named_assignments = {}
        for assignment in self.assignments:
            targets = assignment.targets if isinstance(assignment, ast.Assign) else [assignment.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    self.named_assignments.setdefault(target.id, []).append(assignment)

    def owner(self, node):
        original = node
        if original in self.owners:
            return self.owners[original]
        while node in self.parents:
            node = self.parents[node]
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                self.owners[original] = node
                return node
        self.owners[original] = self.tree
        return self.tree

    def bindings(self, node: ast.Name):
        owner = self.owner(node)
        candidates = self.named_assignments.get(node.id, [])
        # A local declaration (or parameter) shadows the module name. Only a
        # dominating, straight-line assignment kills earlier provenance; a
        # conditional assignment leaves the other reaching path intact.
        local = [a for a in candidates if self.owner(a) is owner]
        parameters = getattr(getattr(owner, 'args', None), 'args', [])
        if any(arg.arg == node.id for arg in parameters) or local:
            candidates = local
        else:
            candidates = [a for a in candidates if self.owner(a) is self.tree]
        values = []
        for assignment in sorted(candidates, key=lambda a: a.lineno):
            scope = self.owner(assignment)
            if scope is owner and assignment.lineno >= node.lineno:
                continue
            if self.parents[assignment] is scope:
                values = [assignment.value]
            else:
                values.append(assignment.value)
        # A warning constructed only on the enabled path cannot reach a later
        # unconditional sink while muted. Keep any earlier ungated reaching value.
        yield from (value for value in values if not self.gated(value))

    def imported_strings(self, node, seen):
        if self.reader is None or self.depth >= 4:
            return []
        for statement, name in self.imports.get(node.id, []):
            if self.owner(statement) not in (self.tree, self.owner(node)):
                continue
            prefix = list(Path(self.rel).parts[:-statement.level]) if statement.level else []
            parts = prefix + (statement.module or '').split('.')
            module = '/'.join(part for part in parts if part)
            for rel in (module + '.py', module + '/__init__.py'):
                source = self.reader(rel) if lint_path(rel) else None
                if source is not None:
                    external = Scanner(rel, source, self.reader, self.depth + 1)
                    target = ast.Name(id=name, ctx=ast.Load(), lineno=10**9)
                    result = external.strings(target, seen)
                    self.source_markers.update(external.source_markers)
                    return result
        return []

    def strings(self, node: ast.AST | None, seen=frozenset()) -> list[tuple[str, set[tuple[str, int]]]]:
        if node is None or id(node) in seen:
            return []
        seen = seen | {id(node)}
        if isinstance(node, ast.Await):
            return self.strings(node.value, seen)
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return [(node.value, {(self.rel, line) for line in _span(node)})]
        if isinstance(node, ast.Name):
            argument = self.arguments.get((self.owner(node), node.id))
            if argument is not None:
                return self.strings(argument, seen)
            values = list(self.bindings(node))
            return ([item for value in values for item in self.strings(value, seen)] if values
                    else self.imported_strings(node, seen))
        if isinstance(node, ast.JoinedStr):
            # Only the prefix can establish a warning, not a quoted glyph later in a result.
            if not node.values:
                return []
            first = node.values[0]
            if isinstance(first, ast.FormattedValue):
                return self.strings(first.value, seen)
            suffix = ''.join(v.value for v in node.values[1:] if isinstance(v, ast.Constant) and isinstance(v.value, str))
            return [(s + suffix, lines | {(self.rel, line) for line in _span(node)})
                    for s, lines in self.strings(first, seen)]
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mod)):
            return self.strings(node.left, seen)
        if isinstance(node, ast.IfExp):
            return self.strings(node.body, seen) + self.strings(node.orelse, seen)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'format':
            return self.strings(node.func.value, seen)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in self.functions:
            return self.helper_strings(node, seen)
        if isinstance(node, ast.Call) and _name(node.func) not in CONTROLLED | {'dict', 'dumps'}:
            return [item for arg in [*node.args, *(k.value for k in node.keywords)]
                    for item in self.strings(arg, seen)]
        # Controlled wrappers stop provenance; structured tool/JSON results are
        # not chat replies. An arbitrary decoration helper is not a policy gate.
        return []

    def helper_strings(self, node, seen):
        function = self.functions[node.func.id]
        parameters = [*function.args.posonlyargs, *function.args.args]
        arguments = {(function, arg.arg): value for arg, value in zip(parameters, node.args)}
        arguments.update({(function, kw.arg): kw.value for kw in node.keywords if kw.arg})
        previous = self.arguments
        self.arguments = {**previous, **arguments}
        try:
            return [item for ret in ast.walk(function) if isinstance(ret, ast.Return)
                    and self.owner(ret) is function and not self.gated(ret)
                    for item in self.strings(ret.value, seen)]
        finally:
            self.arguments = previous

    def ancestors(self, node):
        while node in self.parents:
            node = self.parents[node]
            yield node

    @staticmethod
    def gate(test):
        if isinstance(test, ast.Call) and _name(test.func) in {'warning_notifications_enabled', 'warning_text'}:
            return True
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            value = Scanner.gate(test.operand)
            return None if value is None else not value
        return None

    def gated(self, node):
        child = node
        for parent in self.ancestors(node):
            if isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                break
            if isinstance(parent, ast.If):
                gate = self.gate(parent.test)
                if (gate is True and child in parent.body) or (gate is False and child in parent.orelse):
                    return True
            child = parent
        # A negative early-exit guard dominates following siblings, including a
        # return nested in a subsequent try/if. A mere policy call never does.
        child = node
        for parent in self.ancestors(node):
            for field in ('body', 'orelse', 'finalbody'):
                siblings = getattr(parent, field, [])
                if not isinstance(siblings, list) or child not in siblings:
                    continue
                for prior in siblings[:siblings.index(child)]:
                    if (isinstance(prior, ast.If) and self.gate(prior.test) is False and
                            prior.body and isinstance(prior.body[-1], (ast.Return, ast.Raise))):
                        return True
            if isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                break
            child = parent
        return False

    def reply_return(self, node):
        function = self.owner(node)
        if function is self.tree:
            return False
        name = getattr(function, 'name', '')
        if name in self.helper_calls:
            return False  # follow helper results to their callers, not the copy builder
        if 'reply' not in name and 'response' not in name and (name.startswith('format_') or name.startswith('_format_')):
            return False  # pure formatters are not presentation sinks; their callers own policy
        return (self.rel.startswith(('gateway/', 'plugins/platforms/')) or
                any(word in name for word in ('reply', 'response')) or name.startswith('_handle_'))

    def presenter_callback(self, callback):
        """Only a deferred first argument is protected, never evaluated arguments."""
        parent = self.parents.get(callback)
        if isinstance(parent, ast.keyword):
            call = self.parents.get(parent)
        else:
            call = parent
        if not isinstance(call, ast.Call) or _name(call.func) not in {'present_notification', 'render_notification'}:
            return False
        keyword = 'present' if _name(call.func) == 'present_notification' else 'render'
        if not ((call.args and call.args[0] is callback) or
                (isinstance(parent, ast.keyword) and parent.arg == keyword)):
            return False
        for kw in call.keywords:
            if kw.arg == 'diagnostic':
                try:
                    if not ast.literal_eval(kw.value):
                        return False
                except (ValueError, TypeError):
                    pass  # Dynamic classification is outside this bounded guard.
        return True

    def deferred_by_presenter(self, sink):
        callback = self.owner(sink)
        if not isinstance(callback, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            return False
        child = sink
        while self.parents.get(child) is not callback:
            child = self.parents[child]
        # Defaults and decorators run while defining the callback, before policy.
        body = [callback.body] if isinstance(callback, ast.Lambda) else callback.body
        if child not in body:
            return False
        if isinstance(callback, ast.Lambda):
            return self.presenter_callback(callback)
        if isinstance(callback, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # Every reference must defer the callback through policy. An ordinary
            # call/escape elsewhere means its body cannot be globally exempted.
            references = self.references.get(callback.name, [])
            # Fail closed on ambiguous/shadowed names rather than exempting an
            # unrelated function that happens to have the callback's spelling.
            return (self.definitions[callback.name] == 1 and bool(references) and
                    all(isinstance(n.ctx, ast.Load) and self.presenter_callback(n) for n in references))
        return False

    def sinks(self):
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Return) and self.reply_return(node):
                yield node, [node.value]
            if isinstance(node, ast.Call):
                name = _name(node.func)
                if name in {'send', 'send_message', 'edit_message'} or (name.startswith('_send_') and name != '_send_reaction'):
                    yield node, [*node.args, *(k.value for k in node.keywords)]

    def closing_marker(self, sink: ast.AST) -> bool:
        """A marker after a multiline sink's closing delimiter classifies the whole sink. Only a line
        holding nothing but closing delimiters qualifies: a marker sharing its line with any
        alternative (a literal or a name resolved elsewhere) stays with that alternative."""
        end = getattr(sink, 'end_lineno', None)
        return bool(end and end != getattr(sink, 'lineno', end) and self.markers.get(end)
                    and end in self.delimiter_lines)

    def collect(self) -> list[Finding]:
        findings = [Finding(self.rel, line, 'WP002', '', 'requested-outcome marker needs a reason')
                    for line, reason in self.markers.items() if not reason]
        for sink, values in self.sinks():
            if self.gated(sink) or self.deferred_by_presenter(sink):
                continue
            if self.markers.get(sink.lineno) or self.closing_marker(sink):
                continue
            # A requested result on one path cannot waive another warning path.
            sources = [(s, lines) for v in values for s, lines in self.strings(v) if _warning(s)
                       and not any(self.source_markers.get(path, {}).get(line) for path, line in lines)]
            if not sources:
                continue
            source_lines = {(self.rel, line) for line in _span(sink)}.union(*(lines for _, lines in sources))
            findings.append(Finding(self.rel, sink.lineno, 'WP001', getattr(self.owner(sink), 'name', ''),
                                    sources[0][0][:200], tuple(sorted(source_lines))))
        return sorted(findings, key=lambda f: (f.line, f.rule))


def scan_text(rel: str, text: str, lines: set[int] | None = None, *, reader=None) -> list[Finding]:
    if not lint_path(rel):
        return []
    findings = Scanner(rel, text, reader).collect()
    return [f for f in findings if lines is None or
            ({line for path, line in f.source_lines if path == rel} | {f.line}) & lines]


def _git(root: Path, *args: str) -> str:
    return subprocess.run(['git', *args], cwd=root, check=True, capture_output=True,
                          text=True, encoding='utf-8', timeout=30).stdout


def source_reader(root: Path, rev: str | None):
    cache = {}

    def read(rel):
        if rel not in cache:
            if rev:
                result = subprocess.run(['git', 'show', f'{rev}:{rel}'], cwd=root, capture_output=True,
                                        text=True, encoding='utf-8', check=False, timeout=30)
                cache[rel] = result.stdout if result.returncode == 0 else None
            else:
                path = root / rel
                cache[rel] = path.read_text(encoding='utf-8-sig') if path.is_file() else None
        return cache[rel]
    return read


def source_paths(root: Path, rev: str | None):
    args = ('ls-tree', '-r', '--name-only', rev) if rev else ('ls-files', '*.py')
    return {rel for rel in _git(root, *args).splitlines() if lint_path(rel)}


def diff_findings(root: Path, base: str, head: str | None) -> list[Finding]:
    findings = []
    # --no-renames judges a moved producer as new delivery code, not a silent exemption.
    changed = {rel for rel in _git(root, 'diff', '--name-only', '--no-renames', base,
                                  *([head] if head else []), '--').splitlines() if lint_path(rel)}
    if not changed:
        return []
    before_read, after_read = source_reader(root, base), source_reader(root, head)
    # Compare sink fingerprints in both trees: changing only an imported constant
    # or a helper's gate must not evade the guard through an untouched caller.
    for rel in sorted(source_paths(root, base) | source_paths(root, head)):
        after = after_read(rel)
        if after is None:
            continue
        before = before_read(rel) or ''
        added = {j + 1 for tag, _, _, j1, j2 in difflib.SequenceMatcher(
            None, before.splitlines(), after.splitlines(), autojunk=False).get_opcodes()
                 if tag in {'insert', 'replace'} for j in range(j1, j2)}
        # Also catch removal of a gate/waiver: that can introduce a new unguarded
        # sink without changing the sink line itself. Ignore mere line-number shifts.
        old = Counter((f.rule, f.function, f.text) for f in scan_text(rel, before, reader=before_read))
        touched = scan_text(rel, after, added, reader=after_read) if rel in changed else []
        for finding in scan_text(rel, after, reader=after_read):
            key = finding.rule, finding.function, finding.text
            if finding in touched or old[key] == 0:
                findings.append(finding)
            old[key] -= 1
    return findings


def main(argv: list[str] | None = None, *, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--base', help='base revision (default: merge base with origin/main or main)')
    parser.add_argument('--head', default=None, help='head ref (default: working tree)')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--files', nargs='+', help='scan whole files instead of a diff')
    mode.add_argument('--all', action='store_true', help='inventory every current sink, including legacy debt')
    parser.add_argument('--json', help='also write findings as JSON')
    args = parser.parse_args(argv)
    try:
        if args.files or args.all:
            paths = args.files or sorted(source_paths(root, args.head))
            reader = source_reader(root, args.head)
            findings = [f for rel in paths if lint_path(rel)
                        for f in scan_text(rel, reader(rel) or '', reader=reader)]
        else:
            base = args.base if args.base is not None else _default_base(root, args.head)
            findings = diff_findings(root, base, args.head)
    except (OSError, SyntaxError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f'warning-policy: scan failed: {exc}')
        return 2
    if args.json:
        Path(args.json).write_text(json.dumps([asdict(f) for f in findings], indent=2) + '\n', encoding='utf-8')
    print(f'warning-policy: {len(findings)} finding(s)')
    for finding in findings:
        print(f'{finding.path}:{finding.line}  {finding.rule}  {finding.text}')
        print(f'    hint: {FIX_HINT}')
    return int(bool(findings))


if __name__ == '__main__':
    raise SystemExit(main())
