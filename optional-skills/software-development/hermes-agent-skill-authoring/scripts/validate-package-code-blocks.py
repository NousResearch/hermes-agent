#!/usr/bin/env python3
"""Statically validate a skill package's code blocks against the live library.

A package that teaches a library API states the current API in a top-level note
and demonstrates it in the fenced code blocks under references/. Those blocks
are rewritten BY HAND, and a hand-rewritten block survives review whenever it
merely PARSES -- while it may still name a constructor that does not exist,
pass an argument the constructor rejects, or call a backend that cannot do
what the example demonstrates.

This validator parses every fenced PYTHON block in a package and resolves the
library calls in it against the ACTUALLY INSTALLED library, so a removed
symbol becomes a finding rather than something a reader discovers at runtime.

Only blocks explicitly tagged `python` are validated; a block tagged `bash` or
`json` is counted as SKIPPED, never parsed as Python, because a YAML or JSON
block can parse as a Python expression and produce nonsense findings.

Resolution specs -- the two forms take their parts in OPPOSITE order:
    --root-attr ALIAS:MODULE     calls of the form ALIAS.Name(...) are resolved
                                  against MODULE.Name; ALIAS defaults to the
                                  last component of MODULE.
    --callable MODULE:FUNC       calls of the form FUNC(...) are resolved
                                  against MODULE.FUNC.

Both are repeatable. An example:

    validate-package-code-blocks.py --package mlops/inference/guidance \\
        --root-attr models:guidance.models \\
        --callable guidance.library:gen

Usage:
    validate-package-code-blocks.py --package DIR [resolution specs]
    validate-package-code-blocks.py --package DIR --strict
    validate-package-code-blocks.py --package DIR --json
    validate-package-code-blocks.py --self-test

Exit codes: 0 = no findings and at least one call resolved
            1 = findings reported
            2 = usage error
"""

from __future__ import annotations

import argparse
import ast
import importlib
import inspect
import json
import os
import re
import sys
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

FENCE_RE = re.compile(r"^\s*(```|~~~)(.*)$")
PYTHON_LANGS = ("python", "py", "python3")


@dataclass
class Finding:
    file: str
    line: int
    kind: str
    severity: str
    detail: str


@dataclass
class RootAlias:
    alias: str
    module_path: str
    obj: Any


@dataclass
class Report:
    package: str
    blocks_parsed: int = 0
    blocks_skipped: int = 0
    calls_resolved: int = 0
    findings: list[Finding] = field(default_factory=list)

    @property
    def errors(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "error"]


def iter_code_blocks(lines: list[str]) -> list[tuple[int, int, str]]:
    """Return (first, last, info-string) for each fenced block, 0-based indexes.

    The info string is the text after the opening fence -- ``python``,
    ``bash``, ``json`` and so on. It is what decides whether a block is
    Python at all, so it is captured rather than inferred.
    """
    blocks: list[tuple[int, int, str]] = []
    fence: Optional[str] = None
    info = ""
    start = 0
    for i, line in enumerate(lines):
        m = FENCE_RE.match(line)
        if fence is None:
            if m:
                fence = m.group(1)
                info = m.group(2).strip()
                start = i + 1
        elif m and m.group(1) == fence:
            blocks.append((start, i - 1, info))
            fence = None
            info = ""
    if fence is not None:
        blocks.append((start, len(lines) - 1, info))
    return blocks


def is_python_block(info: str) -> bool:
    """True when the fence's info string marks the block as Python."""
    lang = info.strip().split()[0].lower() if info.strip() else ""
    return lang in PYTHON_LANGS


def resolve_root(spec: str) -> RootAlias:
    """Resolve ALIAS:MODULE into the alias used in code and the module object."""
    if ":" in spec:
        alias, module_path = spec.split(":", 1)
    else:
        module_path = spec
        alias = module_path.rsplit(".", 1)[-1]
    return RootAlias(
        alias=alias,
        module_path=module_path,
        obj=importlib.import_module(module_path),
    )


def resolve_callable(spec: str) -> tuple[str, Any]:
    """Resolve MODULE:FUNC into (name-used-in-code, function object)."""
    module_path, _, name = spec.rpartition(":")
    if not module_path or not name:
        raise ValueError(f"callable spec needs MODULE:FUNC, got {spec!r}")
    return name, getattr(importlib.import_module(module_path), name)


def _signature(obj: Any) -> Optional[inspect.Signature]:
    """Signature of a callable, or of a class WITHOUT its `self` parameter.

    A CLASS is inspected through its own `__init__`, not through
    `inspect.signature(cls)`: when the class has a metaclass that defines
    `__call__` -- DSPy's module classes are built that way -- `inspect`
    follows the METACLASS and reports `(*args, **kwargs)`, so every keyword
    on the call reads as a forwarded kwarg.  A class that defines no
    constructor of its own has no signature to check and yields None.
    """
    try:
        if inspect.isclass(obj):
            init = obj.__init__
            if init is object.__init__:
                return None
            params = list(inspect.signature(init).parameters.values())
            if params and params[0].name in ("self", "cls"):
                params = params[1:]
            return inspect.Signature(params)
        return inspect.signature(obj)
    except (TypeError, ValueError):
        return None


def _call_findings(
    label: str,
    obj: Any,
    node: ast.Call,
    file_label: str,
    file_line: int,
) -> list[Finding]:
    """Check one resolved call against the resolved callable's real signature."""
    findings: list[Finding] = []
    sig = _signature(obj)
    if sig is None:
        return findings

    # A DECORATED function reports the WRAPPED function's signature, because
    # inspect.signature follows __wrapped__.  When the wrapped function is a
    # method that signature carries a leading `self` -- a parameter the
    # public decorator does not accept, so binding the call's first
    # positional against it makes a correct call look invalid.  A genuine
    # unbound method (no __wrapped__) does take the receiver positionally.
    params = list(sig.parameters.values())
    receiver = False
    if params and params[0].name in ("self", "cls"):
        receiver = getattr(obj, "__wrapped__", None) is None
        sig = sig.replace(parameters=params[1:])

    names = set(sig.parameters)
    accepts_var_kw = any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )

    supplied: dict[str, Any] = {}
    rejected = False
    for kw in node.keywords:
        if kw.arg is None:
            continue
        if kw.arg in names:
            supplied[kw.arg] = None
            continue
        if accepts_var_kw:
            findings.append(
                Finding(
                    file_label,
                    file_line,
                    "forwarded-kwarg",
                    "advisory",
                    f"{label}(...) forwards kwarg '{kw.arg}' onward -- verify the "
                    f"downstream constructor accepts it",
                )
            )
        else:
            rejected = True
            findings.append(
                Finding(
                    file_label,
                    file_line,
                    "rejects-kwarg",
                    "error",
                    f"{label}(...) rejects kwarg '{kw.arg}'",
                )
            )

    if rejected:
        # The call is already invalid; a second arity finding adds no facts.
        return findings

    try:
        sig.bind(*(node.args[1:] if receiver else node.args), **supplied)
    except TypeError as exc:
        findings.append(
            Finding(file_label, file_line, "invalid-call", "error", f"{label}(...) {exc}")
        )
    return findings


def _resolve_target(
    node: ast.Call,
    roots: dict[str, RootAlias],
    callables: dict[str, Any],
) -> Optional[tuple[str, Any, bool]]:
    """Resolve a call site to (label, object, exists)."""
    func = node.func
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        root = roots.get(func.value.id)
        if root is None:
            return None
        label = f"{func.value.id}.{func.attr}"
        # The name used in the code binds to whatever the module exports
        # under it: `from guidance import models` binds the SUBMODULE, and
        # `from transformers import AutoModelForCausalLM` binds the CLASS.
        # The attribute is therefore looked up on that binding first and on
        # the module itself second -- an alias equal to the module's own
        # basename IS the module, and is not re-resolved.
        candidates = []
        if root.alias != root.module_path.rsplit(".", 1)[-1]:
            bound = getattr(root.obj, root.alias, None)
            if bound is not None:
                candidates.append(bound)
        candidates.append(root.obj)
        for candidate in candidates:
            if hasattr(candidate, func.attr):
                return (label, getattr(candidate, func.attr), True)
        return (label, None, False)
    if isinstance(func, ast.Name) and func.id in callables:
        return (func.id, callables[func.id], True)
    return None


def _call_expr(source: str) -> ast.Call:
    """Parse `source` as a single call expression and return the call node.

    `ast.parse(...).body[0].value` is the short form, but `body[0]` is an
    `ast.stmt`, and only `ast.Expr` has a `.value` -- so the short form is a
    type error that happens to work at runtime.  Every caller needs a `Call`,
    so the narrowing is asserted once here instead of at each site.
    """
    module = ast.parse(source)
    statement = module.body[0]
    assert isinstance(statement, ast.Expr), statement
    call = statement.value
    assert isinstance(call, ast.Call), call
    return call


def validate_package(
    package_dir: str,
    roots: dict[str, RootAlias],
    callables: dict[str, Any],
    strict: bool = False,
) -> Report:
    """Parse every fenced python block and check its resolved library calls."""
    pkg = os.path.abspath(package_dir)
    if not os.path.isdir(pkg):
        raise SystemExit(f"not a directory: {pkg}")

    report = Report(package=pkg)
    for root, dirs, names in os.walk(pkg):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for name in sorted(names):
            if not name.endswith(".md"):
                continue
            path = os.path.join(root, name)
            rel = os.path.relpath(path, pkg)
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                lines = fh.read().splitlines()

            for first, last, info in iter_code_blocks(lines):
                if last < first:
                    continue
                if not is_python_block(info):
                    report.blocks_skipped += 1
                    continue
                code = "\n".join(lines[first : last + 1])
                if not code.strip():
                    continue
                report.blocks_parsed += 1
                _check_block(report, rel, first, code, roots, callables, strict)
    return report


def _check_block(
    report: Report,
    rel: str,
    first: int,
    code: str,
    roots: dict[str, RootAlias],
    callables: dict[str, Any],
    strict: bool,
) -> None:
    """Parse one code block and record the findings it produces."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return  # a syntax error is the parser's business, not ours

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        resolved = _resolve_target(node, roots, callables)
        if resolved is None:
            continue
        label, obj, exists = resolved
        report.calls_resolved += 1
        file_line = first + getattr(node, "lineno", 1)
        if not exists:
            report.findings.append(
                Finding(
                    rel,
                    file_line,
                    "does-not-exist",
                    "error",
                    f"{label} does not exist in the installed library",
                )
            )
            continue
        found = _call_findings(label, obj, node, rel, file_line)
        if strict:
            for f in found:
                if f.kind == "forwarded-kwarg":
                    f.severity = "error"
        report.findings.extend(found)


def render(report: Report) -> str:
    out = [
        f"package: {report.package}",
        f"blocks parsed: {report.blocks_parsed}   skipped (not python): "
        f"{report.blocks_skipped}   calls resolved: {report.calls_resolved}",
    ]
    if report.calls_resolved == 0:
        out.append(
            "WARNING: zero library calls resolved -- the resolution specs may not "
            "match the names used in the code blocks. A pass here proves nothing."
        )
    for f in report.findings:
        out.append(f"  {f.severity.upper():8s} {f.file}:{f.line}  [{f.kind}] {f.detail}")
    errors = len(report.errors)
    out.append(f"{errors} error(s), {len(report.findings) - errors} advisory")
    return "\n".join(out)


def self_test() -> int:
    """Verify the validator on a synthetic package built from stdlib calls."""
    import tempfile
    import textwrap

    # The two spec forms put their parts in OPPOSITE order. Pin the split
    # here, because a transposed --root-attr does not resolve to the wrong
    # object -- it imports the ALIAS as a module and dies with
    # "No module named '<alias>'", naming a module the code never mentions.
    probe = resolve_root("tw:textwrap")
    assert probe.alias == "tw", probe.alias
    assert probe.module_path == "textwrap", probe.module_path
    assert probe.obj.indent is textwrap.indent
    cname, cfn = resolve_callable("textwrap:indent")
    assert cname == "indent", cname
    assert cfn is textwrap.indent

    # A CLASS with a metaclass that defines __call__ must still be inspected
    # through its own constructor: inspect.signature(cls) follows the
    # METACLASS and reports (*args, **kwargs), which turns every keyword on
    # the call into a forwarded-kwarg advisory.
    class Meta(type):
        def __call__(cls, *args, **kwargs):
            return super().__call__(*args, **kwargs)

    class Widget(metaclass=Meta):
        def __init__(self, name: str, size: int = 1):
            self.name = name

    wsig = _signature(Widget)
    assert wsig is not None, "a class with a constructor has a signature"
    assert "self" not in wsig.parameters, wsig
    assert set(wsig.parameters) == {"name", "size"}, wsig
    assert "size" in wsig.parameters, wsig

    # a class that defines no constructor of its own has none to check
    class Bare:
        pass

    assert _signature(Bare) is None, _signature(Bare)

    # The name used in the code binds to whatever the module exports under it.
    # `from transformers import AutoModelForCausalLM` binds the CLASS, so
    # AutoModelForCausalLM.from_pretrained is a classmethod ON IT and not on
    # the module: resolving the attribute against the module alone reports
    # correct code as a symbol that does not exist.
    class Bound:
        @classmethod
        def build(cls, **kw):
            return cls()

    r_obj = {"Exported": RootAlias(alias="Exported", module_path="__probe__", obj=Bound)}
    n_obj = _call_expr("Exported.build(x=1)")
    resolved_obj = _resolve_target(n_obj, r_obj, {})
    assert resolved_obj is not None, "an attribute on the exported object must resolve"
    lab_obj, obj_obj, ex_obj = resolved_obj
    assert ex_obj, "an attribute on the exported object must resolve"
    assert lab_obj == "Exported.build", lab_obj
    assert obj_obj == Bound.build, obj_obj

    # A DECORATED function reports the wrapped function's signature, so a
    # wrapped METHOD drags in a leading `self` that the public contract does
    # not accept: binding the call's first positional against it would make
    # every correct call report a missing argument.
    import functools

    class _Recv:
        def method(self, value, flag=False):
            return value

    def _wrapped(self, value, flag=False):
        return value

    def _decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            return fn(_Recv(), *args, **kwargs)
        return wrapper

    decorated = _decorator(_wrapped)
    sig_dec = _signature(decorated)
    assert sig_dec is not None, sig_dec
    dnames = set(sig_dec.parameters)
    assert "self" in dnames, dnames
    node_dec = _call_expr("dec(1)")
    found_dec = _call_findings("dec", decorated, node_dec, "probe", 1)
    assert not found_dec, found_dec

    # an alias equal to the module's own basename IS the module
    r_mod = {"Bound": RootAlias(alias="Bound", module_path="Bound", obj=Bound)}
    n_mod = _call_expr("Bound.build(x=1)")
    resolved_mod = _resolve_target(n_mod, r_mod, {})
    assert resolved_mod is not None, "an attribute on the module must resolve"
    lab_mod, obj_mod, ex_mod = resolved_mod
    assert ex_mod, "an attribute on the module must resolve"
    assert lab_mod == "Bound.build", lab_mod
    assert obj_mod == Bound.build, obj_mod

    with tempfile.TemporaryDirectory() as tmp:
        pkg = os.path.join(tmp, "pkg")
        os.makedirs(os.path.join(pkg, "references"))
        with open(os.path.join(pkg, "references", "a.md"), "w", encoding="utf-8") as fh:
            fh.write(
                "```python\nimport textwrap\nr = textwrap.indent(\"x\", \"  \")\n```\n\n"
                "```python\nimport textwrap\nr = textwrap.indent(\"x\", \"  \", bogus=1)\n```\n\n"
                "```python\nimport textwrap\nr = textwrap.nope(\"x\")\n```\n\n"
                "```python\nimport textwrap\nr = textwrap.indent()\n```\n\n"
                "```python\nimport subprocess\np = subprocess.run([\"echo\", \"x\"], whatever=1)\n```\n\n"
                "```bash\nr = textwrap.nope(1)\n```\n\n"
                "```json\n{\"a\": 1}\n```\n"
            )

        roots = {"textwrap": resolve_root("textwrap:textwrap"),
                 "subprocess": resolve_root("subprocess:subprocess")}
        callables: dict[str, Any] = {}
        report = validate_package(pkg, roots, callables)

        # five python blocks; the bash and json blocks are SKIPPED, never parsed
        assert report.blocks_parsed == 5, report.blocks_parsed
        assert report.blocks_skipped == 2, report.blocks_skipped
        assert report.calls_resolved == 5, report.calls_resolved

        kinds = [f.kind for f in report.findings]
        assert kinds.count("rejects-kwarg") == 1, kinds
        assert kinds.count("does-not-exist") == 1, kinds
        assert kinds.count("invalid-call") == 1, kinds
        assert kinds.count("forwarded-kwarg") == 1, kinds
        # the forwarded kwarg is advisory by default, error under --strict
        assert len(report.errors) == 3, [f.detail for f in report.errors]
        strict_report = validate_package(pkg, roots, callables, strict=True)
        assert len(strict_report.errors) == 4, [f.detail for f in strict_report.errors]

        # a resolution spec that matches nothing resolves zero calls and must say so
        empty = validate_package(pkg, {"nomatch": resolve_root("json:json")}, {})
        assert empty.calls_resolved == 0, empty.calls_resolved
        assert "proves nothing" in render(empty)

    print("SELFTEST OK")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--package", help="package directory to validate")
    ap.add_argument(
        "--root-attr",
        action="append",
        default=[],
        help="ALIAS:MODULE -- calls ALIAS.Name(...) resolve against MODULE.Name",
    )
    ap.add_argument(
        "--callable",
        action="append",
        default=[],
        help="MODULE:FUNC -- calls FUNC(...) resolve against MODULE.FUNC",
    )
    ap.add_argument("--strict", action="store_true", help="treat advisories as errors")
    ap.add_argument("--json", action="store_true", help="emit JSON instead of text")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()
    if not args.package:
        ap.print_usage(sys.stderr)
        print("\n--package is required (or use --self-test)", file=sys.stderr)
        return 2

    roots: dict[str, RootAlias] = {}
    callables: dict[str, Any] = {}
    try:
        for spec in args.root_attr:
            root = resolve_root(spec)
            roots[root.alias] = root
        for spec in args.callable:
            name, fn = resolve_callable(spec)
            callables[name] = fn
    except (ImportError, AttributeError, ValueError) as exc:
        print(f"cannot resolve a resolution spec: {exc}", file=sys.stderr)
        return 2

    report = validate_package(args.package, roots, callables, strict=args.strict)
    if args.json:
        print(
            json.dumps(
                {
                    "package": report.package,
                    "blocks_parsed": report.blocks_parsed,
                    "blocks_skipped": report.blocks_skipped,
                    "calls_resolved": report.calls_resolved,
                    "findings": [asdict(f) for f in report.findings],
                },
                indent=2,
                sort_keys=True,
            )
        )
    else:
        print(render(report))

    if report.calls_resolved == 0:
        print("\nno library calls were resolved -- nothing was validated", file=sys.stderr)
        return 1
    return 1 if report.errors else 0


if __name__ == "__main__":
    sys.exit(main())
