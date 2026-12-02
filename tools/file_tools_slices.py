"""Pure source slicing helpers for read_file map and symbol-window modes."""

import ast
import re
from dataclasses import dataclass
from pathlib import Path

MAP_MAX_CHARS = 4_000
MAP_PREVIEW_LINES = 40
WINDOW_CONTEXT_LINES = 120
_MARKDOWN_EXTENSIONS = {".md", ".markdown", ".mdown", ".mkd"}


@dataclass(frozen=True)
class SourceSymbol:
    name: str
    qualname: str
    signature: str
    start: int
    end: int
    depth: int


def _type_params(node: ast.AST) -> str:
    params = getattr(node, "type_params", ())
    return f"[{', '.join(ast.unparse(param) for param in params)}]" if params else ""


def _python_signature(node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    type_params = _type_params(node)
    if isinstance(node, ast.ClassDef):
        bases = [ast.unparse(base) for base in node.bases]
        bases.extend(
            f"{keyword.arg}={ast.unparse(keyword.value)}" if keyword.arg else f"**{ast.unparse(keyword.value)}"
            for keyword in node.keywords)
        suffix = f"({', '.join(bases)})" if bases else ""
        return f"class {node.name}{type_params}{suffix}"

    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    signature = f"{prefix} {node.name}{type_params}({ast.unparse(node.args)})"
    if node.returns is not None:
        signature += f" -> {ast.unparse(node.returns)}"
    return signature


def _python_symbols(content: str) -> list[SourceSymbol]:
    tree = ast.parse(content)
    symbols: list[SourceSymbol] = []

    class SymbolVisitor(ast.NodeVisitor):
        def __init__(self):
            self.scope: list[str] = []

        def _visit_symbol(self, node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            qualname = ".".join((*self.scope, node.name))
            symbols.append(SourceSymbol(
                name=node.name,
                qualname=qualname,
                signature=_python_signature(node),
                start=node.lineno,
                end=getattr(node, "end_lineno", None) or node.lineno,
                depth=len(self.scope),
            ))
            self.scope.append(node.name)
            self.generic_visit(node)
            self.scope.pop()

        def visit_ClassDef(self, node: ast.ClassDef):
            self._visit_symbol(node)

        def visit_FunctionDef(self, node: ast.FunctionDef):
            self._visit_symbol(node)

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef):
            self._visit_symbol(node)

    SymbolVisitor().visit(tree)
    return symbols


def _markdown_symbols(lines: list[str]) -> list[SourceSymbol]:
    headings: list[tuple[str, int, int]] = []
    fence: str | None = None
    for index, line in enumerate(lines):
        fence_match = re.match(r"^\s*(`{3,}|~{3,})", line)
        if fence_match:
            marker = fence_match.group(1)[0]
            if fence is None:
                fence = marker
            elif marker == fence:
                fence = None
            continue
        if fence is not None:
            continue
        atx = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if atx:
            headings.append((atx.group(2).strip(), index + 1, len(atx.group(1))))
            continue
        if index and re.match(r"^\s*(=+|-+)\s*$", line) and lines[index - 1].strip():
            headings.append((lines[index - 1].strip(), index, 1 if "=" in line else 2))

    symbols: list[SourceSymbol] = []
    for index, (title, start, level) in enumerate(headings):
        end = len(lines)
        for _, candidate_start, candidate_level in headings[index + 1:]:
            if candidate_level <= level:
                end = candidate_start - 1
                break
        symbols.append(SourceSymbol(
            name=title,
            qualname=title,
            signature=f"{'#' * level} {title}",
            start=start,
            end=max(start, end),
            depth=level - 1,
        ))
    return symbols


def source_symbols(path: str, content: str, lines: list[str] | None = None) -> list[SourceSymbol]:
    suffix = Path(path).suffix.lower()
    if suffix in {".py", ".pyi"}:
        return _python_symbols(content)
    if suffix in _MARKDOWN_EXTENSIONS:
        return _markdown_symbols(lines if lines is not None else content.splitlines())
    return []


def available_symbol_names(symbols: list[SourceSymbol], limit: int = 10) -> list[str]:
    names: list[str] = []
    for symbol in symbols:
        if symbol.qualname not in names:
            names.append(symbol.qualname)
        if len(names) == limit:
            break
    return names


def _cap_map(rendered: str) -> tuple[str, bool]:
    if len(rendered) <= MAP_MAX_CHARS:
        return rendered, False
    boundary = rendered.rfind("\n", 0, MAP_MAX_CHARS + 1)
    if boundary <= 0:
        return rendered[:MAP_MAX_CHARS], True
    return rendered[:boundary], True


def build_file_map(path: str, content: str) -> tuple[str, int, bool]:
    """Return ``(numbered map, total lines, truncated)`` for one text file."""
    lines = content.splitlines()
    suffix = Path(path).suffix.lower()
    if suffix in {".py", ".pyi"}:
        entries = [
            f"{symbol.start}|{'  ' * symbol.depth}{symbol.signature}"
            for symbol in source_symbols(path, content, lines)
        ]
        preview_truncated = False
    elif suffix in _MARKDOWN_EXTENSIONS:
        entries = [
            f"{symbol.start}|{symbol.signature}"
            for symbol in source_symbols(path, content, lines)
        ]
        preview_truncated = False
    else:
        entries = [f"{index}|{line}" for index, line in enumerate(lines[:MAP_PREVIEW_LINES], start=1)]
        preview_truncated = len(lines) > MAP_PREVIEW_LINES

    rendered, budget_truncated = _cap_map("\n".join(entries))
    return rendered, len(lines), preview_truncated or budget_truncated


def build_symbol_window(path: str, content: str, symbol_name: str) -> tuple[SourceSymbol | None, str, int, int, int]:
    """Return symbol metadata and a numbered full-body window with 120 context lines."""
    lines = content.splitlines()
    symbols = source_symbols(path, content, lines)
    symbol = next(
        (item for item in symbols if symbol_name in {item.name, item.qualname}),
        None,
    )
    if symbol is None:
        return None, "", len(lines), 0, 0

    start_line = max(1, symbol.start - WINDOW_CONTEXT_LINES)
    end_line = min(len(lines), symbol.end + WINDOW_CONTEXT_LINES)
    rendered = "\n".join(
        f"{line_no}|{line}"
        for line_no, line in enumerate(lines[start_line - 1:end_line], start=start_line)
    )
    return symbol, rendered, len(lines), start_line, end_line
