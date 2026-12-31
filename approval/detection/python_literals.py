"""String literals of an inline Python script that only name something (#181085).

``python3 - <<'EOF'`` bodies stay on the hardline floor because Python can start a shell. The floor reads
them as shell, though, where ``(`` opens a subshell and quotes are dropped, so ``open("Shutdown
Schedule.xlsx")`` looks like the command ``shutdown``. :func:`mask_power_words` parses the body as Python
and masks the power verb inside literals the script cannot run. When in doubt the command is returned
unchanged and the refusal stands: the body does not parse, the script names a way to start a process, the
literal is written to a file or stream, or the script's output goes anywhere but the terminal.
"""

from __future__ import annotations

import ast
import re
import warnings

from approval.detection.shell_heredoc import _CONSUMER_PREFIX, _inert_heredoc_body_ranges, _replace_ranges

_POWER_WORD_RE = re.compile(r"\b(?:shutdown|reboot|halt|poweroff)\b", re.IGNORECASE)
# The whole simple command: Python reading its program from the heredoc. With a script operand (`python3 x.py
# <<'EOF'`) the body is that script's input, not Python. Quoted delimiters arrive blanked to `''`.
_STDIN_PROGRAM_RE = re.compile(
    _CONSUMER_PREFIX + r"python(?:3(?:\.\d+)*)?(?:\s+-[BbEIOPqsSu]+)*(?:\s+-)?\s*<<-?\s*(?:''|\"\"|\\\w+)"
    r"(?:\s*(?:2>&1|[12&]?>\s*/dev/null))*\s*$")
_HARMLESS_SHELL_RE = re.compile(r"\|\||2>&1|[12&]?>\s*/dev/null(?![^\s;&|)])")
# Shell around the script that could run what it prints, or make `python3` another program.
_OUTPUT_MAY_RUN_RE = re.compile(r"[|>`]|\$\(|<\(|\(\s*\)|\b(?:alias|function)\b")
# Names that start a process, or reach one indirectly. `exec(?!ut)` leaves `execute` to _SINK_RE.
_LAUNCHER_RE = re.compile(
    r"popen|subprocess|spawn|shell|command|exec(?!ut)|sudo|system|output$|"
    r"^(?:\*|run|call|check_call|local|startfile|eval|getattr|globals|locals|vars|modules|attrgetter|methodcaller"
    r"|__import__|__dict__|__getattribute__|__builtins__|builtins|importlib|runpy|pty|ctypes"
    r"|sh|fabric|invoke|paramiko|pexpect|plumbum)$", re.IGNORECASE)
# Calls that hand their text to a file or a peer, which may run it.
_SINK_RE = re.compile(r"^(?:write(?:_text|_bytes|lines)?|send\w*|execute\w*)$", re.IGNORECASE)


def mask_power_words(command: str) -> str:
    """*command* with the power verbs of inert Python string literals masked; offsets are kept."""
    ranges = _inert_heredoc_body_ranges(command, _STDIN_PROGRAM_RE)
    if not ranges or _OUTPUT_MAY_RUN_RE.search(_HARMLESS_SHELL_RE.sub(" ", _replace_ranges(command, ranges, True))):
        return command
    for start, end in ranges:
        body_end = max(start, command.rfind("\n", start, end - 1) + 1)  # without the terminator line
        body = command[start:body_end]
        for first, last in _inert_literal_spans(body):
            masked = _POWER_WORD_RE.sub(lambda word: "x" * len(word[0]), body[first:last])
            command = command[:start + first] + masked + command[start + last:]
    return command


def _inert_literal_spans(body: str) -> list[tuple[int, int]]:
    """``(start, end)`` of the string literals in *body* that name a power verb and cannot run it."""
    if "\r" in body:  # Python ends a line at a lone CR too, which would shift the offsets below
        return []
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # an invalid escape in the script is not ours to report
            tree = ast.parse(body)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return []
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    if any(_may_run_text(node, parents) for node in parents):
        return []
    lines = body.split("\n")
    line_starts = [0]
    for line in lines:
        line_starts.append(line_starts[-1] + len(line) + 1)

    def offset(line_number: int, column: int) -> int:  # ast columns count UTF-8 bytes
        return line_starts[line_number - 1] + len(lines[line_number - 1].encode()[:column].decode())

    spans = []
    for node in parents:
        if not (isinstance(node, ast.JoinedStr) or isinstance(node, ast.Constant) and isinstance(node.value, str)):
            continue
        if node.end_lineno is None or node.end_col_offset is None:
            continue
        span = offset(node.lineno, node.col_offset), offset(node.end_lineno, node.end_col_offset)
        if _POWER_WORD_RE.search(body, *span) and not _reaches_sink(node, parents):
            spans.append(span)
    return spans


def _may_run_text(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> bool:
    """Whether *node* names a process launcher, or takes a reference to a sink instead of calling it."""
    if isinstance(node, ast.alias):
        names = node.name.split(".")
    elif isinstance(node, ast.ImportFrom):
        names = (node.module or "").split(".")
    else:
        names = [getattr(node, "attr", None) or getattr(node, "id", None) or ""]
        if _SINK_RE.search(names[0]):
            parent = parents[node]
            return not (isinstance(parent, ast.Call) and parent.func is node)
    return any(_LAUNCHER_RE.search(name) for name in names)


def _reaches_sink(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> bool:
    """Whether *node* sits in the arguments of a call that writes or sends them, or inside an f-string
    (whose own span covers it; Python 3.11 misplaces the parts)."""
    while (parent := parents.get(node)) is not None:
        if isinstance(parent, ast.JoinedStr):
            return True
        if isinstance(parent, ast.Call) and node is not parent.func:
            name = getattr(parent.func, "attr", None) or getattr(parent.func, "id", None) or ""
            if _SINK_RE.search(name) or any(keyword.arg == "file" for keyword in parent.keywords):
                return True
        node = parent
    return False
