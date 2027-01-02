"""A Python heredoc that can only name a power command, never run one (#181085).

The hardline floor reads a heredoc body as shell text, so ``open("Shutdown Schedule.xlsx")`` looks like
``(shutdown …``. That reading stays the default, because it is also what refuses ``os.system("shutdown now")``
and ``subprocess.run(("reboot",))``. :func:`hide_named_power_words` hides the words only when nothing in the
WHOLE command can start a program, run text as code, or leave a script behind:

- the command is one ``python3 - <<'EOF'`` and nothing else (no pipe, redirect or later command reads its output);
- its imports, builtins and ``os``/``sys`` attributes come from the closed lists below;
- every other attribute comes from one closed list of reading and computing methods, so neither another module
  (``pathlib.os.system``) nor an interpreter object (``gen.gi_frame.f_builtins``) is reached through a value;
- only a named function or such a method is called, never what a subscript or another call returned, and files
  are only opened for reading.

Anything not listed, not parsed or not understood keeps the refusal.
"""

import ast
import builtins
import re
import warnings

_BIN = r"(?:/(?:usr/(?:local/)?|opt/homebrew/)?bin/)?"
_COMMAND_RE = re.compile(
    rf"(?:cd [\w./~-]+ && )?{_BIN}python(?:3(?:\.\d+)?)?(?: -[BEIsu]+)*(?: -)? <<[ ]?(['\"])(?P<end>\w+)\1\n"
    r"(?P<body>.*?\n)(?P=end)\n*", re.DOTALL | re.ASCII)
_POWER_WORD_RE = re.compile(r"(?<!systemctl )(?:shutdown|reboot|halt|poweroff)", re.IGNORECASE)
_MAX_BODY_CHARS = 8_000  # the command is scanned a second time

# Modules that read, compute or write a document, and run nothing named by a string. ``string`` is out because
# ``Formatter().get_field("0.os.system", ...)`` reaches any attribute, pandas because ``df.agg("eval", ...)`` does.
_MODULES = frozenset({
    "calendar", "collections", "csv", "datetime", "decimal", "docx", "itertools", "json", "math", "openpyxl", "os",
    "pathlib", "re", "statistics", "sys", "textwrap", "time", "unicodedata", "zoneinfo"})
_MODULE_ATTRIBUTES = {
    "docx": frozenset({"Document"}),
    "openpyxl": frozenset({"Workbook", "load_workbook"}),
    "os": frozenset({"getcwd", "linesep", "listdir", "path", "scandir", "sep", "stat", "walk"}),
    "pathlib": frozenset({"Path", "PosixPath", "PurePath", "PurePosixPath", "PureWindowsPath", "WindowsPath"}),
    "sys": frozenset({"argv", "exit", "stderr", "stdout", "version", "version_info"})}
_BUILTINS = frozenset({
    "abs", "all", "any", "bool", "bytes", "chr", "dict", "divmod", "enumerate", "filter", "float", "format", "frozenset",
    "hasattr", "hash", "int", "isinstance", "iter", "len", "list", "map", "max", "min", "next", "open", "ord", "pow", "print",
    "range", "repr", "reversed", "round", "set", "slice", "sorted", "str", "sum", "tuple", "type", "zip"}) | {
    name for name, value in vars(builtins).items() if isinstance(value, type) and issubclass(value, BaseException)}
# The only attributes read from anything else. A name belongs here when it reads, computes or fills in a document on
# EVERY object the lists above can produce; interpreter objects (frames, code, tracebacks, functions) have none of them.
_DATA_ATTRIBUTES = frozenset("""
    capitalize casefold center count decode encode endswith expandtabs find format format_map index isalnum isalpha isascii
    isdecimal isdigit isidentifier islower isnumeric isprintable isspace istitle isupper join ljust lower lstrip maketrans
    partition removeprefix removesuffix replace rfind rindex rjust rpartition rsplit rstrip split splitlines startswith strip
    swapcase title translate upper zfill hex fromhex bit_length from_bytes to_bytes is_integer real imag
    add append clear copy difference difference_update discard extend fromkeys get insert intersection intersection_update
    isdisjoint issubset issuperset items keys pop popitem remove reverse setdefault sort symmetric_difference union update values
    ChainMap Counter OrderedDict appendleft defaultdict deque elements extendleft maxlen most_common move_to_end
    popleft rotate subtract total
    DictReader fieldnames line_num reader
    JSONDecodeError dump dumps load loads
    UTC astimezone combine ctime date datetime day days fromisoformat fromtimestamp hour isocalendar isoformat isoweekday
    microsecond minute month now second seconds strftime strptime time timedelta timestamp timezone today total_seconds utc
    utcnow weekday year ZoneInfo
    day_abbr day_name isleap month_abbr month_name monthcalendar monthrange
    gmtime localtime monotonic perf_counter sleep
    Decimal ROUND_DOWN ROUND_HALF_EVEN ROUND_HALF_UP ROUND_UP getcontext prec quantize
    accumulate batched chain combinations cycle from_iterable groupby islice pairwise permutations product repeat zip_longest
    ceil exp floor fsum inf isclose isfinite isinf isnan log log10 log2 nan pi prod sqrt trunc
    DOTALL I IGNORECASE M MULTILINE S VERBOSE X compile end escape findall finditer fullmatch group groupdict groups match search
    span start sub subn
    fmean mean median mode pstdev quantiles stdev variance
    dedent fill indent shorten wrap
    category normalize
    absolute anchor as_posix as_uri cwd drive exists expanduser glob home is_absolute is_dir is_file is_symlink iterdir joinpath
    name open parent parents parts read_bytes read_text relative_to resolve rglob root samefile st_ctime st_mode st_mtime
    st_size stat stem suffix suffixes walk with_name with_stem with_suffix
    abspath basename commonpath commonprefix dirname getctime getmtime getsize isabs isdir isfile islink lexists normpath path
    realpath relpath splitdrive splitext
    close closed encoding flush read readline readlines seek tell
    args colno errno filename lineno msg pos strerror major micro minor
    active alignment bold cell column column_dimensions column_letter columns comment coordinate create_sheet data_type
    dimensions font height hidden iter_cols iter_rows max_column max_row merged_cells min_column min_row number_format ranges
    row row_dimensions rows save sheet_state sheetnames value width worksheets
    add_heading add_paragraph add_row add_run add_table author cells core_properties italic paragraphs runs sections style
    tables text
""".split())
_ALL_BUILTINS = frozenset(dir(builtins))
_READ_MODES = frozenset({"r", "rb", "rt"})


def hide_named_power_words(command: str) -> str | None:
    """*command* with the power words of its Python body blanked (same length), or None to keep the refusal."""
    match = _COMMAND_RE.fullmatch(command)
    if match is None or len(match["body"]) > _MAX_BODY_CHARS or match["end"] in match["body"].split("\n"):
        return None  # the shell ends the body at the FIRST such line and runs what follows
    if not _only_handles_data(match["body"]):
        return None
    start, end = match.span("body")
    body = _POWER_WORD_RE.sub(lambda word: "x" * len(word.group()), match["body"])
    if body == match["body"]:
        return None  # the word is in the shell's own text, such as the end marker; a second scan reads the same
    return command[:start] + body + command[end:]


def _only_handles_data(source: str) -> bool:
    # A control character or a coding line can make Python read other text than this parse does.
    if not all(ch.isprintable() or ch in "\n\t" for ch in source) or any(
            "#" in line and "coding" in line for line in source.split("\n")[:2]):
        return False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False
    nodes = list(ast.walk(tree))
    bound = {name for node in nodes for name in _bound_names(node)}
    modules = {alias.name for node in nodes if isinstance(node, ast.Import) for alias in node.names}
    called = {id(node.func) for node in nodes if isinstance(node, ast.Call)}
    owners = {id(node.value) for node in nodes if isinstance(node, ast.Attribute)}
    functions = _function_names(nodes) | _BUILTINS
    return not any(_is_active(node, bound, modules, called, owners) or (
        isinstance(node, ast.Call) and _is_active_call(node, functions)) for node in nodes)


def _function_names(nodes: list[ast.AST]) -> set[str]:
    """Names that only ever stand for a function written or imported in this body, never for a value looked up."""
    lambdas = {id(target) for node in nodes if isinstance(node, ast.Assign) and isinstance(node.value, ast.Lambda)
               for target in node.targets}
    functions, values = set(), set()
    for node in nodes:
        is_function = isinstance(node, (ast.FunctionDef, ast.ImportFrom)) or id(node) in lambdas
        (functions if is_function else values).update(_bound_names(node))
    return functions - values


def _bound_names(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
        return [node.id]
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return [alias.asname or alias.name for alias in node.names]
    if isinstance(node, ast.arg):
        return [node.arg]
    if isinstance(node, (ast.FunctionDef, ast.ExceptHandler)):
        return [node.name] if node.name else []
    return []


def _is_active(node: ast.AST, bound: set[str], modules: set[str], called: set[int], owners: set[int]) -> bool:
    """Whether *node* may do more than read and compute, or is a construct not judged here."""
    if isinstance(node, (ast.ClassDef, ast.AsyncFunctionDef, ast.Match, ast.TypeAlias, ast.type_param)):
        return True
    if isinstance(node, ast.FunctionDef) and node.decorator_list:  # a decorator is a call
        return True
    if any(name.startswith("__") or name in _ALL_BUILTINS for name in _bound_names(node)):  # no renamed builtin
        return True
    if isinstance(node, ast.Import):
        return any(alias.name not in _MODULES or (alias.asname and alias.name in _MODULE_ATTRIBUTES) for alias in node.names)
    if isinstance(node, ast.ImportFrom):
        allowed = _MODULE_ATTRIBUTES.get(node.module or "")
        return bool(node.level) or node.module not in _MODULES or any(
            alias.name not in (_DATA_ATTRIBUTES if allowed is None else allowed) for alias in node.names)
    if isinstance(node, ast.Name):
        if node.id in _MODULE_ATTRIBUTES and node.id in modules:
            return id(node) not in owners  # the bare module is never passed on
        if node.id == "open":
            return id(node) not in called
        return node.id not in bound and node.id not in _BUILTINS
    if isinstance(node, ast.Attribute):
        if isinstance(node.value, ast.Name) and node.value.id in _MODULE_ATTRIBUTES.keys() & modules:
            return node.attr not in _MODULE_ATTRIBUTES[node.value.id]
        return node.attr not in _DATA_ATTRIBUTES or (node.attr == "open" and id(node) not in called)
    return False


def _is_active_call(call: ast.Call, functions: set[str]) -> bool:
    if isinstance(call.func, ast.Attribute):
        return call.func.attr == "open" and not _opens_for_reading(call, 0)
    if not isinstance(call.func, ast.Name) or call.func.id not in functions:
        return True
    if call.func.id == "type":  # the three-argument form makes a class
        return len(call.args) != 1 or isinstance(call.args[0], ast.Starred) or bool(call.keywords)
    return call.func.id == "open" and not _opens_for_reading(call, 1)


def _opens_for_reading(call: ast.Call, mode_at: int) -> bool:
    """``open(path[, mode])`` / ``path.open([mode])`` with a literal read mode or none."""
    if len(call.args) > mode_at + 1 or any(isinstance(arg, ast.Starred) for arg in call.args):
        return False
    modes = call.args[mode_at:] + [keyword.value for keyword in call.keywords if keyword.arg == "mode"]
    return all(isinstance(mode, ast.Constant) and mode.value in _READ_MODES for mode in modes) and all(
        keyword.arg in {"encoding", "errors", "mode", "newline"} for keyword in call.keywords)
