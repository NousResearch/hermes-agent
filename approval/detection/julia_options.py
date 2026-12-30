"""Julia's command-line options, for the inline-code rule (``julia -e``, ``--eval``, ``-E``, ``--print``).

Julia parses them with getopt_long (``src/jloptions.c``): a long option may be shortened to any unique
prefix (``--ev``, ``--proj=.``) and a required value may be the next word (``--threads 4 -e ...``).
"""

EXEC_FLAGS = frozenset({"-e", "--eval", "-E", "--print"})
_LONG_OPTIONS_WITH_ARG = (
    "banner", "home", "load", "bug-report", "sysimage", "sysimage-native-code", "compiled-modules", "pkgimages",
    "cpu-target", "procs", "threads", "gcthreads", "machine-file", "color", "history-file", "startup-file",
    "compile", "code-coverage-mode", "check-bounds", "output-bc", "output-unopt-bc", "output-o", "output-asm",
    "output-ji", "output-incremental", "depwarn", "warn-overwrite", "warn-scope", "inline", "polly",
    "timeout-for-safepoint-straggler", "trace-compile", "trace-dispatch", "task-metrics", "math-mode",
    "handle-signals", "bind-to", "permalloc-pkgimg", "heap-size-hint", "hard-heap-limit", "heap-target-increment",
    "compress-sysimage", "target-sanitize",
)
_LONG_OPTIONS = _LONG_OPTIONS_WITH_ARG + (
    "version", "help", "help-hidden", "interactive", "quiet", "eval", "module", "print", "project", "code-coverage",
    "track-allocation", "optimize", "min-optlevel", "debug-info", "trace-compile-timing", "experimental", "worker",
    "lisp", "image-codegen", "rr-detach", "strip-metadata", "strip-ir", "gc-sweep-always-full", "trim", "trace-eval",
)
# `--project`, `--optimize` and `--debug-info` take a value only with `=`; their short forms -P, -O, -g require one.
_SHORT_OPTIONS_WITH_ARG = "HLJCtpOgP"
OPTIONS_WITH_ARG = frozenset({f"-{char}" for char in _SHORT_OPTIONS_WITH_ARG} | {f"--{name}" for name in _LONG_OPTIONS_WITH_ARG})


# Options newer than Julia 1.0, by release, newest first. A shortened name that only these make ambiguous still runs on
# the releases without them (`--e`: eval, on 1.12 also experimental); a release that knows them rejects it.
_ADDED_LATER = (
    # after 1.12
    frozenset({
        "code-coverage-mode", "compress-sysimage", "gc-sweep-always-full", "hard-heap-limit", "heap-target-increment",
        "target-sanitize", "trace-eval",
    }),
    # 1.12
    frozenset({
        "experimental", "module", "task-metrics", "timeout-for-safepoint-straggler", "trace-compile-timing",
        "trace-dispatch", "trim",
    }),
    # 1.1 to 1.10 (1.11 added none)
    frozenset({
        "bug-report", "debug-info", "gcthreads", "heap-size-hint", "help-hidden", "image-codegen", "interactive",
        "min-optlevel", "output-asm", "permalloc-pkgimg", "pkgimages", "rr-detach", "strip-ir", "strip-metadata",
        "threads", "warn-scope",
    }),
)


def _full_name(name: str) -> str:
    """The long option a shortened *name* stands for, or *name* itself."""
    if not name or name in _LONG_OPTIONS:
        return name
    matches = [option for option in _LONG_OPTIONS if option.startswith(name)]
    for added in (frozenset(), *_ADDED_LATER):
        matches = [option for option in matches if option not in added]
        if len(matches) == 1:
            return matches[0]
    return name


def plain_options(args: list[str]) -> list[str]:
    """The options Julia itself reads from *args*, each spelled the way the interpreter tables list it.

    Drops juliaup's leading ``+<channel>``, which its launcher consumes, completes shortened long options and
    cuts a bundle at its first value-taking letter (``-qt 4`` -> ``-t 4``, ``-qLa.jl`` -> ``-La.jl``). Ends at
    the program file or at ``-m``/``--module``: what follows belongs to the program.
    """
    plain: list[str] = []
    is_value = False  # the token is the value of the option before it, whatever it looks like
    for token in args[1:] if args and args[0].startswith("+") else args:
        if is_value:
            is_value = False
        elif token == "--" or not token.startswith("-"):
            break
        elif token.startswith("--"):
            name, equals, value = token[2:].partition("=")
            name = _full_name(name)
            if name == "module":
                break
            token = f"--{name}{equals}{value}"
            is_value = not equals and token in OPTIONS_WITH_ARG
        else:
            cut = next((i for i, char in enumerate(token) if i and char in _SHORT_OPTIONS_WITH_ARG + "eEm"), None)
            if cut is not None:
                if token[cut] == "m":
                    break
                token = f"-{token[cut:]}"
                is_value = token in OPTIONS_WITH_ARG
        plain.append(token)
    return plain
