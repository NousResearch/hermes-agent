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


def plain_options(args: list[str]) -> list[str]:
    """*args* with each option spelled the way the interpreter tables list it.

    Drops juliaup's leading ``+<channel>``, which its launcher consumes, completes shortened long options,
    and splits the value-taking option off the end of a bundle (``-qt 4`` -> ``-q -t 4``).
    """
    plain: list[str] = []
    for token in args[1:] if args and args[0].startswith("+") else args:
        if token.startswith("--"):
            name, equals, value = token[2:].partition("=")
            matches = [option for option in _LONG_OPTIONS if name and option.startswith(name)]
            if name not in _LONG_OPTIONS and len(matches) == 1:
                token = f"--{matches[0]}{equals}{value}"
        elif token.startswith("-") and len(token) > 2 and token[-1] in _SHORT_OPTIONS_WITH_ARG and token[1:-1].isalpha() \
                and not set(token[1:-1]) & set(_SHORT_OPTIONS_WITH_ARG + "eEm"):
            plain.append(token[:-1])
            token = f"-{token[-1]}"
        plain.append(token)
    return plain
