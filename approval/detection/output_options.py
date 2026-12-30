"""Argv grammar for utilities that write a file or unpack into a directory named by an option.

`curl -o F URL`, `wget -O F URL`, `sort -o F x`, `tar -x -C D` and `unzip -d D z.zip`
replace or populate their target exactly like `cmd > F` does (so do git's read
commands: `git log --output=F`, `git archive -o F`, sed's `w F` script command, and
`find -fprint F`), so the approval detector gates them on the same sensitive targets as the
redirect rule (arXiv:2611.29546, "ParseGap": every studied coding-agent checker missed these
utility-mediated writes).

This module only reads argv: :func:`output_operands` walks one command's already-tokenized
arguments with each tool's option arity (`sort -to F` is `-t o` plus an INPUT file, `curl -sSLo F`
is a glued cluster ending in `-o`) and returns the paths it would write. Matching those paths
against the sensitive-target set lives with the other write rules in
:mod:`approval.detection.patterns`.
"""

import itertools
import re
from dataclasses import dataclass, field

from approval.detection.git_options import GIT_GLOBAL_OPTIONS_WITH_VALUE


@dataclass(frozen=True)
class _Grammar:
    # Short option letter -> True when its value is a DIRECTORY the tool writes into, False for a file.
    out_short: dict = field(default_factory=dict)
    out_long: dict = field(default_factory=dict)
    # Other short/long options that consume a value (so their value is never read as a flag or operand).
    short_value: frozenset = frozenset()
    long_value: frozenset = frozenset()
    # A directory option counts as a write only for an operation that writes there: at least one
    # `dir_needs` option present (when set) and no `dir_off` option (`tar -c -C /etc` only reads /etc).
    dir_needs: frozenset = frozenset()
    dir_off: frozenset = frozenset()
    # tar's traditional bundled first word (`tar xzf a.tgz -C dir`): letters without a leading dash.
    bundled_first_word: bool = False


_GRAMMARS = {
    "curl": _Grammar(
        out_short={"o": False, "D": False, "c": False},
        out_long={"--output": False, "--dump-header": False, "--cookie-jar": False, "--output-dir": True,
                  "--trace": False, "--trace-ascii": False, "--stderr": False, "--libcurl": False},
        short_value=frozenset("AbCdeEFHKmPQrTuUwxXyYzt"),
        long_value=frozenset({"--header", "--data", "--data-raw", "--data-binary", "--data-urlencode", "--form",
                              "--user-agent", "--user", "--request", "--url", "--cookie", "--config", "--referer",
                              "--upload-file", "--max-time", "--connect-timeout", "--proxy", "--retry", "--range",
                              "--write-out", "--json", "--cert", "--key", "--cacert", "--resolve"}),
        dir_needs=frozenset({"o", "O", "--output", "--remote-name", "--remote-name-all"}),
    ),
    "wget": _Grammar(
        out_short={"O": False, "o": False, "a": False, "P": True},
        out_long={"--output-document": False, "--output-file": False, "--append-output": False,
                  "--directory-prefix": True},
        short_value=frozenset("iBetTwQUlARDIX"),
        long_value=frozenset({"--input-file", "--header", "--user-agent", "--tries", "--timeout", "--wait",
                              "--level", "--accept", "--reject", "--domains", "--execute", "--user",
                              "--password", "--post-data", "--post-file", "--body-data", "--method"}),
        dir_off=frozenset({"O", "--output-document", "--spider"}),
    ),
    "sort": _Grammar(
        out_short={"o": False},
        out_long={"--output": False},
        short_value=frozenset("tkST"),
        long_value=frozenset({"--field-separator", "--key", "--buffer-size", "--temporary-directory",
                              "--files0-from", "--parallel", "--batch-size", "--compress-program",
                              "--random-source", "--sort"}),
    ),
    "tar": _Grammar(
        out_short={"C": True},
        out_long={"--directory": True},
        short_value=frozenset("fbTXgKNVHI"),
        long_value=frozenset({"--file", "--files-from", "--exclude-from", "--listed-incremental",
                              "--starting-file", "--newer", "--label", "--format", "--use-compress-program"}),
        bundled_first_word=True,
        dir_needs=frozenset({"x", "--extract", "--get"}),
        dir_off=frozenset({"O", "--to-stdout"}),
    ),
    "unzip": _Grammar(out_short={"d": True}, short_value=frozenset("P"), dir_off=frozenset("lptvzZ")),
}

# git's read commands write through the diff machinery's `--output`; the rest have their own option.
_GIT_DIFF_OUTPUT = _Grammar(
    out_long={"--output": False},
    short_value=frozenset("nSGOL"),
    long_value=frozenset({"--author", "--committer", "--grep", "--since", "--until", "--after", "--before",
                          "--max-count", "--skip"}),
)
_GIT_GRAMMARS = {
    **dict.fromkeys(("diff", "log", "show", "whatchanged", "reflog", "stash", "shortlog", "range-diff",
                     "diff-tree", "diff-index", "diff-files"), _GIT_DIFF_OUTPUT),
    "archive": _Grammar(
        out_short={"o": False},
        out_long={"--output": False},
        long_value=frozenset({"--format", "--prefix", "--remote", "--exec", "--add-file"}),
    ),
    "format-patch": _Grammar(
        out_short={"o": True},
        out_long={"--output-directory": True},
        short_value=frozenset("vSGOL"),  # -n is --numbered here, no value
        long_value=frozenset({"--start-number", "--subject-prefix", "--suffix", "--signature", "--to", "--cc",
                              "--in-reply-to", "--reroll-count"}),
        dir_off=frozenset({"--stdout"}),
    ),
}

_SED_NAMES = frozenset({"sed", "gsed"})
FIND_NAMES = frozenset({"find", "gfind"})
# `\\(` and `\\)` group find's tests. The detector sees them without the backslash, like a subshell's parentheses.
FIND_GROUP_RE = re.compile(r"(?<=\s)[()](?=\s)")
# find's actions that write their report to the file named by the next word.
_FIND_FILE_ACTIONS = frozenset({"-fprint", "-fprint0", "-fprintf", "-fls"})
OUTPUT_OPTION_TOOLS = frozenset(_GRAMMARS) | {"git"} | _SED_NAMES | FIND_NAMES

# sed's `w F` / `W F` command (`w F`, `1,2w F`, `/x/w F`) and the `w F` flag of `s` (`s/x/y/gw F`, `s/x/y/wF`). Read by
# shape, not by parsing the script: the detector sees it with its backslashes stripped, so `s/\\//x/` has no
# reliable delimiters left. `-w F` is an option in the text sed edits (`docker run -w F`). The bounds keep a long run
# of `w` linear.
_SED_WRITE_RE = re.compile(r"(?:(?<![A-Za-z_-])|(?<=[^\w\s-])[gpiImMe\d]{1,8})[wW](?=\s{0,8}(\S{1,512}))")
# `s` with a letter, digit, blank, `_` or `-` as its delimiter (`s_x_y_w F`), where the `w` above looks like the end of a
# word. An address flag may stand before the `s`; the lookahead keeps a later `s` inside a match readable.
_SED_WORD_DELIMITER_WRITE_RE = re.compile(
    r"(?<![A-Za-z])[IM]{0,2}s(?=([\w\s-])(?:(?:(?!\1).){0,512}+\1){2}[gpiImMe\d]{0,8}[wW]\s{0,8}(\S{1,512}))", re.DOTALL)
_SED_SUBSTITUTE_RE = re.compile(r"\s*(?:[\d$][\d,$~+ ]*+!?\s*)?s([^\w\s-])")
# One cluster of short options, up to the first that takes a value: `-l` takes one in GNU sed, not in BSD's.
_SED_SHORT_OPTIONS_RES = (re.compile(r"-[^efiIl]*([efiIl]?)(.*)", re.DOTALL), re.compile(r"-[^efiI]*([efiI]?)(.*)", re.DOTALL))
_SED_NOT_A_SCRIPT_RE = re.compile(r"[+-]?(?:0[xX][\da-fA-F]+|\d+)|\..*", re.DOTALL)


def _git_subcommand(args: list[str]) -> tuple["_Grammar | None", list[str]]:
    """The grammar and arguments of git's subcommand, past its global options (`git -C D log ...`)."""
    i = 0
    while i < len(args) and args[i].startswith("-"):
        i += 2 if args[i] in GIT_GLOBAL_OPTIONS_WITH_VALUE else 1
    return (_GIT_GRAMMARS.get(args[i]), args[i + 1:]) if i < len(args) else (None, [])


def _short_cluster(grammar: _Grammar, cluster: str, args: list[str], i: int, found: list, seen: set) -> int:
    """Read one `-abc` cluster starting at args[i]; return the index of the next unread word."""
    for pos, letter in enumerate(cluster):
        seen.add(letter)
        if letter in grammar.out_short or letter in grammar.short_value:
            value = cluster[pos + 1:]
            if not value and i + 1 < len(args):
                i += 1
                value = args[i]
            if letter in grammar.out_short and value:
                found.append((value, grammar.out_short[letter]))
            break
    return i + 1


def _without_redirects(args: list[str]) -> list[str]:
    """*args* less the shell's redirections, which arrive split (`2>/dev/null` is `2`, `>`, `/dev/null`)."""
    kept: list[str] = []
    words = iter(args)
    for word in words:
        if word.strip("<>"):
            kept.append(word)
            continue
        if next(words, "") == "&":  # `>& F`
            next(words, None)
        if kept and (kept[-1] == "&" or kept[-1].isdigit()):  # `&>F`, `2>F`
            kept.pop()
    return kept


def _sed_scripts(args: list[str], short_options_re: re.Pattern[str]) -> list[str]:
    """The script text in sed's argv: every `-e`/`--expression` value, else the first operand unless `-f` gave a file
    (two operands where the first may be a backup suffix)."""
    scripts: list[str] = []
    operands: list[str] = []
    has_file = separate_suffix = False
    words = iter(_without_redirects(args))
    for word in words:
        if word == "--":
            operands.extend(words)
        elif word.startswith("--"):
            name, eq, value = word.partition("=")  # GNU takes any unambiguous prefix; `--f` is also --follow-symlinks
            is_script = len(name) > 2 and "--expression".startswith(name)
            is_file = len(name) > 3 and "--file".startswith(name)
            if (is_script or is_file) and not eq:
                value = next(words, "")
            if is_script:
                scripts.append(value)
            has_file |= is_file
        elif len(word) > 1 and (options := short_options_re.fullmatch(word)):
            letter, value = options[1], options[2]
            if letter in ("e", "f") and not value:
                value = next(words, "")
            if letter == "e":
                scripts.append(value)
            has_file |= letter == "f"
            separate_suffix |= letter in ("i", "I") and not value
        else:
            operands.append(word)
    if scripts or has_file:
        return scripts
    # Left among the operands, because only one sed reads them as an option's value: the N of GNU's `-l N` and the
    # suffix of BSD's `-i .bak`. No script is only a number or starts with a dot. `-i bak` could be GNU's
    # `-i SCRIPT FILE`, so the second word counts too when it has a blank, which an input path hardly has.
    while operands and _SED_NOT_A_SCRIPT_RE.fullmatch(operands[0]):
        del operands[0]
    return operands[:1] + [word for word in operands[1:2] if separate_suffix and re.search(r"\s", word)]


def _sed_write_targets(script: str) -> list[str]:
    """The files *script* writes with `w`. In a script that is one `s` command with clear delimiters, a `w` in the
    pattern or the replacement is text. Every `w` counts where that is unclear: with more delimiters than three (an
    escaped one lost its backslash), behind a regex address, in braces, and in the text of `a`, `i` or `c`, whose end
    depends on a newline that arrives here as a blank."""
    start = 0
    if command := _SED_SUBSTITUTE_RE.match(script):
        parts = script[command.end():].split(command[1])
        if len(parts) == 3:
            start = len(script) - len(parts[2])
    return [match[1] for match in _SED_WRITE_RE.finditer(script, start)] + [
        match[2] for match in _SED_WORD_DELIMITER_WRITE_RE.finditer(script, start)]


def output_operands(tool: str, args: list[str]) -> list[tuple[str, bool]]:
    """Return ``(path, is_directory)`` for every path *tool* would write, given its argv after the name."""
    if tool in _SED_NAMES:
        scripts = dict.fromkeys(script for reading in _SED_SHORT_OPTIONS_RES for script in _sed_scripts(args, reading))
        return [(path, False) for script in scripts for path in _sed_write_targets(script)]
    if tool in FIND_NAMES:
        return [(path, False) for action, path in itertools.pairwise(args) if action in _FIND_FILE_ACTIONS]
    grammar, args = _git_subcommand(args) if tool == "git" else (_GRAMMARS.get(tool), args)
    if grammar is None:
        return []
    found: list[tuple[str, bool]] = []
    seen: set[str] = set()
    i = 0
    if grammar.bundled_first_word and args and args[0] and not args[0].startswith("-"):
        # `tar xzf a.tgz -C d`: each value-taking letter consumes the following words in order.
        values = iter(args[1:])
        consumed = 0
        seen.update(args[0])
        for letter in args[0]:
            if letter in grammar.out_short or letter in grammar.short_value:
                value = next(values, None)
                consumed += 1
                if value is not None and letter in grammar.out_short:
                    found.append((value, grammar.out_short[letter]))
        i = 1 + consumed
    options = True
    while i < len(args):
        word = args[i]
        if options and word == "--":
            options = False
            i += 1
            continue
        if options and word.startswith("--"):
            name, eq, value = word.partition("=")
            seen.add(name)
            takes = name in grammar.out_long or name in grammar.long_value
            if takes and not eq and i + 1 < len(args):
                i += 1
                value = args[i]
            if name in grammar.out_long and value:
                found.append((value, grammar.out_long[name]))
            i += 1
            continue
        if options and word.startswith("-") and len(word) > 1:
            i = _short_cluster(grammar, word[1:], args, i, found, seen)
            continue
        i += 1
    if seen & grammar.dir_off or (grammar.dir_needs and not seen & grammar.dir_needs):
        found = [(path, is_dir) for path, is_dir in found if not is_dir]
    return found
