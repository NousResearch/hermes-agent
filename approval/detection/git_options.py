"""Git global-option grammar for the destructive-git approval rules (#150744, #155469).

The rules in :mod:`approval.detection.patterns` match the SUBCOMMAND past git's global options
(`git -C <dir> reset --hard`); `_join_escaped_word_chars` feeds its escaped-separator variant.
"""

import re

# `git` plus the global options that may sit before the subcommand (`git -C <dir> reset --hard`).
# Value-taking options consume their separate value word; any other option is a single dash token.
# A word may contain quoted runs (`-C "/a b"`, `--git-dir='/a b/.git'`) or a command substitution
# (`-C $(git rev-parse --show-toplevel)`), which the shell passes as one argument. Each option is an
# atomic group with the value-taking form tried first: the two alternatives overlap (`-c x` is also
# two dash-or-word tokens), so a non-atomic run of option-like tokens (`git -c -c -c ... x`) is
# re-split exponentially on a failed match; words are possessive for the same reason.
# An option missing from that list still takes a separate value when another option follows it
# (`--opt val --flag`), unless that value is a gated verb or the option is a known value-less one.
# A word ending in a `git` word is an ordinary option or value (`--git-dir=/repo/.git`, `-C ~/git`), so the
# run reads it like any other; but that inner `git` also starts its own search over the same rest of the
# command. Each search therefore reads at most _GIT_TAIL_WORDS such words and stops at the next one,
# which a later search covers: an uncapped run stays linear (`git -c git -c ... x`) while a rule anchored
# at the command position (`git --git-dir=/repo/.git push origin main`) still finds the subcommand.
# Two cover `-C ~/git --git-dir=<repo>/.git`; each one more makes every inner `git` read another option.
# A `$(...)` may nest (`-C $(realpath $(pwd))`), up to _GIT_SUBST_DEPTH levels; each level is an atomic
# run of non-paren characters or one deeper group, so an unclosed `$(` fails in a single pass.
_GIT_SUBST_DEPTH = 4
_GIT_TAIL_WORDS = 2
_GIT_PARENS = r'\([^()\n]*\)'
for _ in range(_GIT_SUBST_DEPTH - 1):
    _GIT_PARENS = r'\((?>[^()\n]|' + _GIT_PARENS + r')*+\)'
_GIT_ANY_WORD = r'''(?:"[^"]*"|'[^']*'|\$''' + _GIT_PARENS + r'''|`[^`\n]*`|[^\s;|&"'])++'''
_GIT_WORD = _GIT_ANY_WORD + r'(?<!\bgit)'
_GIT_NO_VALUE = (r'(?:--no-pager|--paginate|--bare|--no-replace-objects|--no-lazy-fetch|--no-optional-locks'
                 r'|--no-advice|--(?:literal|glob|noglob|icase)-pathspecs|--(?:html|man|info)-path|--version|--help|-[pPvh])')
# The global options git reads a separate value for (`git -C <dir>`); each also takes `--opt=<value>`.
GIT_GLOBAL_OPTIONS_WITH_VALUE = ("-C", "-c", "--git-dir", "--work-tree", "--namespace", "--exec-path",
                                 "--super-prefix", "--config-env", "--attr-source")


def _git_option(word: str) -> str:
    """One global option and its value, each value read as *word*."""
    # Case-insensitive matching folds `-C` into `-c`.
    valued = "|".join(o for o in GIT_GLOBAL_OPTIONS_WITH_VALUE if o != "-C")
    return (rf'\s+(?:(?:{valued})\s+{word}|(?!{_GIT_NO_VALUE}\s)(?:--[^\s=;|&"\'`$]++|-[^\s;|&"\'`$-])\s+'
            rf'(?!-|(?:push|reset|clean|branch)\s){word}(?=\s+-)|-(?:{word}|(?=\s)))')


def _git_with_tail(tail_words: int) -> str:
    """`git` and its global options, reading at most *tail_words* words that end in a `git` word."""
    return (rf'\bgit(?>{_GIT_OPTION})*'
            rf'(?:(?>{_git_option(_GIT_ANY_WORD)})(?<=\bgit)(?>{_GIT_OPTION})*){{0,{tail_words}}}\s+')


_GIT_OPTION = _git_option(_GIT_WORD)
_GIT = _git_with_tail(_GIT_TAIL_WORDS)
_GIT_PUSH = rf'{_GIT}push\b'
# A rule anchored at the command position starts no search at an inner `git` word, so nothing else
# reads past the cap for it; it starts only at a command position, so a higher cap costs a few words
# per start (`git -C a/git -C b/git -C c/git push origin main`).
_GIT_ANCHORED_PUSH = rf'{_git_with_tail(32)}push\b'
# The push's own arguments, bounded to ONE command segment: a later command's flag is never the
# push's (`git push -q origin main && grep -f patterns.txt log` is not a force push). A quoted
# string is one atom, so a quoted `;`/`&`/`|` (`-o 'ci;skip'`) does not end the segment, and a
# flag inside quotes is not seen; a redirection's `&`/`|` (`2>&1`, `&>`, `>|`) stays inside too.
# Every alternative starts on a different character (or lookaround), so a failed match scans a
# run once instead of re-splitting it exponentially (`>&>&>&...`, `'a' 'a' 'a' ...`). The scan
# stops at a nested push, whose own search covers the rest, so `git push git push ...` is linear.
# That nested push is read without the tail of words ending in `git`: a tail start inside the push's
# own arguments (`git push x.git --force -o y.git ... push`) is no push git would run, and stopping
# there would hide the force flag after it. The last such word of any tail start is itself a plain
# start before its `push`, so the scan still stops within the same run and stays linear.
_GIT_PUSH_STOP = rf'\bgit(?>{_GIT_OPTION})*\s+push\b'
_GIT_PUSH_ARGS = (r'''(?:(?>'[^']*'|"(?:[^"\\]|\\[\s\S])*")|'(?![^']*')|"(?![^"]*")'''
                  r'''|\\[\s\S]|(?!''' + _GIT_PUSH_STOP + r''')[^;&|\n'"\\]|(?<=[<>])&|(?<![<>])&(?=>)|(?<=>)\|)*''')

# `git reset --hard` accepts any unambiguous long-flag prefix (--h, --ha, --har): --hard is the only
# reset mode starting with "h", and `--help` is special-cased by git before mode resolution.
_GIT_RESET_HARD = r'--h(?:a(?:r(?:d)?)?)?\b'
# `git clean`: -f in any short-flag cluster (`-fd`, `-xdf`), or --force and its unambiguous prefixes. The rest
# of a cluster after `e` is an exclude pattern (`-n -e*.pdf`), and a bare `-e`/`--exclude` owns the next word.
_GIT_CLEAN_FORCE = r'-(?:[^-\se]*f|-f(?:o(?:r(?:c(?:e)?)?)?)?\b)'
_GIT_CLEAN_EXCLUDE = r'(?:-[^-\sef]*e|--e[a-z]*+)'
# One argument; a redirection's `&`/`|` (`2>&1`, `&>`, `>|`) stays in it, as in _GIT_PUSH_ARGS.
_GIT_ARG = rf'(?:{_GIT_WORD}|(?<=[<>])&|(?<![<>])&(?=>)|(?<=>)\|)++'
# Redirections, which the shell takes out of the arguments (`-e 2>&1 PATTERN`, `-e > log PATTERN`).
_GIT_REDIRECTS = rf'(?>[^\S\n]+(?:\d++|&)?[<>]++[&|]?+[^\S\n]*+{_GIT_ARG})*+'


def _git_args_then(flag: str, valued: str = r'(?!)') -> str:
    """A subcommand's arguments up to *flag*, which git accepts after other options or operands
    (`git clean -d -f`), within one command and before a `--`, after which it is a path. Each argument
    is atomic and stops at one ending in `git`, whose own search covers the rest, so a long or repeated
    run is scanned once; an operand that itself ends in `git` (`origin/foo.git --hard`) is missed by design.
    An option matching *valued* takes the next word as its value, whatever that word looks like."""
    return rf'(?>(?=[<>&]){_GIT_ARG})?+(?>[^\S\n]+(?:{valued}{_GIT_REDIRECTS}[^\S\n]+{_GIT_ARG}|(?!{flag}|--\s){_GIT_ARG}))*+[^\S\n]+{flag}'


def _join_escaped_word_chars(command: str) -> str:
    """Turn each escaped `;`/`&`/`|`, space, tab or quote into `_`, so it stays literal text inside its
    word after normalization strips the backslash. Inside single quotes a backslash is literal, so only
    the separators are joined there, as before."""
    def join(span: re.Match) -> str:
        chars = ';&|' if span.group(0)[0] == "'" else ';&| \t"\'`'
        return re.sub(r'\\(.)', lambda m: '_' if m.group(1) in chars else m.group(0), span.group(0))
    return re.sub(r''''[^']*'|"(?:[^"\\]|\\[\s\S])*"|\\[\s\S]''', join, command)
