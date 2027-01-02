"""Remote repository writes that only a person may approve when nobody is present (#60056).

A turn a person asked for runs these with no prompt, as before: an attended session, or their own
``hermes chat -q``. The approval gate checks them only in a context whose turn Hermes started by itself
(cron, unattended platforms, Kanban / process / delegation wake turns, a ``-q`` one of those ran, a Kanban
worker: ``agent.turn_lineage``) and whose
``approvals.<ctx>_mode`` is ``deny``, so an agent nobody asked cannot merge a PR, publish or edit a release,
delete or reconfigure a repository, change its secrets, start or stop its workflows,
write through the GitHub API or push to the default branch on its own. A feature-branch push stays allowed: Kanban workers and cron jobs push their
branches as normal work. Each description is the approval key ``command_allowlist`` accepts.
"""

import importlib
import re

from approval.detection import parser_budget as _parser_budget
from approval.detection.git_options import _GIT_PUSH_ARGS
from approval.detection.patterns import _CMDPOS, _RE_FLAGS, _SCAN_INCOMPLETE_DESCRIPTION, _lower_preserving_flags
from approval.detection.wrappers import hardline_detection_variants

def _legacy_git_anchored_push() -> str:
    """Build the anchored git-push matcher when cached v0.23.6 git_options lacks _GIT_ANCHORED_PUSH."""
    parens = r'\([^()\n]*\)'
    for _ in range(3):
        parens = r'\((?>[^()\n]|' + parens + r')*+\)'
    any_word = r'''(?:"[^"]*"|'[^']*'|\$''' + parens + r'''|`[^`\n]*`|[^\s;|&"'])++'''
    word = any_word + r'(?<!\bgit)'
    no_val = (r'(?:--no-pager|--paginate|--bare|--no-replace-objects|--no-lazy-fetch|--no-optional-locks'
              r'|--no-advice|--(?:literal|glob|noglob|icase)-pathspecs|--(?:html|man|info)-path|--version|--help|-[pPvh])')
    valued = "-c|--git-dir|--work-tree|--namespace|--exec-path|--super-prefix|--config-env|--attr-source"

    def _opt(w: str) -> str:
        return (rf'\s+(?:(?:{valued})\s+{w}|(?!{no_val}\s)(?:--[^\s=;|&"\'`$]++|-[^\s;|&"\'`$-])\s+'
                rf'(?!-|(?:push|reset|clean|branch)\s){w}(?=\s+-)|-(?:{w}|(?=\s)))')

    opt = _opt(word)
    return rf'\bgit(?>{opt})*(?:(?>{_opt(any_word)})(?<=\bgit)(?>{opt})*){{0,32}}\s+push\b'


# v0.23.6 processes cache approval.detection.git_options at boot before _GIT_ANCHORED_PUSH existed.
_git_options = importlib.import_module("approval.detection.git_options")
_GIT_ANCHORED_PUSH = getattr(_git_options, "_GIT_ANCHORED_PUSH", None) or _legacy_git_anchored_push()

GH_PR_MERGE_DESCRIPTION = "gh pr merge (merges a pull request)"
GH_API_WRITE_DESCRIPTION = "gh api write (POST/PUT/PATCH/DELETE or GraphQL mutation)"
GH_RELEASE_DESCRIPTION = "gh release create/delete"
GH_RELEASE_EDIT_DESCRIPTION = "gh release edit (changes a published release)"
GH_REPO_ADMIN_DESCRIPTION = "gh repo delete/edit/archive/unarchive/rename (removes a repository or changes its settings)"
GH_SECRET_WRITE_DESCRIPTION = "gh secret/variable set/delete (changes Actions secrets or variables)"
GH_ISSUE_REMOVE_DESCRIPTION = "gh issue delete/transfer (removes an issue from the repository)"
GH_WORKFLOW_RUN_DESCRIPTION = "gh workflow run (starts a workflow)"
GH_RUN_CONTROL_DESCRIPTION = "gh run rerun/cancel/delete (restarts, stops or removes a workflow run)"
GIT_PUSH_DEFAULT_BRANCH_DESCRIPTION = "git push to main/master (default branch)"
GIT_PUSH_ALL_DESCRIPTION = "git push --all/--mirror (includes the default branch)"

# `gh` at a command position, past its `-R/--repo <owner/repo>` option.
_GH = _CMDPOS + r'gh\b(?:\s++(?:-R|--repo)(?:\s++|=)[^\s;&|]++)*+\s++'
# A subcommand's own options (and one value each): `gh api -H X:y graphql`.
_GH_OPTS = r'(?:\s++-[^\s;&|]++(?:\s++[^\s;&|-][^\s;&|]*+)?)*?\s++'
# Before a verb, also read quoted values as one word: `gh secret --env "production us" set`. Either reading counts:
# the text has its escapes removed already (`it\'s` is `it's` here), so a quote may open nothing, and a reader that
# trusts quotes alone can run past the verb. The `gh api` rule keeps the plain reading: there the options lead to an
# exemption, and more ways to reach it would let more commands run.
_GH_QUOTED_WORD = r'''(?:'[^']*+'|"[^"]*+"|[^\s;&|])++'''
_GH_VERB_OPTS = (r'(?:' + _GH_OPTS + r'|(?:\s++(?=-)' + _GH_QUOTED_WORD + r'(?:\s++(?!-)' + _GH_QUOTED_WORD
                 + r')?)*?\s++)')
# Where a verb ends. `-R`'s value may stand before the verb, and a repository such as `run-llama/x` or
# `delete/x` is not the verb `run` or `delete`.
_VERB_END = r'\b(?![-/])'
# One command segment's words; a quoted string is one atom, so a quoted `-f` is not a flag.
_SEGMENT = r"""(?:[^;&|\n'"]|'[^']*'|"(?:[^"\\]|\\.)*")*?"""
# The same, ending at a `#` comment: an exemption is read only from real arguments (a scan stopping at
# a `#` inside a word fails toward refusing).
_ARGS = r"""(?:[^;&|\n'"#]|'[^']*'|"(?:[^"\\]|\\.)*")*?"""
# Where a shell word ends: a separator, a redirection, a closing paren, the end.
_WORD_END = r'(?=[\s;&|)<>]|$)'
_API_READ_METHOD = r"""(?:-X|--method)(?:\s++|=)?["']?(?:get|head)\b"""
# A real `--dry-run`/`-n` option of this push: quoted values, a `#` comment and a push option's
# value (`-o -n`) are not options, so a scan stopping at them fails toward refusing the push.
_PUSH_DRY_RUN = r'(?!' + _ARGS + r'(?<!\s-o)(?<!--push-option)\s(?:--dry-run|-n)' + _WORD_END + ')'
# Push arguments as shell words. An option that takes a value consumes it (`-o main` is not a branch),
# so the destination is read only from refspecs: the words after the repository (the first plain word,
# or `--repo`'s value). `git push main feature-x` pushes feature-x to a remote named main.
_WORD = r"""(?:[^\s;&|<>()'"#]|'[^']*'|"(?:[^"\\]|\\.)*")++"""
_VALUE_OPT = r'(?:-o|--push-option|--repo|--receive-pack|--exec)'
# A redirection is not an argument: the shell drops it, so `git push origin 2>/dev/null main` pushes main.
# A word never starts with a redirection's fd number (`2>x` reads one way only, so the scan stays linear).
_REDIRECT = r'\s*+[0-9]*+(?:&>>?|>>?&?|<<?)\s*+' + _WORD
_ARG_WORD = r'(?![0-9]*+[<>])' + _WORD
_PUSH_ARG = (r'(?:' + _REDIRECT + r'|\s++(?:' + _VALUE_OPT + r'\s++' + _WORD + r'|(?!' + _VALUE_OPT + r'\s)'
             + _ARG_WORD + '))')
_PUSH_OPTION = (r'(?:' + _REDIRECT + r'|\s++(?:' + _VALUE_OPT + r'\s++' + _WORD + r'|(?!' + _VALUE_OPT
                + r'\s)(?=-)' + _ARG_WORD + '))')
# Up to the repository: the options before the first plain word (possessive: one way to read them),
# then that word; or any arguments up to `--repo`'s value, after which every plain word is a refspec.
# Either way one lazy run follows, so the scan stays linear in the command's length.
_PUSH_TO_REPO = (r'(?:(?:' + _PUSH_OPTION + r')*+\s++(?!-)' + _ARG_WORD
                 + r'|(?:' + _PUSH_ARG + r')*?\s++--repo(?:=|\s++)' + _WORD + ')')
# A refspec whose destination is main/master: `main`, `HEAD:main`, `+main`, `:main` (delete),
# `refs/heads/master`. `feature-main` and `main-fix` are other branches.
_DEFAULT_BRANCH_REFSPEC = (r"""\s++["']?\+?(?:[^\s:;&|<>'"]*+:)?(?:refs/heads/)?(?:main|master)["']?"""
                           + _WORD_END)
_GRAPHQL_ENDPOINT = _GH_OPTS + r'''["']?graphql["']?''' + _WORD_END
# GraphQL queries read from a file or stdin cannot be inspected for `mutation`: fail closed. Only `-F` reads
# `@file` (`-f` sends it as text); it may follow `-i` in one word (`-iF`) and take its value glued or after `=`.
_GRAPHQL_OPAQUE_QUERY = (
    r'''\s["']?(?:--input(?:["']?(?:\s|$)|=)'''
    r'''|(?:(?-i:-i*F)(?:["']?\s++|=|(?=["']?query["']?=))|--field(?:["']?\s++|=))["']?query["']?=["']?@)'''
)
# The shell reads the file for every field flag: `-f query="$(cat FILE)"`, `$(<FILE)`, backticks. Text in single
# quotes stays text, and a here-document (`$(cat <<EOF`) keeps the query in the command: refused only
# when the word `mutation` follows.
_GRAPHQL_SHELL_READ_QUERY = (
    r'''\s["']?(?:-i*f(?:["']?\s++|=|(?=["']?query["']?=))|--(?:raw-)?field(?:["']?\s++|=))'''
    r'''(?:"?query"?|'query')="?(?:\$\(|`)\s*+(?:<(?!<)|(?:[\w.~-]*+/)*+cat\b(?:(?!\s*+(?:--?\s++|-)*+<<)|[\s\S]*?\bmutation\b))'''
)

REMOTE_WRITE_PATTERNS = [
    (_GH + r'pr' + _GH_VERB_OPTS + r'merge\b', GH_PR_MERGE_DESCRIPTION),
    (_GH + r'release' + _GH_VERB_OPTS + r'(?:create|new|delete|delete-asset)' + _VERB_END, GH_RELEASE_DESCRIPTION),
    # Its own key: an allowlisted create/delete does not let a job publish a draft or retag a release.
    (_GH + r'release' + _GH_VERB_OPTS + r'edit\b', GH_RELEASE_EDIT_DESCRIPTION),
    # The subcommands that are hard to undo or reach past the repository's code. Opening, reviewing, editing
    # and closing pull requests and issues stay allowed: that is the work unattended jobs are set up to do.
    (_GH + r'repo' + _GH_VERB_OPTS + r'(?:delete|edit|archive|unarchive|rename)' + _VERB_END, GH_REPO_ADMIN_DESCRIPTION),
    (_GH + r'(?:secret|variable)' + _GH_VERB_OPTS + r'(?:set|delete|remove)' + _VERB_END, GH_SECRET_WRITE_DESCRIPTION),
    (_GH + r'issue' + _GH_VERB_OPTS + r'(?:delete|transfer)' + _VERB_END, GH_ISSUE_REMOVE_DESCRIPTION),
    (_GH + r'workflow' + _GH_VERB_OPTS + r'run' + _VERB_END, GH_WORKFLOW_RUN_DESCRIPTION),
    (_GH + r'run' + _GH_VERB_OPTS + r'(?:rerun|cancel|delete)' + _VERB_END, GH_RUN_CONTROL_DESCRIPTION),
    (_GH + r'api\b' + _SEGMENT + r'''\s["']?(?:-X|--method)(?:\s++|=)?["']?(?:post|put|patch|delete)\b''',
     GH_API_WRITE_DESCRIPTION),
    (_GH + r'api\b[^;&|\n]*?\bgraphql\b[^\n]*?\bmutation\b', GH_API_WRITE_DESCRIPTION),
    (_GH + r'api(?=' + _GRAPHQL_ENDPOINT + r')' + _SEGMENT
     + r'(?:' + _GRAPHQL_OPAQUE_QUERY + r'|' + _GRAPHQL_SHELL_READ_QUERY + r')',
     GH_API_WRITE_DESCRIPTION),
    # Fields make `gh api` send a POST unless the method says otherwise. The `graphql` endpoint takes its
    # query as a field too, so that endpoint (the first word past the options, never a field's value) is
    # left to the GraphQL rules above.
    (_GH + r'api(?!' + _GRAPHQL_ENDPOINT + r')(?!' + _ARGS + r'\s' + _API_READ_METHOD
     + r')' + _SEGMENT
     + r'\s(?:-i*[fF]|--field|--raw-field|--input)', GH_API_WRITE_DESCRIPTION),
    (_CMDPOS + _GIT_ANCHORED_PUSH + _PUSH_DRY_RUN + _PUSH_TO_REPO + r'(?:' + _PUSH_ARG + r')*?' + _DEFAULT_BRANCH_REFSPEC,
     GIT_PUSH_DEFAULT_BRANCH_DESCRIPTION),
    (_CMDPOS + _GIT_ANCHORED_PUSH + _PUSH_DRY_RUN + _GIT_PUSH_ARGS + r'''\s["']?--(?:all|mirror|branches)\b''',
     GIT_PUSH_ALL_DESCRIPTION),
]
_COMPILED = [(re.compile(pattern, _RE_FLAGS), description) for pattern, description in REMOTE_WRITE_PATTERNS]


def detect_remote_writes(command: str) -> list[str]:
    """Description of every remote repository write in *command*, in rule order; each needs its own
    approval key, so allowlisting the merge does not let `gh pr merge 1 && git push origin main` push.
    Reads the same wrapper-peeled and carried variants as the hardline floor (`timeout 5 gh pr merge`,
    `sh -c "git push origin main"`); a command too complex to scan to the end counts as a write."""
    found: dict[str, None] = {}
    try:
        with _parser_budget.parser_budget(command):
            for variant in hardline_detection_variants(command):
                lowered = _lower_preserving_flags(variant)
                found.update((description, None) for pattern_re, description in _COMPILED
                             if description not in found and pattern_re.search(lowered))
    except (_parser_budget.ParserBudgetExceeded, RecursionError):
        found[_SCAN_INCOMPLETE_DESCRIPTION] = None
    return list(found)
