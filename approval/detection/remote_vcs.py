"""Remote repository writes that only a person may approve when nobody is present (#60056).

A turn a person asked for runs these with no prompt, as before: an attended session, or their own
``hermes chat -q``. The approval gate checks them only in a context whose turn Hermes started by itself
(cron, unattended platforms, Kanban / process / delegation wake turns) and whose
``approvals.<ctx>_mode`` is ``deny``, so an agent nobody asked cannot merge a PR, publish a release,
write through the GitHub API or push to the default branch on its own. A feature-branch push stays allowed: Kanban workers and cron jobs push their
branches as normal work. Each description is the approval key ``command_allowlist`` accepts.
"""

import re

from approval.detection import parser_budget as _parser_budget
from approval.detection.git_options import _GIT_PUSH, _GIT_PUSH_ARGS
from approval.detection.patterns import _CMDPOS, _RE_FLAGS, _SCAN_INCOMPLETE_DESCRIPTION, _lower_preserving_flags
from approval.detection.wrappers import hardline_detection_variants

GH_PR_MERGE_DESCRIPTION = "gh pr merge (merges a pull request)"
GH_API_WRITE_DESCRIPTION = "gh api write (POST/PUT/PATCH/DELETE or GraphQL mutation)"
GH_RELEASE_DESCRIPTION = "gh release create/delete"
GIT_PUSH_DEFAULT_BRANCH_DESCRIPTION = "git push to main/master (default branch)"
GIT_PUSH_ALL_DESCRIPTION = "git push --all/--mirror (includes the default branch)"

# `gh` at a command position, past its `-R/--repo <owner/repo>` option.
_GH = _CMDPOS + r'gh\b(?:\s++(?:-R|--repo)(?:\s++|=)[^\s;&|]++)*+\s++'
# A subcommand's own options (and one value each) before the verb: `gh pr -R o/r merge`.
_GH_OPTS = r'(?:\s++-[^\s;&|]++(?:\s++[^\s;&|-][^\s;&|]*+)?)*?\s++'
# One command segment's words; a quoted string is one atom, so a quoted `-f` is not a flag.
_SEGMENT = r'''(?:[^;&|\n'"]|'[^']*'|"(?:[^"\\]|\\.)*")*?'''
_API_READ_METHOD = r'''(?:-X|--method)(?:\s++|=)?["']?(?:get|head)\b'''
# A real `--dry-run`/`-n` option of this push: quoted values, a `#` comment and a push option's
# value (`-o -n`) are not options, so a scan stopping at them fails toward refusing the push.
_PUSH_DRY_RUN = (r'''(?!(?:[^;&|\n'"#]|'[^']*'|"(?:[^"\\]|\\.)*")*?(?<!\s-o)(?<!--push-option)'''
                 r'''\s(?:--dry-run|-n)(?=[\s;&|)]|$))''')
# A refspec whose destination is main/master: `main`, `HEAD:main`, `+main`, `:main` (delete),
# `refs/heads/master`. `feature-main` and `main-fix` are other branches.
_DEFAULT_BRANCH_REFSPEC = r'''\s["']?\+?(?:[^\s:;&|'"]*+:)?(?:refs/heads/)?(?:main|master)["']?(?=[\s;&|)]|$)'''

REMOTE_WRITE_PATTERNS = [
    (_GH + r'pr' + _GH_OPTS + r'merge\b', GH_PR_MERGE_DESCRIPTION),
    (_GH + r'release' + _GH_OPTS + r'(?:create|delete)\b', GH_RELEASE_DESCRIPTION),
    (_GH + r'api\b' + _SEGMENT + r'''\s["']?(?:-X|--method)(?:\s++|=)?["']?(?:post|put|patch|delete)\b''',
     GH_API_WRITE_DESCRIPTION),
    (_GH + r'api\b[^;&|\n]*?\bgraphql\b[^\n]*?\bmutation\b', GH_API_WRITE_DESCRIPTION),
    # Fields make `gh api` send a POST unless the method says otherwise. The `graphql` endpoint takes its
    # query as a field too, so that endpoint (the first word past the options, never a field's value) is
    # left to the mutation rule.
    (_GH + r'api(?!' + _GH_OPTS + r'graphql(?=[\s;&|)]|$))(?!' + _SEGMENT + r'\s' + _API_READ_METHOD + r')' + _SEGMENT
     + r'\s(?:-[fF]|--field|--raw-field|--input)', GH_API_WRITE_DESCRIPTION),
    (_CMDPOS + _GIT_PUSH + _PUSH_DRY_RUN + _GIT_PUSH_ARGS + _DEFAULT_BRANCH_REFSPEC,
     GIT_PUSH_DEFAULT_BRANCH_DESCRIPTION),
    (_CMDPOS + _GIT_PUSH + _PUSH_DRY_RUN + _GIT_PUSH_ARGS + r'''\s["']?--(?:all|mirror|branches)\b''',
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
