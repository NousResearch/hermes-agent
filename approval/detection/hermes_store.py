"""Shell-path patterns for the Hermes home and its protected stores (#109367).

The terminal approval gate (approval.detection.patterns) prompts before destructive verbs reach these
targets; the store list is HERMES_PROTECTED_SUBPATHS, shared with agent.file_safety's write deny.
"""
import re

from hermes_cli.home_data_layout import HERMES_PROTECTED_SUBPATHS

# The Hermes home itself and the application-owned stores the file tools refuse to write
# (HERMES_PROTECTED_SUBPATHS: state.db, sessions/, vault/, ...). Destroying them is recoverable only
# from backup, so destructive shell verbs on these targets prompt; reads and copies OUT stay clean.
_HERMES_HOME_ROOT = r'(?:~/\.hermes|(?:\$home|\$\{home\})/\.hermes|(?:\$hermes_home|\$\{hermes_home\}))'
_PATH_WORD_END = r'["\']?(?=[\s"\'`;|&<>()]|$)'
# A store, its SQLite sidecars (state.db-wal) or a path inside a directory store (sessions/x.jsonl).
# Neighbours such as state.db.bak or sessions-old.tar are not stores (agent.file_safety agrees).
_HERMES_STORE_NAME = (
    _HERMES_HOME_ROOT + r'/(?:' + '|'.join(
        re.escape(sub) + (r'(?:-wal|-shm|-journal)?' if sub.endswith('.db') else r'(?:/[^\s"\'`;|&<>()]*)?')
        for sub in HERMES_PROTECTED_SUBPATHS) + r')'
)
_HERMES_STORE_FILE = _HERMES_STORE_NAME + _PATH_WORD_END
# Overwrites inside credential directories must prompt (vault.key, MCP OAuth tokens, browser cookies).
# New session transcript files stay clean, as before; only the sessions/ root is an overwrite target.
_HERMES_STORE_ROOT = (
    _HERMES_HOME_ROOT + r'/(?:' + '|'.join(
        re.escape(sub) + (
            r'(?:-wal|-shm|-journal)?' if sub.endswith('.db')
            else r'/?' if sub == 'sessions' else r'(?:/[^\s"\'`;|&<>()]*)?'
        )
        for sub in HERMES_PROTECTED_SUBPATHS) + r')' + _PATH_WORD_END
)
_HERMES_HOME_BARE = rf'{_HERMES_HOME_ROOT}/?\*?{_PATH_WORD_END}'
_HERMES_STORE_PATH = rf'(?:{_HERMES_STORE_FILE}|{_HERMES_HOME_BARE})'
# `.backup ?OPTIONS? ?DB? FILE` (alias `.save`; sqlite3 takes `.bac`, `.sav` too) writes the open database over FILE.
# Only a store in the FILE place counts: `sqlite3 ~/.hermes/state.db ".backup /tmp/copy.db"` copies a store out. The
# command starts a word: a blank or an opening quote stands before the dot, not the rest of a file name
# (`ls /tmp/state.db.backup ~/.hermes/state.db`, `cmp "$copy".backup ~/.hermes/state.db`).
# FILE may be quoted once more inside the argument (`".backup \\"$HOME/.hermes/state.db\\""`; the home fold leaves the
# escape of the closing quote as a slash) or be a `file:` URI with a query. The command stands on the line of
# `sqlite3` or in its heredoc, up to the delimiter line (read for 500 lines, so many openers stay cheap).
_SQLITE3_COPY_ONTO_STORE = (
    r'sqlite3\b(?:[^\n]*|(?:(?!<<)[^\n;|&]|>&)*<<(?!<)-?[ \t]*["\']?(?P<sql_end>[^\s"\'<>;|&()]++)[^\n]*\n'
    r'(?:(?![ \t]*(?P=sql_end)[ \t]*(?:\n|$))[^\n]*\n){0,500}?[ \t]*)'
    r'(?<![^\s"\'])(?<![^\s=$(<\\;|&"\']["\'])\.(?:bac(?:k(?:up?)?)?|save?)\s+'
    r'(?:(?:[\w-]+|"[\w-]+"|\'[\w-]+\')\s+){0,3}["\']{0,2}(?:file:(?://)?)?'
    rf'{_HERMES_STORE_NAME}/?(?:\?[^\s"\'`;|&<>()]*)?{_PATH_WORD_END}')
