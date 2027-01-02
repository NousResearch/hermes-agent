"""Approval rules for writes into the Windows system folders (``C:\\Windows``, ``Program Files``, ``ProgramData``).

The Windows counterpart of the ``/etc`` write rules, as regex text. The rules read several detection variants of one
command: escapes stripped (``C:\\Program Files`` from ``C:\\\\Program\\ Files``), every backslash as ``/``, and escaped
blanks as ``_`` (``C:/Program_Files``), the only one that shows where an unquoted path with blanks ends.
"""

# One of the folders at a drive root, in the spellings a shell on Windows uses: `C:/Windows`, Git Bash `/c/Windows`,
# WSL `/mnt/c/Windows`, Cygwin `/cygdrive/c/Windows`. Input is lowercased, option words excepted.
# The quote lets the name alone be quoted: `/c/"Program Files"/app`.
_FOLDER = (r'(?:[a-z]:|/(?:mnt/|cygdrive/)?[a-z])[/\\]+["\']?'
           r'(?:windows|program[ _]files(?:[ _]\(x86\))?|programdata)')
# A file below the folder: what a redirect, `tee` and `sed -i` write. `C:/Windows.old` and `C:/Windows\ Backup` are
# other folders; the backslash of the latter may have become a `/`, so a blank after the separator does not count.
_FILE = r'["\']?' + _FOLDER + r'["\']?[/\\]+["\']?[^\s/\\"\']'
# The folder itself or anything below it. After a plain `program files` a blank is part of a longer name.
_PATH = (r'(?:"' + _FOLDER + r'(?:[/\\"]|$)|\'' + _FOLDER + r'(?:[/\\\']|$)|'
         + _FOLDER + r'(?:[/\\"\';&|)<>`]|(?<!program files)\s|$))')


def _words(command: str) -> str:
    """The words after *command*, up to the end of that ONE command: a `;`, `|`, line break, comment or an `&` that is
    no part of a redirect. A quoted word may hold any of these, and the operand of a `<` is only read.

    Stops at the next *command* too: its own match covers the rest, so a run of them is not rescanned from each one.
    Every alternative starts on a different character, so a failed match never splits a run in two ways."""
    return (r'(?:(?!' + command + r')(?:"[^"\n]*"|\'[^\'\n]*\'|<[ \t]*+(?:"[^"\n]*"|\'[^\'\n]*\'|[^\s;&|"\'<>])*+'
            r'|(?<=[<>])&|(?<![<>])&(?=>)|[ \t](?!#)|[^\n;&|"\'< \t]))*')


# `-t DIR` and `--target-directory=DIR` (also abbreviated). `-T` takes no value.
_INTO = r'(?:(?-i:-[a-zA-Z]*t[ \t]+|-t)|--t[a-z-]*(?:=|[ \t]+))'
_COPY = r'(?<![-\w])(?:cp|mv)\b'  # `-cp` is another program's option (a Java class path)
# The rest of a `cp` that plainly copies to another place: whole words, options without a separate value, redirects,
# then the end. The last word, or the value of `-t`, is not in the folder. Any spelling this does not read still asks:
# a quoted word that starts like the text between two others, a `}` that ends a block, a backtick or `#` inside a word.
# One detection variant breaks the line after the `&` of `2>&1`.
_CP_WORD = (r'(?:(?!' + _COPY + r'|(?<=[ \t])(?:\}(?=[\s;&|)"\']|$)|:::|\*>))'
            r'(?:"(?![ \t<>])[^"\n]*(?<![<> \t])"|\'(?![ \t<>])[^\'\n]*(?<![<> \t])\''
            r'|\([^\s()]*\)|(?<![ \t])#|[^\s;&|"\'<>()`#]))++')
_CP_OPTIONS = (r'(?:[ \t]++(?:(?-i:-[abdfHilLnPpRrsTuvxZ]++|--(?![st]|no-p[a-z-]*+[ \t])[a-z-]*+(?:=[^\s;&|"\'<>()`#]*+)?))'
               r'(?![^\s;&|)<>`"\']))*')
_CP_WORDS = r'(?:' + _CP_OPTIONS + r'[ \t]++(?!-)' + _CP_WORD + r')*' + _CP_OPTIONS
_CP_END = (r'["\']?(?:[ \t]*+(?:\d*+|&)(?:>>?|<)(?:&(?=[ \t]*\n)|&?[ \t]*+' + _CP_WORD + r'))*+[ \t]*+'
           r'(?:$|[\r\n;&|]|(?<=[ \t])#|[)`](?=[\s;&|)`"\']|$))')
_COPY_ELSEWHERE = (r'(?:\.exe)?(?:' + _CP_WORDS + r'[ \t]++(?:(?-i:-[abdfHilLnPpRrsuvxZ]*+t)[ \t]++|--target-directory[= \t])'
                   r'(?!' + _PATH + r')' + _CP_WORD + _CP_WORDS + _CP_END + r'|(?!' + _words(_COPY) + r'[ \t]' + _INTO + r')'
                   + _CP_WORDS + r'[ \t]++(?!-|(?:\d+|\{\w+\})[<>]|["\'];|' + _PATH + r')' + _CP_WORD + _CP_OPTIONS + _CP_END + r')')
_TEE = r'\btee\b'
# `sed` as a command, behind any launcher (`ssh host sed`, `sudo -u me sed`), but not as the word a search tool looks
# for (`grep sed -in FILE`). The words before it hold none of the characters a start follows, so no word is read twice.
_SED = (r'(?:^|(?<=[\n;&|(){}`"\']))[ \t]*+'
        r'(?:(?!(?:[^\s;&|(){}`"\']*/)?(?:sed|\w*grep|rg|ag|ack|findstr)(?:\.exe)?[ \t])[^\s;&|(){}`"\']++[ \t]++)*+'
        r'(?:[^\s;&|(){}`"\']*/)?sed(?:\.exe)?(?=[ \t])')
# `-i`, alone or after options without a value (`-Ei.bak`), and `--in-place`; not `--quiet` or `--line-length=5`.
_IN_PLACE = r'(?:(?-i:-[nErsuzb]*[iI])|--i[a-z-]*)'


def windows_system_write_patterns() -> list[tuple[str, str]]:
    """Rules that ask before a redirect, ``tee``, ``sed -i``, ``cp`` or ``mv`` writes into such a folder.

    A plain ``cp`` out of the folder is a read and stays quiet; ``mv`` out of it changes the folder.
    The command rules read one command only, because programs under ``Program Files`` are often named by their
    full path in the command or on the line that follows."""
    copy = "copy/move file into Windows system folder"
    copy_words, sed_words = _words(_COPY), _words(_SED)
    in_place = sed_words + r'[ \t]' + _IN_PLACE
    # After a quoted word, a `sed` can be a file name (`sed -i 's/a/b/' sed FILE`). Read on past it, unless it has an
    # in-place flag of its own: then its own match covers the rest, and a run of them is not rescanned from each one.
    past_file_name = r'(?:(?<=["\'])(?=' + _SED + r'(?!' + in_place + r'))[ \t](?!#)' + sed_words + r')*'
    return [
        (r'>>?\s*' + _FILE, "overwrite file in Windows system folder via redirection"),
        (_TEE + _words(_TEE) + r'[ \t]' + _FILE, "overwrite file in Windows system folder via tee"),
        (_SED + r'(?=' + in_place + r')' + sed_words + past_file_name + r'[ \t]' + _FILE,
         "in-place edit in Windows system folder"),
        (r'(?<![-\w])cp\b(?!' + _COPY_ELSEWHERE + r')' + copy_words + r'[ \t]' + _INTO + r'?' + _PATH, copy),
        (r'(?<![-\w])mv\b' + copy_words + r'[ \t]' + _INTO + r'?' + _PATH, copy),
    ]
