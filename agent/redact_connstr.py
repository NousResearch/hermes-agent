"""Keyword/value connection-string password masking for agent.redact.

ADO.NET / ODBC / JDBC ``Host=db;Password=…`` and libpq ``host=db password=…`` conninfo, and the
Azure ``AccountKey=``/``SharedAccessSignature=`` rule; the URL form (``scheme://user:pass@host``)
stays in agent/redact.py.
"""

import re

from agent.redaction.lazy_pattern import lazy_compile


# Azure connection-string keys. They are ``Name=value`` inside a quoted string, so
# every ENV pass declines them: the name is mixed case and carries no underscore boundary.
# The key must open a connection-string segment (start, ``;``, ``,``, a URL ``?``/``&``, a quote or whitespace before
# it, no space around ``=``): ``this.accountKey = x`` / ``dt.PrimaryKey = new …`` in source
# read through read_file or a terminal stays byte-identical, or the agent cannot patch it.
# A spaced ``AccountKey = …`` (ini files, PowerShell) only counts when the value is a
# 16+ char base64 run carrying a digit, which an identifier like ``config.Key`` or
# ``StorageAccountKeyFromVault`` is not.
_CONNSTR_SECRET_KEY_RE = lazy_compile(
    r"(?P<flag>(?<![^;,?&'\"\s])(?:AccountKey|SharedAccessKey|(?P<sas>SharedAccessSignature))"
    r"(?:=|[ \t]*+=[ \t]*+(?=[A-Za-z+/]*[0-9])(?=[A-Za-z0-9+/]{16,}={0,2}(?![\w.(]))))"
    # A SAS value is itself a query string (``sv=…&sig=…``): it runs through the ``sig=``
    # parameter and stops there, or at a ``;`` / ``)`` / ``,`` / ``|`` / backtick delimiter.
    r"(?P<value>(?(sas)(?:(?!sig=)[^;\s'\"&),`|]++&)*+(?:sig=)?[^;\s'\"&),`|]*+|[^;\s'\"&]+))",
    re.IGNORECASE,
)
_CONNSTR_GATE = lazy_compile(r"(?:AccountKey|SharedAccessKey|SharedAccessSignature)", re.IGNORECASE)


# Keyword/value connection strings (ADO.NET, Npgsql, ODBC, JDBC SQL Server):
# ``Host=db;Username=app;Password=s3cret;Database=x``, and libpq's space-delimited conninfo
# (``psql "host=db user=app password=s3cret dbname=x"``). _DB_CONNSTR_RE only covers the
# ``scheme://user:pass@`` URL form, so a .NET connection string printed by ``kubectl get
# configmap``, ``cat appsettings.json`` or ``env`` leaked its password verbatim.
#
# Every key pattern starts AT the key name behind a fixed-width lookbehind. A leading
# ``(?:^|[;\s])\s*`` rescans runs of whitespace from every start position: quadratic, and
# a 16K-space line took ~30s. Value extents are found by _kv_value_end, not by regex, so
# each grammar (ODBC braces, ADO.NET doubled quotes, libpq backslash escapes) is exact.
_KV_KEY_BOUNDARY = r"(?<![^\s;\"'])"
_KV_CONNSTR_PW_RE = lazy_compile(
    _KV_KEY_BOUNDARY + r"(?:password|pwd)[ \t]*=[ \t]*", re.IGNORECASE)
_KV_CONNSTR_GATE_RE = lazy_compile(r"(?:password|pwd)\s*=", re.IGNORECASE)
# A ``password=``/``pwd=`` key is only treated as a connection-string field when its line
# also carries a companion connection key (``host=``, ``user=``, ``dbname=``...). Keeps prose
# (``the password= field``), form bodies (handled by _redact_form_body) and lone CLI flags out.
_KV_CONNSTR_KEYS = (
    r"host|server|data\s+source|address|addr|network\s+address|user\s*id|uid|"
    r"user(?:name)?|database|dbname|hostaddr|initial\s+catalog|port")
_KV_CONNSTR_COMPANION_RE = lazy_compile(
    _KV_KEY_BOUNDARY + r"(?:" + _KV_CONNSTR_KEYS + r")[ \t]*=", re.IGNORECASE)
# ``;``-delimited grammar (ADO.NET/ODBC/JDBC) when a ``;`` is followed by a known field.
# libpq values may contain a bare ``;`` (``password=a;b dbname=x``), so a ``;`` alone
# does not decide the grammar.
_KV_SEMICOLON_FIELD_RE = lazy_compile(
    r";[ \t]*(?:" + _KV_CONNSTR_KEYS + r"|password|pwd|driver|encrypt|pooling|"
    r"integrated\s+security|trusted_connection|trustservercertificate|sslmode|ssl\s+mode|"
    r"timeout|connect(?:ion)?\s+timeout|application\s+name|search\s+path)[ \t]*=",
    re.IGNORECASE)


# ``{0}`` / ``{pw}`` / ``{cfg['pw']}`` / ``{pw!r}`` / ``{ get_pw() }``: a str.format, f-string or C#
# interpolation slot. An ODBC-braced literal is the rest: ``;`` inside, a ``}}`` escape, or content
# that does not open like an expression (``{Zq7x;LmP2}``).
# ``@ $ & #`` and a ``!`` that is not a ``!r``/``!s``/``!a`` conversion never appear in such a slot but
# do in passwords (``{P@ssw0rd!}``, ``{Tr0ub4dor&3}``).
_FORMAT_SLOT_RE = lazy_compile(r"\{\s*+(?:[A-Za-z0-9_](?:[^;{}@$&#!]|![rsa](?=\s*+[:}]))*+)?\}")


# A quote inside an unquoted value is literal (``Password=it's-secret``) unless it closes the
# string that wraps the connection string: then end of line, a delimiter or an operator
# (``'…'.format(a)``, ``"…"+suffix``, ``'…'&& echo``) follows it.
_WRAPPER_CLOSE_FOLLOWERS = frozenset(" \t\r\n,;)]}>/.+&|")


def _closes_wrapper(line: str, j: int) -> bool:
    return j + 1 >= len(line) or line[j + 1] in _WRAPPER_CLOSE_FOLLOWERS


def _kv_value_end(line: str, i: int, semicolon: bool) -> int:
    """End index of the value starting at ``line[i]``; the scan never backtracks."""
    n = len(line)
    if i >= n:
        return i
    c = line[i]
    if semicolon:
        if c == "{":  # ODBC braced value, ``}}`` escapes a brace
            j = i + 1
            while j < n:
                if line[j] == "}":
                    if j + 1 < n and line[j + 1] == "}":
                        j += 2
                        continue
                    return j + 1
                j += 1
            return n
        if c in "\"'":  # ADO.NET quoting, doubled quote escapes
            j = i + 1
            while j < n:
                if line[j] == c:
                    if j + 1 < n and line[j + 1] == c:
                        j += 2
                        continue
                    return j + 1
                j += 1
            return n
        j = i
        while j < n and line[j] not in ";\r\n" and not (line[j] in "\"'" and _closes_wrapper(line, j)):
            j += 1
        while j > i and line[j - 1] in " \t":  # trailing padding stays visible
            j -= 1
        return j
    # libpq conninfo: quoted or unquoted, backslash escapes any character.
    if c in "\"'":
        j = i + 1
        while j < n:
            if line[j] == "\\":
                j += 2
                continue
            if line[j] == c:
                return j + 1
            j += 1
        return n
    j = i
    while j < n:
        if line[j] == "\\":
            j += 2
            continue
        # A closing quote is the shell quoting that wraps the conninfo.
        if line[j] in " \t\r\n" or (line[j] in "\"'" and _closes_wrapper(line, j)):
            break
        j += 1
    return min(j, n)


def _redact_kv_connection_line(line: str, code_file: bool) -> str:
    if not _KV_CONNSTR_GATE_RE.search(line) or not _KV_CONNSTR_COMPANION_RE.search(line):
        return line
    semicolon = _KV_SEMICOLON_FIELD_RE.search(line) is not None
    # ``scanned`` also covers skipped template values: ``${'…}`` can run to end of line, and
    # rescanning that tail from every later key is quadratic.
    out, pos, scanned = [], 0, 0
    for m in _KV_CONNSTR_PW_RE.finditer(line):
        if m.start() < scanned:  # inside a value already scanned
            continue
        vstart = m.end()
        vend = _kv_value_end(line, vstart, semicolon)
        value = line[vstart:vend]
        # ``the pwd= flag``: space after ``=`` but not before it is prose, not an empty value followed
        # by the next word. Padding on both sides (``password = x``) is still a conninfo field.
        eq = line.rindex("=", m.start(), m.end())
        if not value or (not semicolon and line[m.end() - 1] in " \t" and line[eq - 1] not in " \t"):
            continue
        scanned = vend  # after the prose check: ``the pwd= password=x`` still masks ``x``
        bare = value.strip("\"'")
        # Templates, not credentials: ``Password={0}``, ``Password=${DB_PASS}``, ``{pw}``. ODBC braces a
        # literal value (``PWD={Zq7x;LmP2}``), so on a ``;`` line only a format slot or an identifier
        # counts as a template; ``cat appsettings.json`` output is read as code_file.
        # A value that holds another key (``${a'Password=x}``) is not a template: skipping it would
        # also skip that key, as ``scanned`` now covers the whole value.
        if code_file and bare.startswith(("{", "${")) and bare.endswith("}") and (
                not semicolon or bare.startswith("${") or _FORMAT_SLOT_RE.fullmatch(bare)) and (
                not _KV_CONNSTR_PW_RE.search(line, vstart, vend)):
            continue
        if value[0] == "{" and semicolon:
            masked = "{***}"
        elif value[0] in "\"'" and len(value) > 1 and value[-1] == value[0]:
            masked = f"{value[0]}***{value[0]}"
        else:
            masked = "***"
        out.append(line[pos:vstart])
        out.append(masked)
        pos = vend
    if not out:
        return line
    out.append(line[pos:])
    return "".join(out)


def _redact_kv_connection_strings(text: str, code_file: bool) -> str:
    """Mask ``Password=``/``Pwd=`` values inside keyword/value connection strings, one
    companion-key scan per line."""
    return "".join(_redact_kv_connection_line(line, code_file)
                   for line in text.splitlines(keepends=True))
