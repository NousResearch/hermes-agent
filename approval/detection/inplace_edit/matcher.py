"""The walker: `InPlaceHermesEditMatcher`, and the `ssh` recursion it ends on."""


from approval.detection.remote_power import UNREADABLE, _remote_command
from approval.detection.inplace_edit.policy import (
    _EDITOR_HINT_RE, _IN_PLACE_EDITORS, _file_operands, _protected_path_re, _protected_word,
    _resolve, _text_hit
)
from approval.detection.inplace_edit.shell import (
    _QUOTES_RE, _basename, _blocked, _carried, _has_unbalanced_quote, _pipes_into,
    _scope_cap, _scope_closers, _segment
)
from approval.detection.inplace_edit.find import (
    _find_words
)
from approval.detection.inplace_edit.launchers import (
    _LAUNCHERS, _command_name, _launched_editors, _launcher_words
)


_MAX_REMOTE_DEPTH = 3


def _cd_target(args: list[str], cwd: str | None) -> str | None:
    """Directory a `cd` lands in (`~` for a bare `cd`), or ``None`` when it cannot be resolved."""
    redirect_target = False
    for index, token in enumerate(args):
        if not token.strip("<>&"):  # a redirection operator (`2>`, `&>`, `>&1`)
            redirect_target = True
            continue
        if redirect_target:  # its target is a file, not the directory
            redirect_target = False
            continue
        if token.startswith("-") and token != "-":
            continue  # -L / -P / -e
        if token == "-":
            return None  # OLDPWD is not known here
        if token.isdigit() and args[index + 1:index + 2] and args[index + 1][:1] in "<>":
            continue  # the fd number of the redirection that follows (`2>`), not a directory name
        return _resolve(token, cwd)
    return "~"


def _editor_hit(
    editor: str, args: list[str], cwd: str | None, placeholder: str | None = None,
) -> str | None:
    """The protected path one in-place editor invocation rewrites, if any."""
    in_place, programs, operands = _file_operands(editor, args)
    if not in_place:
        return None
    # A program word is normally a script, but an in-place editor spelled with the policy file there
    # (`sed${IFS}-i ~/.hermes/config.yaml`, or an `-e ''` the normalizer empties) rewrites it too, and
    # the rows this replaced prompted for it.
    for word in (*operands, *programs):
        if _protected_word(word, cwd):
            return word
    # `find <path> … -exec sed -i … {} +` names its file at run time, so the search decides (see
    # `_find_target`): the caller passes that path only when it can reach a protected file.
    if placeholder is not None and (not operands or any("{}" in word for word in operands)):
        return placeholder
    return None


def _nested_find(tokens: list[str], offsets: list[int]) -> int | None:
    """Where a launcher's own argv starts running `find`, else ``None``."""
    return offsets[1] if len(tokens) > 1 and _basename(tokens[1]) == "find" else None


class InPlaceHermesEditMatcher:
    """An in-place editor whose FILE operand is a Hermes ``config.yaml`` / env file.

    The walk resolves operands the way the shell would: a `cd` into the home (or a profile) sets the
    directory for the command that follows it in the same shell, so
    `cd ~/.hermes && sed -i s/a/b/ config.yaml` and `cd $HERMES_HOME && perl -pi -e s/a/b/ .env` are
    the policy file. An absolute or home-relative operand needs no `cd`; `sed -i s/a/b/ README.md` and
    `~/.hermes/config.yaml.bak` stay clean. An `ssh host '<command>'` payload is inspected as the
    remote shell command it is.
    """

    def search(self, text: str) -> str | None:
        if "i" not in text or not _EDITOR_HINT_RE.search(text):
            return None
        if (hit := self._walk(text)) is not None:
            return hit
        # One unbalanced quote (`echo ${x#'}; sed -i ...`) puts the rest of the line inside a phantom
        # quote, where no command word is found. Read the same command again without quote syntax: the
        # operands stay operands (a quoted program is still the skipped program operand), and a body
        # the shell never sees as commands (`cat <<EOF` with a quote in it) ends on the path text.
        if not _has_unbalanced_quote(text):
            return None
        unquoted = _QUOTES_RE.sub("", text)
        return self._walk(unquoted) or _text_hit(unquoted)

    def _walk(self, text: str, depth: int = 0) -> str | None:
        from approval.detection.patterns import (
            _COMMAND_WRAPPER_WORDS, _deobfuscate_shell_word_for_detection,
            _iter_shell_command_word_spans, _shell_segment_tokens,
        )
        from approval.detection.self_repo_guard import _scope_keys

        spans = sorted(_iter_shell_command_word_spans(text))
        # Each word's own enclosing `(`/`$(`/backtick: an assignment or an option value before it
        # (`FOO=$(true) cd X`, `sudo -u $(whoami) cd X`) opened and closed its own scope.
        scopes = _scope_keys(text, [word_start for word_start, _end, _word in spans])
        closers = _scope_closers(text)  # every scope's closer, in one pass over the command
        directories: dict[tuple[int, ...], str | None] = {(): None}  # what each shell scope reached
        execdir: list[tuple[int, int, tuple[int, ...]]] = []  # each `find … -execdir CMD` command's text
        pending: dict[tuple[int, ...], str | None] = {}  # the `cd` its next command will see
        last_end: dict[tuple[int, ...], int] = {}  # end of the last command read in that scope
        for word_start, word_end, word in spans:
            scope = scopes[word_start]
            chain = [scope[:depth_] for depth_ in range(len(scope), -1, -1)]
            cap = _scope_cap(text, scope, closers, word_start)
            segment = _segment(text, word_start, cap)
            deobfuscated = _deobfuscate_shell_word_for_detection(word)
            # A wrapper's segment runs on into the program after it, so only a program word ends a
            # command; the end is what tells a later word it is inside this one.
            command_end = (word_end if _basename(deobfuscated) in _COMMAND_WRAPPER_WORDS
                           else word_start + len(segment))
            # A scope whose own command is still open (`echo $(` around us) has an end past this word:
            # its text is inside that command, so the gap starts after every *finished* one.
            gap = text[max((end for key in chain if (end := last_end.get(key, 0)) <= word_start),
                           default=0):word_start]
            for key in chain:
                if word_start < last_end.get(key, 0):
                    continue  # inside that scope's still-open command: the `$(true)` of `cd /tmp/$(true)`
                # The `cd` this scope was about to reach: an operator between it and this command (a
                # pipe binding the command that ran it) means it never moved this shell.
                if key in pending:
                    if _blocked(text[last_end.get(key, 0):word_start]):
                        pending.pop(key)
                    else:
                        directories[key] = pending.pop(key)
                last_end[key] = command_end
            directory = _carried(chain, directories)
            directories[scope] = directory
            name = _command_name(deobfuscated)
            if name is None:
                continue
            # A launcher's own argv is read with the redirect-aware reader: its own segment for
            # `busybox`/`xargs` (`xargs < files.txt sed -i …`, `2>&1`), and the expression reader for
            # `find`, whose `-exec … ;` actions and escaped groups spend the segment's boundaries.
            if name == "find":
                actions: list[tuple[int, int]] = []
                tokens = _find_words(text, word_start, cap, actions)
                execdir.extend((begin, finish, scope) for begin, finish in actions)
            elif name in _LAUNCHERS:
                offsets: list[int] = []
                tokens = _launcher_words(segment, offsets)
                find_offset = _nested_find(tokens, offsets)
                if find_offset is not None:
                    # A `busybox`/`xargs` that runs `find` hands it a whole expression, `\;` included:
                    # only the find reader walks past an action's own `;`, so read it from the text.
                    actions: list[tuple[int, int]] = []
                    tokens = [tokens[1], *_find_words(text, find_offset, cap, actions)]
                    execdir.extend((begin, finish, scope) for begin, finish in actions)
            else:
                tokens = _shell_segment_tokens(segment, 0)
            if tokens is None:  # quoting the tokenizer cannot read: fall back to the path text
                if name in _IN_PLACE_EDITORS and _protected_path_re().search(segment):
                    return segment
            elif name == "cd":
                # A `cd` piped from another process (`ls | cd X`) never moves this shell; one that is
                # merely backgrounded (`cd X &`) still ran here, and the operator after it decides.
                if not _pipes_into(gap):
                    pending[scope] = _cd_target(tokens[1:], directory)
            elif name in _LAUNCHERS:
                if (hit := self._launcher_hit(name, tokens[1:], directory)) is not None:
                    return hit
            elif name == "ssh":
                if (hit := self._remote_hit(_segment(text, word_end, cap), depth)) is not None:
                    return hit
            elif (hit := _editor_hit(
                    name, tokens[1:], None if any(  # the command of a `find … -execdir` action
                        begin <= word_start < finish and owner == scope
                        for begin, finish, owner in execdir) else directory)) is not None:
                return hit
        return None

    def _launcher_hit(self, name: str, args: list[str], cwd: str | None) -> str | None:
        """The protected path an in-place editor behind a launcher (`busybox`, `xargs`, `find`) rewrites."""
        for family, launched, placeholder, directories in _launched_editors(name, args, cwd):
            for directory in directories:
                if (hit := _editor_hit(family, launched, directory, placeholder)) is not None:
                    return hit
        return None

    def _remote_hit(self, rest: str, depth: int) -> str | None:
        """The protected path an `ssh [options] host <command>` payload rewrites, read as ssh does."""
        if depth >= _MAX_REMOTE_DEPTH:
            return None
        remote = _remote_command(rest)
        if remote == UNREADABLE:  # a redirect among ssh's own words: read the text instead
            return _text_hit(rest)
        return self._walk(remote, depth + 1) if remote else None
