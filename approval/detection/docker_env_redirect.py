"""Docker/podman daemon-redirect environment assignments, structurally detected.

``DOCKER_HOST``/``DOCKER_CONTEXT``/``CONTAINER_HOST``/``CONTAINER_CONNECTION`` assignments were
first matched by a positionless regex, which flagged any occurrence of ``DOCKER_HOST=...`` —
including a quoted ``echo``/``printf`` argument printing the variable (``echo "DOCKER_HOST=$DOCKER_HOST"``),
so read-only diagnostics were escalated to the approval gate (#169684). The assignment only
redirects a daemon when the shell runs it as a command-prefix assignment (``DOCKER_HOST=x docker ps``)
or as an ``export`` argument (the assignment outlives the command). This module walks the same
command-position word spans the rest of detection uses and fires only there; wrapper prefixes
(``sudo env DOCKER_HOST=x ...``) are accepted with the option/operand tables from ``patterns``.
"""

import os
import re

DOCKER_ENV_REDIRECT_DESCRIPTION = (
    "docker/podman daemon redirect via environment (DOCKER_HOST/CONTAINER_HOST)"
)
# The assignment-name table of the replaced regex, matched case-insensitively as the module-wide
# detection flags did (a lowercase `docker_host=` names the same env var).
_REDIRECT_ASSIGNMENT_RE = re.compile(
    r"(?:docker_host|docker_context|container_host|container_connection)=\S+", re.IGNORECASE)

# Launchers whose argument is a command string executed elsewhere (a remote or nested shell):
# `ssh host "cmd"`, `plink host "cmd"`, `kubectl exec pod -- sh -c "cmd"`, `ansible -m shell -a "cmd"`.
_REMOTE_COMMAND_LAUNCHERS = frozenset({"ssh", "plink", "mosh", "ansible", "kubectl"})

# Literal prefilter for the executed-string walk: it only reads strings of a shell carrier
# (`eval`/`bash`/`source`/`.`), a remote-command launcher or a `env -S` split. The word
# boundary keeps `sshd`, `evaluate` and `envoy` out; the plain names bound the expensive
# structured walk, one regex pass over the raw text instead.
_CARRIER_OR_LAUNCHER_RE = re.compile(
    r"\b(?:eval|bash|sh|zsh|ksh|dash|source|ssh|plink|mosh|ansible|kubectl|env)(?![\w.-])",
    re.IGNORECASE)


class _DockerEnvRedirectMatcher:
    """``search`` over each command start, mirroring the interface of the regex it replaced. The
    walk is linear in the number of command-position words, the budgeted scanner does the lexing.

    Imported lazily from ``patterns`` (which imports this module at load for the description and
    the matcher class): the shared tables and word readers live there.
    """

    def search(self, text: str):
        from approval.detection.patterns import _iter_shell_command_starts
        from approval.detection.wrappers import _is_query_option
        for start in _iter_shell_command_starts(text):
            word = self._command_prefix_assignment(text, start, _is_query_option)
            if word is not None:
                return word
        # Strings another program runs as shell code: a remote-command launcher's quoted argument
        # (`ssh host "cmd"`), a stage piped into a shell (`printf "%s" "cmd" | sh`), a shell
        # carrier's quoted argument (`eval "cmd"`) or env's split string (`env -S "cmd"`). The
        # plain `sh -c` carriers already surface their payloads as their own detection variants
        # for the walk above; these shapes do not, so the payload strings are read here.
        return self._executed_string_assignment(text)

    @staticmethod
    def _executed_string_assignment(text: str) -> str | None:
        from approval.detection.patterns import (
            _contains_shell_carrier, _deobfuscate_shell_word_for_detection, _env_split_payload,
            _iter_shell_command_word_spans, _iter_top_level_shell_segments,
            _mask_quoted_prose, _PIPE_LOOKUP_ONLY_RE, _PIPE_OPERATOR_RE, _PIPE_SINK_RE,
            _shell_segment_tokens,
        )
        # A cheap literal prefilter bounds the walk on big inputs (a heredoc body can be tens of
        # thousands of lines): no operator, no launcher and no carrier means no executed string.
        if "|" not in text and ">(" not in text and not _CARRIER_OR_LAUNCHER_RE.search(text):
            return None
        # A shell reading a pipe (`printf "%s" "cmd" | sh`, with the same sink/launcher/
        # lookup grammar as the pipe-remote rule) runs the previous stage's output as
        # code: an assignment in the text it reads is one it executes. The quoted words
        # are the DATA that flows down the pipe, so the stage is read raw, not
        # quote-masked. The sink match anchors at the operator, so the stage text the
        # sink reads is the text before the match; earlier sinks' stages end inside it.
        op = _PIPE_OPERATOR_RE.search(text)
        while op is not None:
            sink = _PIPE_SINK_RE.match(text, op.start())
            if sink and not _PIPE_LOOKUP_ONLY_RE.match(text, op.end()):
                stage = text[:op.start()]
                if _REDIRECT_ASSIGNMENT_RE.search(stage):
                    return stage
            op = _PIPE_OPERATOR_RE.search(text, op.end())
        for segment in _iter_top_level_shell_segments(text):
            # A shell carrier in the segment runs its quoted arguments as code (`eval "cmd"`), and
            # the pipe-sink shape (`printf "%s" "cmd" | sh`) is a carrier segment too. The masked
            # read keeps quoted PROSE out while the executable payload stays.
            if _contains_shell_carrier(segment) and _REDIRECT_ASSIGNMENT_RE.search(
                    _mask_quoted_prose(segment)):
                return segment
            for _, _, word in _iter_shell_command_word_spans(segment):
                name = os.path.basename(
                    re.split(r"[\\/]", _deobfuscate_shell_word_for_detection(word))[-1]
                ).removesuffix(".exe").lower()
                tokens = _shell_segment_tokens(segment, 0)
                payload = None
                if name == "env" and tokens:
                    payload = _env_split_payload(tokens)
                elif name in _REMOTE_COMMAND_LAUNCHERS and tokens and len(tokens) > 1:
                    payload = " ".join(tokens[1:])
                if payload and _REDIRECT_ASSIGNMENT_RE.search(payload):
                    return payload
        return None

    @staticmethod
    def _command_prefix_assignment(text: str, start: int, _is_query_option) -> str | None:
        from approval.detection.patterns import (
            _COMMAND_WRAPPER_NON_EXECUTING_OPTIONS,
            _COMMAND_WRAPPER_OPTIONS_WITH_ARG,
            _COMMAND_WRAPPER_POSITIONAL_ARGS,
            _COMMAND_WRAPPER_WORDS,
            _ENV_ASSIGNMENT_RE,
            _SHELL_REDIRECTION_RE,
            _deobfuscate_shell_word_for_detection,
            _read_shell_word,
        )
        # Words after which the shell still accepts assignments or another wrapper before the
        # executable. `export`/`set` persist the assignment (the danger the rule exists for);
        # _COMMAND_WRAPPER_WORDS tracks the prefix wrappers the command-position walker accepts.
        redirect_prepositions = _COMMAND_WRAPPER_WORDS | {"export", "set"}
        pos, wrapper, options, positionals = start, None, True, 0
        while pos < len(text):
            redirect = _SHELL_REDIRECTION_RE.match(text, pos)
            if redirect:
                _, pos, _ = _read_shell_word(text, redirect.end())
                continue
            word_start, pos, word = _read_shell_word(text, pos)
            if word_start == pos:
                return None
            if _REDIRECT_ASSIGNMENT_RE.search(_deobfuscate_shell_word_for_detection(word)):
                return word
            if _ENV_ASSIGNMENT_RE.fullmatch(word):
                continue
            name = os.path.basename(
                re.split(r"[\\/]", _deobfuscate_shell_word_for_detection(word))[-1]).lower()
            if name in redirect_prepositions:
                if wrapper is None:
                    wrapper, options = name, True
                    positionals = _COMMAND_WRAPPER_POSITIONAL_ARGS.get(name, 0)
                continue
            if wrapper and options and word.startswith("-"):
                option = word.split("=", 1)[0]
                if wrapper == "env" and (option == "--split-string" or word.startswith("-S")):
                    return None  # _env_split_payload surfaces the payload as its own variant
                queries = _COMMAND_WRAPPER_NON_EXECUTING_OPTIONS.get(wrapper, set())
                if option in queries or (wrapper == "command" and not option.startswith("--")
                                         and set(option[1:]) & {"v", "V"}) or (
                        wrapper == "sudo" and _is_query_option("sudo", option)):
                    return None  # query mode takes no command
                if "=" not in word and option in _COMMAND_WRAPPER_OPTIONS_WITH_ARG.get(wrapper, set()):
                    _, pos, _ = _read_shell_word(text, pos)  # the option's operand is data
                    continue
                continue
            if positionals:
                positionals -= 1
                continue
            return None
        return None
