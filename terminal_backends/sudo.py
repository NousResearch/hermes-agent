"""Sudo password plumbing and shell-command rewrites for the terminal tool: per-scope
password cache, /dev/tty prompt, the quote-aware shell scanner behind the real-sudo rewrite
(``sudo -S -p ''``) and the compound-background brace-group rewrite, and the NOPASSWD probe.
Split out of ``tools/terminal_tool.py``; every public/patched name is re-imported there so
``tools.terminal_tool.<name>`` keeps resolving (and monkeypatching) as before."""

import hashlib
import logging
import math
import os
import platform
import re
import shlex
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextvars import ContextVar

from agent.redact_secret_sources import MIN_KNOWN_SECRET_CHARS, publish_secret_source_values
from hermes_cli.config import cfg_get
from hermes_cli.config_backend import ConfigBackendUnavailable
from hermes_cli.config_effective import load_user_config_effective
from hermes_constants import get_hermes_home
from terminal_backends.sudo_askpass import SUDO_ASKPASS_PREFIX, SUDO_ASKPASS_SUFFIX
from utils import env_var_enabled

# Log-record parity with the origin module.
logger = logging.getLogger("tools.terminal_tool")

# Interactive sudo password cache, scoped to the session key when present, else callback
# identity (ACP / CLI), else the current thread — so one session can never reuse another's
# cached password in a long-lived process.
_sudo_password_cache: dict[str, str] = {}
_sudo_password_cache_lock = threading.Lock()
# scope -> (monotonic, wall time) of the last sudo that used its entry, and the limit read then. Both
# clocks: the monotonic one stands still while the machine sleeps, the wall clock can be set back.
_sudo_password_last_used: dict[str, tuple[float, float, float]] = {}
# Applies when terminal.sudo_cache_minutes is not a usable number, or has never been readable.
_FALLBACK_CACHE_MINUTES = 5

# Only populated while invoking a UI callback; preserve the zero-argument callback API.
_sudo_prompt_command: ContextVar[str] = ContextVar("sudo_prompt_command", default="")


def get_sudo_prompt_command() -> str:
    """Original command for the current sudo password prompt, or '' outside its callback."""
    return _sudo_prompt_command.get()


def _get_sudo_password_cache_scope() -> str:
    """Return the cache scope for interactive sudo passwords."""
    from tools.terminal_tool import _current_session_key, _get_sudo_password_callback
    session_key = _current_session_key()
    if session_key:
        return f"session:{session_key}"
    callback = _get_sudo_password_callback()
    if callback is None:
        return f"thread:{threading.get_ident()}"
    owner = getattr(callback, "__self__", None)
    func = getattr(callback, "__func__", None)
    if owner is not None and func is not None:
        return f"callback-owner:{id(owner)}:{id(func)}"
    return f"callback:{id(callback)}"


def _sudo_cache_seconds(last_read: float = _FALLBACK_CACHE_MINUTES * 60) -> float:
    """``terminal.sudo_cache_minutes`` in seconds; infinite when it is missing, empty or 0. *last_read*
    stays in force while the config cannot be read."""
    try:
        value = cfg_get(load_user_config_effective(), "terminal", "sudo_cache_minutes")
    except (OSError, ConfigBackendUnavailable) as exc:
        logger.warning("Cannot read terminal.sudo_cache_minutes, keeping the limit read before: %s", exc)
        return last_read
    if value is None or not str(value).strip():
        return math.inf
    try:
        minutes = math.nan if isinstance(value, bool) else float(value)
    except (TypeError, ValueError, OverflowError):
        minutes = math.nan
    if not 0 <= minutes < math.inf:
        logger.warning("terminal.sudo_cache_minutes is not a number of minutes: %r. Hermes forgets "
                       "a typed sudo password after %d minutes without sudo until this is fixed.",
                       value, _FALLBACK_CACHE_MINUTES)
        minutes = _FALLBACK_CACHE_MINUTES
    return minutes * 60 or math.inf


def _get_cached_sudo_password() -> str:
    """Return the cached sudo password for the current scope, or "" (dropping the entry) when no sudo
    has used it for ``terminal.sudo_cache_minutes``. A read counts as a use."""
    scope = _get_sudo_password_cache_scope()
    if scope not in _sudo_password_cache:
        return ""
    *_, last_read = _sudo_password_last_used.get(scope, (math.inf,))
    limit = _sudo_cache_seconds(last_read)
    with _sudo_password_cache_lock:
        if scope not in _sudo_password_cache:  # its session ended meanwhile
            return ""
        now = (time.monotonic(), time.time())
        used = _sudo_password_last_used.get(scope, (0.0, 0.0))
        if max(now[0] - used[0], now[1] - used[1]) >= limit:
            _sudo_password_cache.pop(scope)
            return ""
        _sudo_password_last_used[scope] = (*now, limit)
        return _sudo_password_cache[scope]


def _set_cached_sudo_password(password: str) -> None:
    """Persist a sudo password for the current scope ("" drops the entry)."""
    scope = _get_sudo_password_cache_scope()
    limit = _sudo_cache_seconds() if password else 0.0
    with _sudo_password_cache_lock:
        if password:
            _sudo_password_cache[scope] = password
            _sudo_password_last_used[scope] = (time.monotonic(), time.time(), limit)
        else:
            _sudo_password_cache.pop(scope, None)


def forget_session_sudo_password(session_key: str) -> None:
    """Drop the password typed in *session_key*'s conversation (``approval.gate.clear_session``): the
    prompt promises it for the session only, and the process outlives the session."""
    with _sudo_password_cache_lock:
        _sudo_password_cache.pop(f"session:{session_key}", None)
        _sudo_password_last_used.pop(f"session:{session_key}", None)


def _reset_cached_sudo_passwords() -> None:
    """Clear all cached sudo passwords (tests / process teardown)."""
    with _sudo_password_cache_lock:
        _sudo_password_cache.clear()


def _register_piped_sudo_password(password: str) -> None:
    """Mask *password* by exact value in every later output of the owning profile (tool results,
    transcript, logs). ``sudo -S`` reads its line only when it authenticates: with a cached
    timestamp the line stays on stdin, and whatever reads stdin next (``cat``, ``read``) prints it.
    One origin per distinct password, never unregistered: a wrong password is usually one typo off
    the real one, and a background process can still print a leftover line after the cache entry
    is dropped. Repeats of the same password publish the same origin, so nothing grows per call."""
    origin = "sudo-password:" + hashlib.sha256(password.encode("utf-8", "surrogatepass")).hexdigest()[:16]
    # A typed sudo password is a known credential, often under the 8-character vault-value floor.
    publish_secret_source_values(get_hermes_home(), {"SUDO_PASSWORD": password}, origin=origin,
                                 min_chars=MIN_KNOWN_SECRET_CHARS)


def _in_delegated_child_context() -> bool:
    """True while running inside a delegate_task child. Subagents run on parent-process worker
    threads and inherit process-wide ``HERMES_INTERACTIVE=1``, which does NOT mean they can reach
    the user: a raw ``/dev/tty`` sudo prompt from a child races the TUI for the tty and blocks the
    child for the full timeout, so children are always headless for sudo prompting. The ContextVar
    is set by ``delegated_child_context()`` and propagates via ``copy_context``."""
    try:
        from agent.delegation_context import is_delegated_child_context
        return is_delegated_child_context()
    except Exception:
        return False


_SUDO_HEADLESS_FAILURES = ("sudo: a password is required", "sudo: no tty present", "sudo: a terminal is required")


def _handle_sudo_failure(output: str, env_type: str, evidence: str | None = None) -> str:
    """Append a SUDO_PASSWORD tip when sudo failed in a headless context
    (gateway session, delegate_task child or `hermes chat -q`); otherwise return *output* as is.
    *evidence* (default *output*) is the text searched for sudo's failure message."""
    is_gateway = env_var_enabled("HERMES_GATEWAY_SESSION")
    no_user = _no_sudo_user()
    evidence = output if evidence is None else evidence
    if not (is_gateway or no_user) or not any(f in evidence for f in _SUDO_HEADLESS_FAILURES):
        return output
    from hermes_constants import display_hermes_home as _dhh
    if no_user:
        return output + (
            "\n\n💡 Tip: This session cannot prompt for a sudo password. "
            f"Add SUDO_PASSWORD to {_dhh()}/.env on the agent machine, "
            "or run the command without sudo."
        )
    return output + f"\n\n💡 Tip: To enable sudo over messaging, add SUDO_PASSWORD to {_dhh()}/.env on the agent machine."


# sudo -S rejects a bad cached/interactive password with messages matching this pattern.
# A regex, not substrings: sudo >= 1.9 counts the attempts ("sudo: 1 incorrect password
# attempt") and sudo-rs (Ubuntu's default sudo) says "Incorrect authentication attempt" /
# "Authentication failed, try again." under its own prefix, so a fixed English substring
# missed the first rejection and the wrong password stayed cached.
_SUDO_WRONG_PASSWORD_RE = re.compile(
    # Anchored to the start of a line: sudo's own diagnostics start there, while a log line
    # quoting an old rejection (``sudo cat /var/log/auth.log``) carries a timestamp first. sudo's
    # own prompt (``[sudo] password for alice:``) ends without a newline, so it may come first.
    r"^[ \t]*(?:\[sudo[^\]\n]*\][^\n]*?:[ \t]*)?"
    r"(?:sudo(?:-rs)?:[ \t]*(?:(?:maximum[ \t]+)?\d+[ \t]+)?"
    r"(?:incorrect (?:password|authentication) attempts?|authentication failed)"
    r"|(?:sudo(?:-rs)?:[ \t]*)?(?:sorry|authentication failed), try again)",
    re.IGNORECASE | re.MULTILINE,
)


# sudo's own messages, looked for line by line in the raw output: the capture masks a password that
# can be one of their words (``sudo``), and the detectors here would then miss the failure in the masked
# text. Its matches are what those detectors look for, so a match on its own line reads to them as the
# raw line did. Every match holds one of the cue words (any case), a cheap pre-filter for the stream.
SUDO_DIAGNOSTIC_RE = re.compile(
    "|".join([*map(re.escape, _SUDO_HEADLESS_FAILURES), f"(?:{_SUDO_WRONG_PASSWORD_RE.pattern})"]),
    re.IGNORECASE | re.MULTILINE,
)
SUDO_DIAGNOSTIC_CUES = ("sudo", "sorry", "authentication")


def _sudo_wrong_password_failure(output: str) -> bool:
    """Return True when sudo rejected a piped password."""
    return bool(_SUDO_WRONG_PASSWORD_RE.search(output or ""))


def _invalidate_cached_sudo_on_auth_failure(command: str | None, output: str) -> bool:
    """Drop a session-cached sudo password after sudo rejects it. Env-configured
    ``SUDO_PASSWORD`` is left alone — an explicit operator choice, not a cache entry."""
    if (
        "SUDO_PASSWORD" in os.environ
        or not _sudo_wrong_password_failure(output)
        or _count_real_sudo_invocations(command or "") == 0
        or not _get_cached_sudo_password()
    ):
        return False
    _set_cached_sudo_password("")
    return True


def _release_tty(tty_fd, old_attrs) -> None:
    """Restore echo and close the /dev/tty fd opened by the password reader (best effort)."""
    if tty_fd is None:
        return
    if old_attrs is not None:
        try:
            import termios as _termios
            _termios.tcsetattr(tty_fd, _termios.TCSAFLUSH, old_attrs)
        except Exception as e:
            logger.debug("Failed to restore terminal attributes: %s", e)
    try:
        os.close(tty_fd)
    except Exception as e:
        logger.debug("Failed to close tty fd: %s", e)


def _read_hidden_password(result: dict) -> None:
    """Read one line with echo disabled into ``result``. Uses msvcrt on Windows, /dev/tty on Unix."""
    tty_fd = old_attrs = None
    try:
        chars = []
        if platform.system() == "Windows":
            import msvcrt
            while (c := msvcrt.getwch()) not in {"\r", "\n"}:
                if c == "\x03":
                    raise KeyboardInterrupt
                chars.append(c)
            result["password"] = "".join(chars)
        else:
            import termios
            tty_fd = os.open("/dev/tty", os.O_RDONLY)
            old_attrs = termios.tcgetattr(tty_fd)
            new_attrs = termios.tcgetattr(tty_fd)
            new_attrs[3] = new_attrs[3] & ~termios.ECHO
            termios.tcsetattr(tty_fd, termios.TCSAFLUSH, new_attrs)
            while (b := os.read(tty_fd, 1)) and b not in {b"\n", b"\r"}:
                chars.append(b)
            result["password"] = b"".join(chars).decode("utf-8", errors="replace")
    except (KeyboardInterrupt, Exception):
        result["password"] = ""
    finally:
        _release_tty(tty_fd, old_attrs)
        result["done"] = True


def _prompt_for_sudo_password(timeout_seconds: int = 45, *, command: str = "") -> str:
    """Prompt for a sudo password; "" on skip (empty Enter), timeout, or error. Prefers the
    CLI-registered callback (prompt_toolkit-integrated); otherwise reads /dev/tty (msvcrt on
    Windows) with echo disabled. Human wait time is excluded from tool deadlines (``human_wait_window``)."""
    from approval.human_input_hooks import human_input_request
    # The password never reaches the hook; only how the prompt ended.
    with human_input_request("sudo", prompt=command) as human:
        from tools.terminal_tool import _get_sudo_password_callback
        _sudo_cb = _get_sudo_password_callback()
        if _sudo_cb is not None:
            token = _sudo_prompt_command.set(command)
            try:
                from approval.human_wait import human_wait_window
                with human_wait_window():
                    password = _sudo_cb() or ""
                human.outcome = "provided" if password else "skipped"
                return password
            except Exception:
                human.outcome = "error"
                # Reads as a wrong password otherwise: sudo prints the same text as when nobody was asked.
                logger.warning("sudo password prompt failed; the command continues without a password", exc_info=True)
                return ""
            finally:
                _sudo_prompt_command.reset(token)

        result = {"password": None, "done": False}
        try:
            os.environ["HERMES_SPINNER_PAUSE"] = "1"
            time.sleep(0.2)
            print("\n".join((
                "",
                "┌" + "─" * 58 + "┐",
                "│  🔐 SUDO PASSWORD REQUIRED" + " " * 30 + "│",
                "├" + "─" * 58 + "┤",
                "│  Enter password below (input is hidden), or:            │",
                "│    • Press Enter to skip (command fails gracefully)     │",
                f"│    • Wait {timeout_seconds}s to auto-skip" + " " * 27 + "│",
                "└" + "─" * 58 + "┘",
                "",
            )))
            print("  Password (hidden): ", end="", flush=True)
            password_thread = threading.Thread(target=_read_hidden_password, args=(result,), daemon=True)
            password_thread.start()
            from approval.human_wait import human_wait_window
            with human_wait_window():
                password_thread.join(timeout=timeout_seconds)
            if not result["done"]:
                print("\n  ⏱ Timeout - continuing without sudo\n    (Press Enter to dismiss)\n")
                sys.stdout.flush()
                human.outcome = "timeout"
                return ""
            password = result["password"] or ""
            human.outcome = "provided" if password else "skipped"
            # Newline after the hidden input, then the outcome line.
            if password:
                print("\n  ✓ Password received (kept in memory, passed to sudo for this session, not to the model; command output still goes to the model)\n")
            else:
                print("\n  ⏭ Skipped - continuing without sudo\n")
            sys.stdout.flush()
            return password
        except (EOFError, KeyboardInterrupt):
            print("\n  ⏭ Cancelled - continuing without sudo\n")
            sys.stdout.flush()
            human.outcome = "cancelled"
            return ""
        except Exception as e:
            print(f"\n  [sudo prompt error: {e}] - continuing without sudo\n")
            sys.stdout.flush()
            human.outcome = "error"
            return ""
        finally:
            os.environ.pop("HERMES_SPINNER_PAUSE", None)


def _looks_like_env_assignment(token: str) -> bool:
    """Return True when *token* is a leading shell environment assignment."""
    if "=" not in token or token.startswith("="):
        return False
    name, _value = token.split("=", 1)
    return bool(re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", name))


# One shell word: single-/double-quoted runs (unterminated ok; backslash escapes inside double
# quotes), a backslash escape (a trailing lone `\` is a plain char), or any non-`;|&()`/space char.
_SHELL_WORD_RE = re.compile(r"""(?:'[^']*'?|"(?:\\.|[^"])*"?|\\.|[^\s;|&()])*""", re.DOTALL)


def _read_shell_token(command: str, start: int) -> tuple[str, int]:
    """Read one shell token, preserving quotes/escapes, starting at *start*."""
    end = _SHELL_WORD_RE.match(command, start).end()  # type: ignore[union-attr]  (`*` always matches)
    return command[start:end], end


def _scan_shell(command: str, background: bool = False) -> Iterator[tuple[str, int, int, bool]]:
    """Quote-aware shell scanner shared by the sudo and compound-background rewriters.

    Yields ``(kind, start, end, at_command_start)`` events that tile *command* exactly:
    ``ws`` (one whitespace char), ``comment`` (``#`` up to, not including, the newline),
    ``op`` (``&& || ;; ; | & ( )``), ``word`` (one ``_read_shell_token`` token). Comments open at word boundaries.
    Background mode (compound-background semantics) additionally emits ``escape`` for a bare ``\\x``, ops ``&>``, ``{ `` and a closing
    ``}``, and tracks ``(...)``/``{ ... }`` depth: inside a group nothing is an operator, so
    every non-structural char (whitespace included) surfaces as a single ``skip`` event.
    """
    i, n = 0, len(command)
    at_start = True
    parens = braces = 0
    two_char_ops = ("&&", "||", "&>") if background else ("&&", "||", ";;")
    while i < n:
        ch = command[i]
        grouped = parens or braces
        was_start = at_start
        if ch.isspace():
            kind, end = ("skip" if grouped else "ws"), i + 1
            at_start = at_start or ch == "\n"
        elif ch == "#":
            end = command.find("\n", i)
            kind, end = "comment", (n if end == -1 else end)
        elif background and ch == "\\" and i + 1 < n:
            kind, end = "escape", i + 2
        elif background and ch in "'\"":
            kind, end = "word", _read_shell_token(command, i)[1]
        elif background and (
            ch in "()" or (ch == "{" and i + 1 < n and command[i + 1].isspace()) or (ch == "}" and braces)
        ):
            parens = max(0, parens + (ch == "(") - (ch == ")"))
            braces += (ch == "{") - (ch == "}")
            kind, end = "op", i + 1
        elif background and grouped:
            kind, end = "skip", i + 1
        elif command.startswith(two_char_ops, i):
            kind, end, at_start = "op", i + 2, True
        elif ch in ";|&()":
            kind, end, at_start = "op", i + 1, ch != ")"
        else:
            token, end = _read_shell_token(command, i)
            kind, at_start = "word", bool(at_start and _looks_like_env_assignment(token))
        yield kind, i, end, was_start
        i = end


def _rewrite_real_sudo_invocations(command: str, askpass: bool = False) -> tuple[str, int]:
    """Rewrite literal sudo executable words, preserving their spelling and arguments.

    Follow ordinary env options/assignments, not shell payloads or env split strings:
    interpreting those requires a second parser and rewriting inside another quoting layer.
    Each counted sudo gets `` -S -p ''`` appended; with ``askpass=True`` it is instead prefixed
    with ``SUDO_ASKPASS="$__hermes_sudo_dir/a"`` and gets an option word the askpass prologue
    sets to ``-A``, or to ``-S -p ''`` when its setup fails (see ``terminal_tool_sudo_askpass``).
    """
    out: list[str] = []
    sudo_count = 0
    in_env = env_operand = env_options = False
    value_options = {"-u", "--unset", "-C", "--chdir", "-a", "--argv0"}
    flag_options = {"-i", "--ignore-environment", "-0", "--null", "-v", "--debug"}
    for kind, start, end, at_start in _scan_shell(command):
        text = command[start:end]
        out.append(text)
        if kind == "op" or (kind == "ws" and text == "\n"):
            in_env = env_operand = env_options = False
        if kind != "word" or not (at_start or in_env):
            continue
        try:
            words = shlex.split(text)
        except ValueError:
            in_env = False
            continue
        # Redirections and expansions are not literal executable paths.
        if len(words) != 1 or any(char in text for char in "$`*?[]~<>{}"):
            in_env = False
            continue
        word = words[0]
        if in_env:
            if env_operand:
                env_operand = False
                continue
            if env_options and word in {"-", "--"}:
                env_options = False
                continue
            if env_options and word in value_options:
                env_operand = True
                continue
            if env_options and (word in flag_options or
                    any(word.startswith(opt + "=") for opt in value_options if opt.startswith("--")) or
                    any(word.startswith(opt) and len(word) > 2 for opt in ("-u", "-C", "-a"))):
                continue
            if env_options and word.startswith("-"):
                in_env = False
                continue
            if _looks_like_env_assignment(word):
                env_options = False
                continue
        elif _looks_like_env_assignment(text):
            continue
        executable = word.rsplit("/", 1)[-1]
        in_env = executable == "env"
        env_options = in_env
        if executable == "sudo":
            if askpass:
                out[-1] = SUDO_ASKPASS_PREFIX + out[-1] + SUDO_ASKPASS_SUFFIX
            else:
                out[-1] += " -S -p ''"
            sudo_count += 1
    return "".join(out), sudo_count


def _count_real_sudo_invocations(command: str) -> int:
    """Return how many real sudo command words appear in *command*."""
    return _rewrite_real_sudo_invocations(command)[1]


def _rewrite_compound_background(command: str) -> str:
    """Wrap `A && B &` (or `A || B &`) to `A && { B & }` at depth 0. Bash binds `&&` tighter
    than `&`, so `A && B &` backgrounds a subshell that runs B in the foreground and waits for
    it; a long-running B leaves that subshell stuck in ``wait4`` forever, and its open stdout
    pipe can keep the terminal tool from returning. The brace group keeps `&&`'s
    skip-B-on-failure semantics without a fork: bash backgrounds B as a simple command and
    exits immediately, orphaning B normally. Redirects (``&>``, ``2>&1``), quoted strings,
    comments and ``(...)``/``{ ... }`` bodies never count as the backgrounding ``&`` (see
    ``_scan_shell``); tracking brace depth also makes the rewrite idempotent. `(...)` subshells
    have the same bug class but are not the common agent pattern; left for a follow-up.
    Simple ``cmd &`` is left alone — it doesn't have the subshell-wait bug."""
    chain_end = -1  # just after the last depth-0 `&&`/`||` of this statement; -1 = none active
    rewrites: list[tuple[int, int]] = []  # (chain_op_end, amp_pos)
    for kind, start, end, _ in _scan_shell(command, background=True):
        text = command[start:end]
        if kind == "op" and text in ("&&", "||"):
            chain_end = end
        elif kind == "ws" and text == "\n" or kind == "op" and text in (";", "|", "}"):
            # Newline / `;` end a statement, `|` starts a pipeline stage, `}` closes a group.
            chain_end = -1
        elif kind == "op" and text == "&":
            # `&&` and `&>` never reach here; a `>&` / `<&` fd target (look back past
            # whitespace) is a redirect, anything else is the real background operator.
            j = start - 1
            while j >= 0 and command[j].isspace():
                j -= 1
            if j >= 0 and command[j] in "<>":
                continue
            if chain_end >= 0:
                rewrites.append((chain_end, start))
            chain_end = -1

    # Apply rewrites back-to-front so earlier indices remain valid.
    result = command
    for chain_end, amp_pos in reversed(rewrites):
        # Skip whitespace right after the `&&`/`||` so the brace group opens flush against
        # the inner command. `{` needs a trailing space in bash; the closing `}` needs to be
        # preceded by `;` or `&` — we're providing `&` from the backgrounding.
        insert_pos = chain_end
        while insert_pos < amp_pos and result[insert_pos].isspace():
            insert_pos += 1
        # The consumed `&` also separated the compound from any statement that followed
        # on the same line (`A && B & C`); `{ B & } C` is a syntax error, so restore a `;`
        # when the suffix resumes with command text. No separator when the suffix already
        # starts with a terminator (`;` `&` `|` newline `)` `}`) — except `&>`, which is a
        # redirect prefix for the NEXT command, not a terminator. Strip only spaces/tabs:
        # a newline already terminates the group.
        suffix = result[amp_pos + 1 :]
        tail = suffix.lstrip(" \t")
        needs_separator = bool(tail) and (tail[0] not in ";\n&|)}" or tail.startswith("&>"))
        separator = " ;" if needs_separator else ""
        result = result[:insert_pos] + "{ " + result[insert_pos:amp_pos] + "& }" + separator + suffix
    return result


def _no_sudo_user() -> bool:
    """A delegated child or a `hermes chat -q` run: nobody can answer a sudo prompt. Single-query only
    (not _no_user_can_answer): cron strips HERMES_INTERACTIVE and unattended platforms register no sudo callback."""
    from approval.context import _is_single_query_approval_context
    return _in_delegated_child_context() or _is_single_query_approval_context()


def _transform_sudo_command(
    command: str | None,
    sudo_nopasswd_check: Callable[[], bool] | None = None,
    *,
    askpass_supported: Callable[[], bool] | None = None,
) -> tuple[str | None, str | None]:
    """Rewrite command-position ``sudo`` executables to ``sudo -S -p ''`` when a password is available (shared by every
    execution environment). Returns ``(command, sudo_stdin)``: ``sudo_stdin`` is one password
    line per sudo invocation that the caller must PREPEND to the process stdin (sudo -S consumes
    exactly one line and passes the rest through, so it's safe alongside the caller's own
    stdin_data). Backends transport that merged stream according to their execution API
    (pipe, SDK stdin, or staged file). With no password available the command is
    returned unchanged and ``sudo_stdin`` is None, so it fails gracefully with "sudo: a password
    is required". Password sources, in order: configured SUDO_PASSWORD, the session cache, then
    an interactive prompt (45s timeout, cached on success) when a UI is reachable.
    ``sudo_nopasswd_check`` (supplied by ``BaseEnvironment``) runs ``sudo -n true`` inside the
    selected backend; a True result skips the prompt and the ``-S`` rewrite entirely.
    ``askpass_supported`` (also from ``BaseEnvironment``) is asked only once a password is
    available: when it returns True and no counted sudo carries its own stdin/askpass option,
    the result is ``terminal_tool_sudo_askpass.build_prologue`` + the askpass rewrite, with ONE
    password line as ``sudo_stdin``; the prologue reads that line so the rest of stdin reaches
    the command untouched, and hands the password to each sudo through an askpass helper."""
    from tools.terminal_tool import _get_sudo_password_callback
    if command is None:
        return None, None
    transformed, sudo_count = _rewrite_real_sudo_invocations(command)
    if sudo_count == 0:
        return command, None

    # Scope-aware read: under multiplex the process env may hold another profile's SUDO_PASSWORD;
    # unscoped callers (UnscopedSecretError) keep the os.environ read.
    try:
        from agent.secret_scope import get_secret
        _configured_password = get_secret("SUDO_PASSWORD")
    except Exception:
        _configured_password = os.environ.get("SUDO_PASSWORD")
    has_configured_password = _configured_password is not None
    sudo_password = _configured_password if has_configured_password else _get_cached_sudo_password()

    # delegate_task children and `hermes chat -q` inherit HERMES_INTERACTIVE=1 and (for -q) the CLI
    # panel callback, but have no user on the other side — always headless; configured password and
    # session cache still apply.
    should_prompt_for_sudo = (
        env_var_enabled("HERMES_INTERACTIVE") or _get_sudo_password_callback() is not None
    ) and not _no_sudo_user()
    if not has_configured_password and not sudo_password and should_prompt_for_sudo:
        # sudoers NOPASSWD must not be forced through the prompt or the -S pipe. The probe is
        # a round trip on the selected backend (an ssh exec for SSH), so it only runs when a
        # prompt would otherwise fire: headless callers end up at ``(command, None)`` either
        # way. Re-probed every call so an expired sudo timestamp cannot silently block.
        if sudo_nopasswd_check is not None and sudo_nopasswd_check():
            return command, None
        sudo_password = _prompt_for_sudo_password(timeout_seconds=45, command=command)
        if sudo_password:
            _set_cached_sudo_password(sudo_password)

    if has_configured_password or sudo_password:
        # Registered before the line reaches stdin, so no output of this command can carry it unmasked.
        _register_piped_sudo_password(sudo_password)
        from terminal_backends.sudo_askpass import (
            SUDO_ASKPASS_TIMEOUT_TOKEN, build_prologue, has_background_sudo, has_own_stdin_or_askpass,
            sudo_command_words,
        )
        # sudo -S reads one line per invocation: compound `sudo a && sudo b` needs one line each.
        # The askpass form gets the same lines: its prologue takes them off stdin once the helper
        # is set up, and leaves them for ``-S`` when setup fails at run time.
        password_lines = (sudo_password + "\n") * sudo_count
        if askpass_supported is not None and not has_own_stdin_or_askpass(command) and askpass_supported():
            sudo_words = sudo_command_words(command)  # None: a word cannot be checked, stdin form
            if sudo_words is not None:
                askpass_command = _rewrite_real_sudo_invocations(command, askpass=True)[0]
                prologue = build_prologue(sudo_count, SUDO_ASKPASS_TIMEOUT_TOKEN, has_background_sudo(command),
                                          sudo_words=sudo_words)
                return prologue + askpass_command, password_lines
        return transformed, password_lines
    return command, None
