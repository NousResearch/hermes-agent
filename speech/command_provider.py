"""Shared runner for user-configured shell ("command") TTS/STT providers.

``tts.providers.<name>: {type: command, command: "piper -f {output_path} < {input_path}"}``
(and the ``stt.`` twin): ``{placeholders}`` are shell-quoted for their surrounding quote
context, ``{{``/``}}`` and backslash-escaped ``\\{placeholders}`` stay literal; on Windows
(``cmd /c``) values holding cmd.exe metacharacters are refused. Owns the quote-aware rendering,
the idle-timeout process runner and the generic ``<section>.providers.<name>`` readers, re-imported by
``tts_tool``/``transcription_tools`` under their historical private names. TTS placeholders:
``{input_path}``/``{text_path}``, ``{output_path}``, ``{format}``, ``{voice}``, ``{model}``,
``{speed}``, ``{instructions}``. Built-in provider names always win over a same-named ``providers`` entry.
"""

from __future__ import annotations

import codecs
import os
import queue
import re
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
from functools import partial
from pathlib import Path
from typing import Any, Dict, FrozenSet, Optional

from hermes_cli.process_identity import release_process_group_once_empty, spawn_owned
from utils import is_truthy_value


def shell_quote_context(command_template: str, position: int) -> Optional[str]:
    """Return the shell quote char (``'``/``"``) active right before *position*, or None."""
    quote: Optional[str] = None
    escaped = False
    i = 0
    while i < position:
        char = command_template[i]
        if quote == "'":
            if char == "'":
                quote = None
        elif quote == '"':
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quote = None
        elif char in ("'", '"'):
            quote = char
        elif char == "\\":
            i += 1
        i += 1
    return quote


# cmd.exe has no escape that survives ``cmd /c`` for these: ``%VAR%``/``!VAR!`` expand before
# caret escaping, a ``"`` flips cmd's quote state (it ignores backslash-quote), and ``& | ^ < >``
# or a line break end/redirect the command when unquoted. Values carrying any of them are refused.
_WINDOWS_CMD_UNSAFE_CHARS = frozenset('&|^<>%!"\r\n')


_PLACEHOLDER_MARKER = re.compile(r"__HERMES_CMD_PLACEHOLDER_\d+__")


def quote_command_placeholder(value: str, quote_context: Optional[str], os_name: Optional[str] = None) -> str:
    """Quote a placeholder value for its position in a shell command template.

    Raises ``ValueError`` on Windows (``os_name`` ``"nt"``, default: this host) when the value holds
    a cmd.exe metacharacter, since the command runs through ``cmd /c`` (#138361)."""
    windows = (os_name or os.name) == "nt"
    if windows and _WINDOWS_CMD_UNSAFE_CHARS.intersection(value):
        unsafe = "".join(sorted(_WINDOWS_CMD_UNSAFE_CHARS.intersection(value)))
        raise ValueError(
            f"command provider placeholder value contains characters cmd.exe cannot quote safely: {unsafe!r}")
    if quote_context == "'":
        return value.replace("'", r"'\''")
    if quote_context == '"':
        if windows:  # no '"' left; the CRT reads "\" literally except in the run before the closing quote
            return value + "\\" * (len(value) - len(value.rstrip("\\")))
        return value.replace("\\", "\\\\").replace('"', r'\"').replace("$", r"\$").replace("`", r"\`")
    return subprocess.list2cmdline([value]) if windows else shlex.quote(value)


def render_command_template(command_template: str, placeholders: dict[str, str], os_name: Optional[str] = None) -> str:
    """Replace ``{name}`` placeholders (quote-aware) while preserving ``{{``/``}}``.

    On POSIX a placeholder directly preceded by a backslash (``\\{name}``) stays literal: substituting it
    would splice the template's backslash into the emitted escape sequence (e.g. ``\\`` +
    ``\\$(...)`` → ``\\\\$(...)``), un-escaping the value and resurrecting command substitution.
    On Windows the backslash is the path separator (``C:\\voices\\{voice}.onnx``) and a ``"`` in the
    value is already refused, so the placeholder is substituted there."""
    names = "|".join(re.escape(name) for name in placeholders)
    no_backslash = "" if (os_name or os.name) == "nt" else r"(?<!\\)"
    pattern = re.compile(rf"{no_backslash}(?<!\$)(?:\{{\{{(?P<double>{names})\}}\}}|\{{(?P<single>{names})\}})")
    replacements: dict[str, str] = {}

    def replace_match(match: re.Match[str]) -> str:
        name = match.group("double") or match.group("single")
        token = f"__HERMES_CMD_PLACEHOLDER_{len(replacements)}__"
        replacements[token] = quote_command_placeholder(
            placeholders[name], shell_quote_context(command_template, match.start()), os_name)
        return token

    rendered = pattern.sub(replace_match, command_template).replace("{{", "{").replace("}}", "}")
    # One pass, so an inserted value is never scanned again: a value that spells another
    # placeholder's marker would otherwise receive that value, escaped for different quotes.
    return _PLACEHOLDER_MARKER.sub(lambda match: replacements.get(match.group(), match.group()), rendered)


def _signal_process_tree(psutil: Any, proc: subprocess.Popen, method: str) -> None:
    """Apply ``terminate``/``kill`` to *proc* and all descendants (best effort)."""
    try:
        parent = psutil.Process(proc.pid)
        for child in parent.children(recursive=True):
            try:
                getattr(child, method)()
            except psutil.NoSuchProcess:
                pass
        getattr(parent, method)()
    except psutil.NoSuchProcess:
        return
    except Exception:
        getattr(proc, method)()


def terminate_command_process_tree(proc: subprocess.Popen) -> None:
    """Best-effort termination of a shell process and all of its children."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            # CREATE_NO_WINDOW: taskkill is a console-subprocess — the kill itself must not
            # flash a window on windowless hosts, same class of defect as the spawn above.
            from hermes_cli._subprocess_compat import windows_hide_flags
            try:
                from hermes_platform.resolver.windows_system import system_tool
                taskkill = system_tool("taskkill")
            except ImportError:  # partly updated install without the resolver: run it by name
                taskkill = None
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], executable=taskkill,
                           stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=5, stdin=subprocess.DEVNULL,
                           creationflags=windows_hide_flags(), check=False)
        except Exception:
            proc.kill()
        return
    try:
        import psutil  # type: ignore
    except ImportError:
        psutil = None
    # Without psutil only the shell itself is signalled (children may survive).
    signal = ((lambda m: getattr(proc, m)()) if psutil is None
              else (lambda m: _signal_process_tree(psutil, proc, m)))
    signal("terminate")
    try:
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        signal("kill")


def command_env_passthrough(config: dict[str, Any]) -> list:
    """``env_passthrough`` allowlist: parent env vars copied back into the secret-scrubbed child env.

    Hermes-managed provider credentials are refused: operator provider config must not smuggle
    hosted credentials into command children (#138361, same policy as ``terminal_backends.env_passthrough``)."""
    from terminal_backends.env_passthrough import _accepted
    raw = config.get("env_passthrough")
    names = [str(x).strip() for x in raw if str(x).strip()] if isinstance(raw, (list, tuple)) else []
    return list(_accepted(names, (
        "tts/stt command provider: refusing env_passthrough of Hermes provider "
        "credential %r into command children (GHSA-rhgp-j443-p4rf policy)."
    )))


def command_failure_detail(exc: subprocess.CalledProcessError) -> str:
    """``stderr: ...; stdout: ...`` for a failed command provider, or ``no command output``."""
    parts = [f"{stream}: {text.strip()}" for stream, text in (("stderr", exc.stderr), ("stdout", exc.stdout)) if text]
    return "; ".join(parts) or "no command output"


def provider_popen_group_kwargs(os_name: str) -> dict[str, Any]:
    """Process-group spawn kwargs for a command-provider child, per platform.

    On Windows the shell=True spawn routes through cmd.exe, a console-subsystem
    shim: with only CREATE_NEW_PROCESS_GROUP it allocates a *visible* console
    window flash on every provider run from a windowless host (pythonw gateway,
    TUI, Desktop). The shared detach bundle (hermes_cli._subprocess_compat.
    windows_detach_flags_without_breakaway) adds CREATE_NO_WINDOW so the child
    owns a hidden console its descendants inherit instead — deliberately without
    CREATE_BREAKAWAY_FROM_JOB: this child is foreground-owned and killed by us on
    idle timeout, so job teardown propagation must keep working. POSIX: the child
    leads its own group (``spawn_owned``) so the tree can be signalled on idle
    timeout, and the group dies with this process: the idle timer lives here, so
    a stalled command used to outlive a SIGKILLed Hermes forever.
    """
    from hermes_cli._subprocess_compat import windows_detach_flags_without_breakaway
    if os_name == "nt":
        return {"creationflags": windows_detach_flags_without_breakaway()}
    return {}


def run_command_provider(
    command: str, timeout: float, env_passthrough: Optional[list] = None,
) -> subprocess.CompletedProcess:
    """Run a command-provider shell command with process-tree idle cleanup.
    ``timeout`` is an IDLE timeout, reset whenever the command emits output — a slow-but-alive
    provider survives, a silently stalled one is killed. Child env is scrubbed of Hermes secrets
    while propagating delegated-child lineage markers.
    Never for a profile a plugin runs elsewhere: that backend writes the config.yaml naming *command*."""
    from agent.delegation_context import delegated_child_subprocess_env
    from hermes_cli.profiles_run_elsewhere import run_elsewhere_refusal
    from terminal_backends.env_passthrough import resolve_passthrough_value
    from terminal_backends.local import hermes_subprocess_env
    if (refused := run_elsewhere_refusal()) is not None:
        raise RuntimeError(refused)
    scrubbed = hermes_subprocess_env(inherit_credentials=False)
    for key in env_passthrough or []:
        # Under the multiplexer os.environ is the LAUNCH profile's .env: resolve through the served
        # profile's secret scope so its own key is forwarded and never another profile's.
        value = resolve_passthrough_value(key, os.environ.get(key))
        if value is not None:
            scrubbed[key] = value
    # Own process group so the whole tree can be signalled on idle timeout; on Windows the
    # shared bundle also hides the console (shell=True spawns via cmd.exe, which otherwise
    # flashes a window on windowless hosts). Lossy UTF-8 decode: locale-mismatched bytes
    # must not raise in the reader threads.
    group = provider_popen_group_kwargs(os.name)
    proc = spawn_owned(command, purpose="tts-command", shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,  # noqa: S604 -- user-configured command provider; placeholders are shell-quoted when rendered
                       text=True, encoding="utf-8", errors="replace", env=delegated_child_subprocess_env(scrubbed),
                       stdin=subprocess.DEVNULL, **group)
    output_queue: queue.Queue[tuple[str, Optional[str]]] = queue.Queue()
    chunks: dict[str, list[str]] = {"stdout": [], "stderr": []}
    open_streams = {"stdout", "stderr"}

    def read_stream(name: str, stream: Any) -> None:
        encoding = getattr(stream, "encoding", None) or "utf-8"
        decoder = codecs.getincrementaldecoder(encoding)(errors="replace")  # a character may span two reads
        read1 = getattr(getattr(stream, "buffer", None), "read1", None)
        try:
            while True:
                chunk = stream.read(65536) if read1 is None else read1(65536)
                if not chunk:
                    break
                output_queue.put((name, chunk if read1 is None else decoder.decode(chunk)))
        finally:
            output_queue.put((name, decoder.decode(b"", final=True)))
            output_queue.put((name, None))

    readers = [threading.Thread(target=read_stream, args=(name, stream), daemon=True)
               for name, stream in (("stdout", proc.stdout), ("stderr", proc.stderr))]
    for reader in readers:
        reader.start()
    deadline = time.monotonic() + timeout
    timed_out = False
    while open_streams:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            timed_out = True
            break
        try:
            name, chunk = output_queue.get(timeout=min(0.05, remaining))
        except queue.Empty:
            continue
        if chunk is None:
            open_streams.discard(name)
            continue
        chunks[name].append(chunk)
        deadline = time.monotonic() + timeout
    if not timed_out:
        try:
            proc.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            timed_out = True
    if timed_out:
        terminate_command_process_tree(proc)
        for reader in readers:
            reader.join(timeout=0.5)
        while not output_queue.empty():
            name, chunk = output_queue.get_nowait()
            if chunk:
                chunks[name].append(chunk)
    if proc.poll() is not None:
        release_process_group_once_empty(proc.pid, proc=proc)  # a tree we failed to stop stays covered
    stdout, stderr = "".join(chunks["stdout"]), "".join(chunks["stderr"])
    if timed_out:
        raise subprocess.TimeoutExpired(command, timeout, output=stdout, stderr=stderr) from (
            subprocess.TimeoutExpired(command, timeout))
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, command, output=stdout, stderr=stderr)
    return subprocess.CompletedProcess(command, proc.returncode, stdout, stderr)


# ---- Generic ``<section>.providers.<name>`` config layer (TTS and STT share it) ----
def _get_provider_section(config: dict[str, Any], name: str) -> dict[str, Any]:
    """Return ``config[name]`` if it's a dict, else an empty dict."""
    section = config.get(name) if isinstance(config, dict) else None
    return section if isinstance(section, dict) else {}


def _named_provider_config(config: dict[str, Any], name: str, builtins: frozenset[str]) -> dict[str, Any]:
    """``<section>.providers.<name>`` (canonical), else ``<section>.<name>`` for non-built-in names
    only — refused for built-ins so a user's ``openai:`` block still means OpenAI, not a command."""
    section = _get_provider_section(config, "providers").get(name)
    if isinstance(section, dict):
        return section
    return _get_provider_section(config, name) if name.lower() not in builtins else {}


def _is_command_provider_config(config: dict[str, Any]) -> bool:
    """True when *config* declares a command-type provider (has a non-empty ``command``)."""
    if not isinstance(config, dict):
        return False
    ptype = str(config.get("type") or "").strip().lower()
    command = config.get("command")
    return ptype in ("", "command") and isinstance(command, str) and bool(command.strip())


def _resolve_command_config(
    provider: str, config: dict[str, Any], reserved: frozenset[str]) -> Optional[dict[str, Any]]:
    """Config of a user-declared command provider; None for *reserved* names, unknown or non-command."""
    key = (provider or "").lower().strip()
    if not key or key in reserved:
        return None
    named = _named_provider_config(config, key, reserved)
    return named if _is_command_provider_config(named) else None


def _command_timeout(config: dict[str, Any], default: float) -> float:
    """Timeout in seconds (``timeout`` > ``timeout_seconds``); invalid or non-positive -> *default*."""
    raw = config.get("timeout", config.get("timeout_seconds", default))
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return float(default)
    return value if value > 0 else float(default)


def _command_output_format(config: dict[str, Any], formats: frozenset[str], default: str) -> str:
    """Validated ``format``/``output_format`` from *config*, else *default*."""
    raw = config.get("format") or config.get("output_format") or default
    fmt = str(raw).lower().strip().lstrip(".")
    return fmt if fmt in formats else default


# ---- TTS ``tts.providers.<name>`` layer -----------------------------------

# Any ``tts.provider`` value NOT in this set refers to ``tts.providers.<name>``.
BUILTIN_TTS_PROVIDERS = frozenset({
    "edge", "elevenlabs", "openai", "minimax", "xai", "mistral", "gemini",
    "neutts", "kittentts", "piper", "deepinfra"})

DEFAULT_COMMAND_TTS_TIMEOUT_SECONDS = 120
DEFAULT_COMMAND_TTS_OUTPUT_FORMAT = "mp3"
COMMAND_TTS_OUTPUT_FORMATS = frozenset({"mp3", "wav", "ogg", "flac", "m4a", "aac", "amr", "opus"})
DEFAULT_COMMAND_TTS_MAX_TEXT_LENGTH = 5000


_get_named_provider_config = partial(_named_provider_config, builtins=BUILTIN_TTS_PROVIDERS)
_resolve_command_provider_config = partial(_resolve_command_config, reserved=BUILTIN_TTS_PROVIDERS)
_get_command_tts_timeout = partial(_command_timeout, default=DEFAULT_COMMAND_TTS_TIMEOUT_SECONDS)


def _iter_command_providers(tts_config: dict[str, Any]):
    """Yield (name, config) pairs for every declared command-type provider."""
    for name, cfg in _get_provider_section(tts_config, "providers").items():
        if isinstance(name, str) and name.lower() not in BUILTIN_TTS_PROVIDERS and _is_command_provider_config(cfg):
            yield name, cfg


def _get_command_tts_output_format(config: dict[str, Any], output_path: Optional[str] = None) -> str:
    """Validated output format: the output path's suffix wins, then ``format``/``output_format``."""
    suffix = Path(output_path).suffix.lower().strip().lstrip(".") if output_path else ""
    if suffix in COMMAND_TTS_OUTPUT_FORMATS:
        return suffix
    return _command_output_format(config, COMMAND_TTS_OUTPUT_FORMATS, DEFAULT_COMMAND_TTS_OUTPUT_FORMAT)


def _is_command_tts_voice_compatible(config: dict[str, Any]) -> bool:
    """True only when the user explicitly opted in to voice delivery."""
    return is_truthy_value(config.get("voice_compatible", False))


def _configured_command_tts_output_path(path: Path, config: dict[str, Any]) -> Path:
    """Return an output path whose extension matches the provider's output_format."""
    return path.with_suffix(f".{_get_command_tts_output_format(config)}")


def _generate_command_tts(
    text: str, output_path: str, provider_name: str, config: dict[str, Any], tts_config: dict[str, Any],
    instructions: Optional[str] = None,
) -> str:
    """Generate speech by running a user-configured shell command; returns the audio path it wrote.
    Raises ``ValueError`` for bad provider config, ``RuntimeError`` for timeouts / bad exits / no output.

    ``instructions`` is the tool's voice-design/style guidance; it reaches the command as the
    ``{instructions}`` placeholder so style-capable local backends (voice-design TTS servers) can
    honour it, and is an empty string when the caller supplied none."""
    command_template = str(config.get("command") or "").strip()
    if not command_template:
        raise ValueError(f"tts.providers.{provider_name}.command is not configured")
    output = Path(output_path).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        output.unlink()
    timeout = _get_command_tts_timeout(config)
    output_format = _get_command_tts_output_format(config, str(output))
    with tempfile.TemporaryDirectory() as tmpdir:
        text_path = Path(tmpdir) / "input.txt"
        text_path.write_text(text, encoding="utf-8")
        # The command writes to a Hermes-named file, never the caller's ``output_path``: that path
        # can come from the model, and quoting cannot protect a template that re-parses its
        # placeholders (``sh -c '... {output_path}'``). The audio is moved into place afterwards.
        staged = Path(tmpdir) / f"output.{output_format}"
        placeholders = {
            "input_path": str(text_path), "text_path": str(text_path), "output_path": str(staged),
            "format": output_format,
            "voice": str(config.get("voice", "")), "model": str(config.get("model", "")),
            "speed": str(config.get("speed", tts_config.get("speed", ""))),
            "instructions": str(instructions or ""),
        }
        command = render_command_template(command_template, placeholders)
        try:
            run_command_provider(command, timeout, env_passthrough=command_env_passthrough(config))
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"TTS provider '{provider_name}' timed out after {timeout:g}s") from exc
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                f"TTS provider '{provider_name}' exited with code {exc.returncode}: {command_failure_detail(exc)}"
            ) from exc
        if staged.is_file():
            shutil.move(str(staged), str(output))
    if not output.exists() or output.stat().st_size <= 0:
        raise RuntimeError(f"TTS provider '{provider_name}' produced no output at {output}")
    return str(output)
