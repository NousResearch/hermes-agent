"""Text-only temporary chats. Keep the session owner, plugins and history out of this process."""
from __future__ import annotations

import argparse
from collections import deque
import http.client
import json
import sys

from utils.text import sanitize_display_text

_DESCRIPTION = "Temporary text chat with a loopback OpenAI-compatible server (no Hermes session)"
_HELP = "/status  /undo  /clear  /once QUESTION (without history)  /exit  //text (send a slash)"
_MAX_REQUEST = 8 * 1024 * 1024
_MAX_REPLY = 4 * 1024 * 1024


def _options(parser):
    parser.add_argument("--model", required=True, help="Model ID served by the local endpoint")
    parser.add_argument("--hidden", action="store_true", help="Disable prompt echo (terminal only; replies stay visible)")
    parser.add_argument("--port", type=int, default=1234, help="Port on 127.0.0.1 (default: 1234)")
    parser.add_argument("--keep", type=int, default=12, help="Prior turns retained in RAM (0–100; default: 12)")


def register(subparsers):
    parser = subparsers.add_parser("temp", help=_DESCRIPTION, description=_DESCRIPTION, allow_abbrev=False)
    _options(parser)
    # Only the early entrypoint can guarantee that plugins were not loaded.
    parser.set_defaults(func=lambda _: parser.error("Use hermes temp directly, without global flags."))


def _ask(port: int, model: str, messages: list[dict[str, str]]) -> str:
    # No environment proxy, ambient credentials, redirects, provider fallback or SDK tracing.
    # Limit the assembled request before opening a socket. Never silently drop
    # a retained turn or expand non-ASCII text into JSON escape sequences.
    encoder = json.JSONEncoder(ensure_ascii=False, separators=(",", ":"))
    payload = bytearray()
    for chunk in encoder.iterencode({"model": model, "messages": messages, "stream": False}):
        encoded = chunk.encode("utf-8")
        if len(payload) + len(encoded) > _MAX_REQUEST:
            raise ValueError("Request too large (8 MiB limit); use /clear or a shorter prompt")
        payload.extend(encoded)
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=90)
    try:
        connection.request("POST", "/v1/chat/completions", payload, {"Content-Type": "application/json"})
        with connection.getresponse() as response:
            if response.status != 200:
                raise ValueError(f"HTTP {response.status}")
            raw = response.read(_MAX_REPLY + 1)
    finally:
        connection.close()
    if len(raw) > _MAX_REPLY:
        raise ValueError("Reply too large")
    try:
        content = json.loads(raw)["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError, RecursionError):
        raise ValueError("Invalid reply") from None
    content = sanitize_display_text(content) if isinstance(content, str) else ""
    # Keep joiners in multilingual text and emoji, but reject invisible-only replies.
    cleaned = "".join(c for c in content if c.isprintable() or c in "\n\t\u200c\u200d")
    if not any(c.isprintable() and not c.isspace() for c in cleaned):
        raise ValueError("No text returned")
    return cleaned


def _read_line(hidden: bool) -> str:
    if hidden:
        import getpass
        import warnings

        # getpass otherwise falls back to echoing on terminals without echo control.
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            try:
                return getpass.getpass("temp (hidden)> ") + "\n"
            except EOFError:
                return ""
            except (getpass.GetPassWarning, OSError):
                raise SystemExit("Cannot disable terminal echo. No prompt read.") from None
    if sys.stdin.isatty():
        print("temp> ", end="", file=sys.stderr, flush=True)
    return sys.stdin.readline()


def _chat(args) -> int:
    history: deque[tuple[dict[str, str], dict[str, str]]] = deque(maxlen=args.keep)
    print(f"Temporary chat • 127.0.0.1:{args.port} • keeping {args.keep} prior turns in RAM.\n"
          "No Hermes history, memory or tools. Your terminal and server may retain or forward text.\n"
          + _HELP, file=sys.stderr)
    failed = False
    while True:
        try:
            line = _read_line(args.hidden)
            line.encode("utf-8")  # Reject surrogate-escaped bytes before JSON can forward them.
        except (UnicodeDecodeError, UnicodeEncodeError):
            print("Input must be valid UTF-8.", file=sys.stderr)
            return 1
        if not line and sys.stdin.isatty():
            print(file=sys.stderr)
        if not line or line.strip() == "/exit":
            return int(failed)
        text = line.strip()
        if not text:
            continue
        if text == "/clear":
            history.clear()
            print("Context cleared.", file=sys.stderr)
            continue
        if text == "/undo":
            if history:
                history.pop()
            print(f"{len(history)} turns retained.", file=sys.stderr)
            continue
        if text == "/status":
            print(f"{len(history)} turns retained (limit {args.keep}).", file=sys.stderr)
            continue
        once = len(text) > 5 and text.startswith("/once") and text[5].isspace()
        if once:
            text = text[6:].strip()
        elif text.startswith("//"):
            text = text[1:]
        elif text.startswith("/"):
            print(_HELP, file=sys.stderr)
            continue
        if not _turn(args, history, text, once):
            failed = True
        del line, text


def _turn(args, history, text: str, once: bool) -> bool:
    user = {"role": "user", "content": text}
    prior = [] if once else [row for pair in history for row in pair]
    try:
        answer = _ask(args.port, args.model, [*prior, user])
    except (OSError, http.client.HTTPException):
        print("Local request failed. Check the server and port.", file=sys.stderr)
        return False
    except ValueError as exc:
        print(f"Local request failed: {exc}.", file=sys.stderr)
        return False
    if not once:
        history.append((user, {"role": "assistant", "content": answer}))
    print(answer, flush=True)
    return True


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="hermes temp", description=_DESCRIPTION, allow_abbrev=False)
    _options(parser)
    args = parser.parse_args(argv)
    if args.hidden and not sys.stdin.isatty():
        parser.error("--hidden requires an interactive terminal")
    if not 0 <= args.keep <= 100 or not 1 <= args.port <= 65535 or not args.model.strip():
        parser.error("Choose a model, port 1–65535 and --keep 0–100.")
    try:
        return _chat(args)
    except KeyboardInterrupt:
        if sys.stdin.isatty():
            print(file=sys.stderr)
        return 130
