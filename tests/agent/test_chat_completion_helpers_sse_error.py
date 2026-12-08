"""The SSE connection-error classifier must never import the OpenAI SDK.

``_is_sse_connection_error`` runs inside a stream ``except`` handler. Importing
``openai`` from there raises ``ImportError`` in a process where the SDK is not
installed (e.g. a minimal WebUI venv), which tears the worker thread down while
it still holds a lock. The Anthropic classifier right above already uses the
``sys.modules.get`` idiom for the same reason.
"""

import sys

import httpx
import openai


def _api_error(message: str, status_code=None) -> openai.APIError:
    err = openai.APIError(message, httpx.Request("POST", "https://example.invalid"), body=None)
    err.status_code = status_code
    return err


def test_no_import_error_when_openai_is_absent(monkeypatch):
    from agent.chat_completion_helpers import _is_sse_connection_error

    monkeypatch.setitem(sys.modules, "openai", None)
    # A non-OpenAI exception with a matching phrase must be classified as
    # "not an SSE connection error" without raising.
    assert _is_sse_connection_error(RuntimeError("connection lost")) is False


def test_openai_api_error_with_phrase_is_detected():
    from agent.chat_completion_helpers import _is_sse_connection_error

    assert _is_sse_connection_error(_api_error("connection lost by peer")) is True


def test_openai_api_error_with_status_code_is_ignored():
    from agent.chat_completion_helpers import _is_sse_connection_error

    assert _is_sse_connection_error(_api_error("connection lost by peer", 500)) is False
