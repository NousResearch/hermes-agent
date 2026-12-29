"""Terminal failed-turn results carry a specific ``failure_reason`` and plain-language chat
copy on every surface (the CLI-only 💡 hints used to be the only place with a next step).

Behaviour contracts, not snapshots: each test asserts the relationship between a result
and what ``agent/error_surface.py`` derives from it, plus the presence of the exact command
the user is told to run.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent.error_classifier import classify_api_error
from agent.error_surface import LAYER_GATEWAY, LAYER_PROVIDER, build_error_surface_from_result
from agent.turn_loop_errors import handle_outer_loop_error
from agent.turn_recovery import max_retries_exhausted_result, nonretryable_client_error_result
from agent.turn_failure_copy import SITE_FAILURE_CODES
from agent.turn_response_check import retry_invalid_response


class _Agent:
    log_prefix = ""
    verbose = False
    verbose_logging = False
    provider = "openrouter"
    model = "gpt-5-turbo"
    base_url = "https://openrouter.ai/api/v1"
    max_iterations = 30
    suppress_status_output = True
    _fallback_chain = ()
    _fallback_index = 0

    def _summarize_api_error(self, error):
        return str(error)

    def _clean_error_message(self, msg):
        return msg

    def _has_pending_fallback(self):
        return False

    def _try_activate_fallback(self):
        return False

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


class _Http(Exception):
    def __init__(self, status_code, message):
        super().__init__(message)
        self.status_code = status_code


def _nonretryable(status, message, provider="openrouter", model="gpt-5-turbo", agent=None):
    error = _Http(status, message)
    classified = classify_api_error(error, provider=provider, model=model)
    return nonretryable_client_error_result(
        agent or _Agent(), error, classified, status_code=status, api_kwargs=None, api_messages=[], messages=[],
        conversation_history=None, api_call_count=1, approx_tokens=10, provider=provider,
        base_url="https://openrouter.ai/api/v1", model=model,
    )


def test_model_not_found_chat_text_points_at_model_picker_not_http():
    result = _nonretryable(404, "HTTP 404: The model `gpt-5-turbo` does not exist")
    text = result["final_response"]
    assert "/model" in text and "gpt-5-turbo" in text
    assert not text.startswith("HTTP")
    assert result["failure_reason"] == "model_not_found"
    assert build_error_surface_from_result(result, provider="openrouter")["retryable"] is False




def test_oauth_rejection_chat_text_names_the_provider_slug_and_the_failing_profile(tmp_path, monkeypatch):
    """A revoked Codex grant must send the user to THAT profile's own sign-in (profiles are
    islands, 93889b770da) and put the provider slug in the text the goal judge reads (#114012)."""
    profile_home = tmp_path / ".hermes" / "profiles" / "codex"
    profile_home.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(profile_home))
    hints = []

    class _Recorder(_Agent):
        def _vprint(self, msg, **_kw):
            hints.append(msg)

    result = _nonretryable(
        401, "HTTP 401: Encountered invalidated oauth token for user, failing request (code: token_revoked)",
        provider="openai-codex", model="gpt-5.6-sol", agent=_Recorder(),
    )
    text = result["final_response"]
    assert "`hermes -p codex auth add openai-codex --type oauth`" in text
    assert "<provider>" not in text
    assert "token_revoked" in text  # the raw error survives for the judge to quote
    # The CLI 💡 hint names the same command; it no longer sends the user to a bare `hermes auth`.
    cli_hint = "\n".join(hints)
    assert "`hermes -p codex auth add openai-codex --type oauth`" in cli_hint, cli_hint
    assert "`hermes auth`" not in cli_hint, cli_hint


def test_max_retries_exhausted_chat_text_has_next_step_and_no_mechanism_lead():
    error = _Http(503, "HTTP 503: upstream unavailable")
    classified = classify_api_error(error, provider="openrouter", model="m")
    result = max_retries_exhausted_result(
        _Agent(), error, classified, attempts=3, is_rate_limited=False, error_msg=str(error).lower(),
        api_kwargs=None, api_messages=[], messages=[], conversation_history=None, api_call_count=1,
        approx_tokens=10, provider="openrouter", base_url="https://openrouter.ai/api/v1", model="m",
    )
    text = result["final_response"]
    assert "/retry" in text and "/model" in text
    assert result["failure_reason"] == classified.reason.value
    assert result["failure_retryable"] is True


def test_exhausted_plan_quota_429_names_the_reset_window_not_wait_a_minute():
    """The real usage-limit envelope: ``_summarize_api_error`` reduces the body to ``HTTP 429: The
    usage limit has been reached``, so the reset must travel through the classifier, not the text (#89401)."""
    import httpx
    import openai
    from agent.api_error_summary import ApiErrorSummaryMixin

    body = {"error": {"type": "usage_limit_reached", "message": "The usage limit has been reached",
                      "resets_in_seconds": 30995, "plan_type": "pro"}}
    response = httpx.Response(429, json=body, request=httpx.Request("POST", "https://chatgpt.com/backend-api/codex/responses"))
    error = openai.RateLimitError(f"Error code: 429 - {body}", response=response, body=body)
    classified = classify_api_error(error, provider="openai-codex", model="gpt-5.3-codex")
    agent = _Agent()
    agent._summarize_api_error = ApiErrorSummaryMixin._summarize_api_error
    result = max_retries_exhausted_result(
        agent, error, classified, attempts=3, is_rate_limited=True, error_msg=str(error).lower(),
        api_kwargs=None, api_messages=[], messages=[], conversation_history=None, api_call_count=3,
        approx_tokens=10, provider="openai-codex", base_url="https://chatgpt.com/backend-api/codex", model="gpt-5.3-codex",
    )
    text = result["final_response"]
    assert result["error"] == "HTTP 429: The usage limit has been reached"
    assert "resets in ~9h" in text and "/retry" in text and "/model" in text
    assert "Wait a minute" not in text
    # A throttle with no reset window keeps the short-wait copy.
    short = _Http(429, "HTTP 429: Rate limit exceeded")
    plain = max_retries_exhausted_result(
        _Agent(), short, classify_api_error(short, provider="openrouter", model="m"), attempts=3,
        is_rate_limited=True, error_msg=str(short).lower(), api_kwargs=None, api_messages=[], messages=[],
        conversation_history=None, api_call_count=3, approx_tokens=10, provider="openrouter",
        base_url="https://openrouter.ai/api/v1", model="m",
    )
    assert "Wait a minute" in plain["final_response"] and "resets in" not in plain["final_response"]


def _exhaust_invalid_response(response):
    agent = _Agent()
    verdict = retry_invalid_response(
        agent, response=response, error_details=["no choices"],
        _retry=SimpleNamespace(restart_with_redirected_messages=False), thinking_spinner=None,
        messages=[], api_messages=[], api_kwargs=None, active_system_prompt=None, conversation_history=None,
        retry_count=2, max_retries=3, compression_attempts=0, api_call_count=1, api_request_id="r",
        api_start_time=0.0, api_duration=0.4, effective_task_id="t", turn_id="turn",
    )
    assert verdict.action == "return"
    return agent, verdict.result


def test_invalid_response_stamps_reason_from_embedded_provider_code():
    """An HTTP-200 body carrying a 429 is rate limiting for the UI, not 'unknown'."""
    response = SimpleNamespace(error=SimpleNamespace(code=429, metadata={"provider_name": "Acme"}), choices=[])
    _agent, result = _exhaust_invalid_response(response)
    assert result["failure_reason"] == "rate_limit"
    assert "Acme" in result["final_response"]
    assert "Provider said:" not in result["final_response"]
    assert "namespace(" not in result["final_response"]


_HTML_SUMMARY = "Service temporarily unavailable (HTML error page returned)"
_SYNTHETIC_SECRET_TAIL = "FAKESECRET1234567890abcdefghijklmnop"
_SYNTHETIC_KEY = f"sk-proj-{_SYNTHETIC_SECRET_TAIL}"


@pytest.mark.parametrize(
    "response, expected_hint, expected_text, expected_suffix, forbidden, check_cli_copy",
    [
        pytest.param(
            SimpleNamespace(
                error=SimpleNamespace(code=429, message="Provider account quota exceeded", metadata={"provider_name": "Acme"}),
                choices=[],
            ),
            "rate limited by upstream provider (429)",
            "Provider account quota exceeded",
            None,
            (),
            True,
            id="namespace_error_message",
        ),
        pytest.param(
            SimpleNamespace(
                error={"code": 429, "message": "Provider account quota exceeded", "metadata": {"provider_name": "Acme"}},
                choices=[],
            ),
            "rate limited by upstream provider (429)",
            "Provider account quota exceeded",
            None,
            (),
            True,
            id="dict_error_message",
        ),
        pytest.param(
            SimpleNamespace(error=SimpleNamespace(code=502, message="<!doctype html><html><body>502</body></html>"), choices=[]),
            "upstream server error (502, 0s)",
            _HTML_SUMMARY,
            None,
            ("<!doctype", "<html", "<body>"),
            False,
            id="html_lowercase_doctype",
        ),
        pytest.param(
            SimpleNamespace(error=SimpleNamespace(code=502, message="<HTML><BODY>502</BODY></HTML>"), choices=[]),
            "upstream server error (502, 0s)",
            _HTML_SUMMARY,
            None,
            ("<HTML", "<html", "<BODY"),
            False,
            id="html_uppercase_no_title",
        ),
        pytest.param(
            SimpleNamespace(error=SimpleNamespace(code=502, message="<!DOCTYPE html><html><title>502 Bad Gateway</title></html>"), choices=[]),
            "upstream server error (502, 0s)",
            _HTML_SUMMARY,
            None,
            ("<!DOCTYPE", "<html", "<title>"),
            False,
            id="html_with_title",
        ),
        pytest.param(
            SimpleNamespace(error=SimpleNamespace(code=400, message="Model output contained invalid <html tag in JSON"), choices=[]),
            "upstream error (code 400, 0s)",
            "Model output contained invalid <html tag in JSON",
            None,
            (_HTML_SUMMARY,),
            False,
            id="prose_html_tag_preserved",
        ),
        pytest.param(
            SimpleNamespace(error=SimpleNamespace(code=400, message="Invalid prompt: expected <html> tag to be closed"), choices=[]),
            "upstream error (code 400, 0s)",
            "Invalid prompt: expected <html> tag to be closed",
            None,
            (_HTML_SUMMARY,),
            False,
            id="prose_expected_html_preserved",
        ),
        pytest.param(
            SimpleNamespace(error=SimpleNamespace(code=502, message="502 Bad Gateway: <!doctype html><html><body>raw markup</body></html>"), choices=[]),
            "upstream server error (502, 0s)",
            _HTML_SUMMARY,
            None,
            ("<!doctype", "<html", "<body>", "raw markup"),
            False,
            id="html_prefixed_502",
        ),
        pytest.param(
            SimpleNamespace(error=SimpleNamespace(code=502, message="\ufeff<!doctype html>"), choices=[]),
            "upstream server error (502, 0s)",
            _HTML_SUMMARY,
            None,
            ("<!doctype", "\ufeff"),
            False,
            id="html_bom_prefix",
        ),
        pytest.param(
            SimpleNamespace(error=SimpleNamespace(code=500, message="line1\n  line2 " + "x" * 200), choices=[]),
            "upstream server error (500, 0s)",
            "line1 line2",
            "...",
            (),
            False,
            id="multiline_and_long_truncated",
        ),
        pytest.param(
            SimpleNamespace(error=SimpleNamespace(code=500, message="word " * 40), choices=[]),
            "upstream server error (500, 0s)",
            "word",
            "word...",
            (" ...",),
            False,
            id="trailing_whitespace_trimmed_before_ellipsis",
        ),
        pytest.param(
            SimpleNamespace(error=SimpleNamespace(code=500, message="a" * 145 + " " * 10), choices=[]),
            "upstream server error (500, 0s)",
            "a" * 145,
            "a" * 145,
            ("...",),
            False,
            id="trailing_spaces_only_no_ellipsis",
        ),
        pytest.param(
            SimpleNamespace(error=SimpleNamespace(code=401, message=f"Invalid key {_SYNTHETIC_KEY}"), choices=[]),
            "upstream error (code 401, 0s)",
            "Invalid key sk-pro",
            None,
            (_SYNTHETIC_KEY, "FAKESECRET1234567890"),
            False,
            id="synthetic_api_key_redacted",
        ),
        pytest.param(
            SimpleNamespace(error=SimpleNamespace(code=401, message=f"Invalid sk-proj-\n{_SYNTHETIC_SECRET_TAIL}"), choices=[]),
            "upstream error (code 401, 0s)",
            "Invalid sk-pro",
            None,
            ("FAKESECRET1234567890",),
            False,
            id="whitespace_split_key_newline_redacted",
        ),
        pytest.param(
            SimpleNamespace(error=SimpleNamespace(code=401, message=f"Invalid sk-proj-\t{_SYNTHETIC_SECRET_TAIL}"), choices=[]),
            "upstream error (code 401, 0s)",
            "Invalid sk-pro",
            None,
            ("FAKESECRET1234567890",),
            False,
            id="whitespace_split_key_tab_redacted",
        ),
        pytest.param(
            SimpleNamespace(error=SimpleNamespace(code=401, message="a" * 140 + f" {_SYNTHETIC_KEY}"), choices=[]),
            "upstream error (code 401, 0s)",
            "...",
            "a...",
            ("sk-proj", "FAKESECRET", "mnop", " ..."),
            False,
            id="synthetic_key_straddling_limit_space",
        ),
        pytest.param(
            SimpleNamespace(error=SimpleNamespace(code=401, message="Failed: https://api.example.test/v1?api_key=fake_query_secret_9876543210"), choices=[]),
            "upstream error (code 401, 0s)",
            "api_key=***",
            None,
            ("fake_query_secret_9876543210",),
            False,
            id="url_query_secret_redacted",
        ),
        pytest.param(
            SimpleNamespace(error=SimpleNamespace(code=401, message="Bad Cookie:\nsession=fake_cookie_val_1234567890"), choices=[]),
            "upstream error (code 401, 0s)",
            "Cookie: ***",
            None,
            ("fake_cookie_val_1234567890",),
            False,
            id="multiline_cookie_header_redacted",
        ),
        pytest.param(
            SimpleNamespace(error=SimpleNamespace(code=500, message="\x1b]0;spoofed title\x07real error"), choices=[]),
            "upstream server error (500, 0s)",
            "real error",
            None,
            ("\x1b", "\x07"),
            False,
            id="ansi_osc_stripped",
        ),
        pytest.param(
            SimpleNamespace(error=SimpleNamespace(code=500, message="error \u202etxet desrever"), choices=[]),
            "upstream server error (500, 0s)",
            "error txet desrever",
            None,
            ("\u202e",),
            False,
            id="bidi_override_stripped",
        ),
        pytest.param(
            SimpleNamespace(error=SimpleNamespace(code=500, message="err\U000e0069\U000e0067msg"), choices=[]),
            "upstream server error (500, 0s)",
            "errmsg",
            None,
            ("\U000e0069", "\U000e0067"),
            False,
            id="unicode_tag_stripped",
        ),
    ],
)
def test_invalid_response_surfaces_cleaned_provider_message(
    response, expected_hint, expected_text, expected_suffix, forbidden, check_cli_copy,
):
    """Terminal invalid-response output surfaces sanitized, single-line, redacted provider text (#135637)."""
    from hermes_cli.cli_chat_error_copy import chat_error_response

    agent, result = _exhaust_invalid_response(response)
    first_line = result["error"].splitlines()[0]
    for surface in (result["final_response"], result["error"]):
        assert expected_hint in surface
        assert "Provider said:" in surface
        assert expected_text in surface
        assert "\n" not in surface.split("Provider said: ", 1)[1]
        for bad in forbidden:
            assert bad not in surface
    assert "\n" not in result["error"]
    assert expected_text in first_line
    if expected_suffix is not None:
        snippet = result["error"].split("Provider said: ", 1)[1]
        assert snippet.endswith(expected_suffix)
        assert len(snippet) <= 153
    if check_cli_copy:
        assert result["failure_reason"] == "rate_limit"
        panel = chat_error_response(
            result["error"], provider=agent.provider, model=agent.model, failure_reason=result["failure_reason"],
        )
        assert expected_text in panel


@pytest.mark.parametrize(
    "response, patched_msg, expected_hint, expected_reason, forbidden",
    [
        pytest.param(
            SimpleNamespace(choices=[]), None, "fast response (0.4s) — likely rate limited", "invalid_response", (),
            id="missing_error_unknown",
        ),
        pytest.param(
            SimpleNamespace(error=SimpleNamespace(code=429, metadata={"provider_name": "Acme"}), choices=[]),
            None, "rate limited by upstream provider (429)", "rate_limit", ("namespace(",),
            id="namespace_missing_message",
        ),
        pytest.param(
            SimpleNamespace(error=SimpleNamespace(code=429, message=""), choices=[]),
            None, "rate limited by upstream provider (429)", "rate_limit", ("namespace(",),
            id="empty_message",
        ),
        pytest.param(
            SimpleNamespace(error=SimpleNamespace(code=429, message="   \n\t  "), choices=[]),
            None, "rate limited by upstream provider (429)", "rate_limit", ("namespace(",),
            id="whitespace_only_message",
        ),
        pytest.param(
            SimpleNamespace(error={"code": 429, "metadata": {"provider_name": "Acme"}}, choices=[]),
            None, "rate limited by upstream provider (429)", "rate_limit", ("{'code':",),
            id="dict_missing_message",
        ),
        pytest.param(
            SimpleNamespace(error={"code": 429, "message": "   "}, choices=[]),
            None, "rate limited by upstream provider (429)", "rate_limit", ("{'code':",),
            id="dict_whitespace_only_message",
        ),
        pytest.param(
            SimpleNamespace(choices=[]), "Unknown", "rate limited by upstream provider (429)", "invalid_response", (),
            id="sentinel_unknown",
        ),
        pytest.param(
            SimpleNamespace(choices=[]), "Unknown error", "rate limited by upstream provider (429)", "invalid_response", (),
            id="sentinel_unknown_error",
        ),
        pytest.param(
            SimpleNamespace(choices=[]), "rate limited by upstream provider (429)",
            "rate limited by upstream provider (429)", "invalid_response", (),
            id="exact_hint_duplicate",
        ),
        pytest.param(
            SimpleNamespace(choices=[]), "RATE LIMITED BY UPSTREAM PROVIDER (429)",
            "rate limited by upstream provider (429)", "invalid_response", (),
            id="case_variant_hint_duplicate",
        ),
        pytest.param(
            SimpleNamespace(error=SimpleNamespace(code=401, message="a" * 140 + f":{_SYNTHETIC_KEY}"), choices=[]),
            None,
            "upstream error (code 401, 0s)",
            "invalid_response",
            ("sk-proj", "FAKESECRET", "mnop"),
            id="secret_straddling_limit_colon_omitted_cleanly",
        ),
        pytest.param(
            SimpleNamespace(
                error=SimpleNamespace(
                    code=401,
                    message=(
                        "err -----BEGIN RSA PRIVATE KEY-----\n"
                        "MIIEowIBAAKCAQEA0FAKEBASE64BODY1234567890abcdefghijklmnopqrstuv\n"
                        "wxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ+/1234567890abcdefghijkl"
                    ),
                ),
                choices=[],
            ),
            None,
            "upstream error (code 401, 0s)",
            "invalid_response",
            ("0FAKEBASE64BODY", "PRIVATE KEY"),
            id="partial_pem_omitted_cleanly",
        ),
    ],
)
def test_invalid_response_omits_empty_or_duplicate_provider_message(
    response, patched_msg, expected_hint, expected_reason, forbidden, monkeypatch,
):
    """Uninformative, duplicate, or wholly redacted-away provider text never adds noise (#135637)."""
    if patched_msg is not None:
        monkeypatch.setattr(
            "agent.turn_recovery.describe_invalid_response",
            lambda _agent, _resp, _dur: (patched_msg, "Acme", expected_hint),
        )
    _agent, result = _exhaust_invalid_response(response)
    for surface in (result["final_response"], result["error"]):
        assert expected_hint in surface
        assert "Provider said:" not in surface
        assert "Unknown" not in surface
        for bad in forbidden:
            assert bad not in surface
    assert result["failure_reason"] == expected_reason
    assert result["failure_retryable"] is True
    assert build_error_surface_from_result(result)["layer"] == LAYER_PROVIDER


def test_outer_loop_error_copy_has_no_apology_and_routes_to_gateway_layer():
    """Deterministic local bugs are failed, non-retryable turns with a plain what-now."""
    agent = _Agent()
    try:
        raise TypeError("expected str, got list")
    except TypeError as exc:
        verdict = handle_outer_loop_error(
            agent, e=exc, _outer_error_count=7, api_call_count=2, messages=[], conversation_history=None,
            _turn_exit_reason="unknown", failed=False, final_response=None,
        )
    assert verdict.action == "break" and verdict.failed is True
    text = verdict.final_response
    assert text.rstrip().endswith("expected str, got list")  # raw detail last, not first
    from agent.turn_failure_copy import exit_reason_failure

    exit_failure = exit_reason_failure(verdict._turn_exit_reason)
    assert exit_failure.fails_turn is True  # the outer-error cap IS a failed turn
    surface = build_error_surface_from_result(
        {"failed": True, "error": text, "failure_reason": exit_failure.reason,
         "failure_retryable": exit_failure.retryable}
    )
    assert surface["layer"] == LAYER_GATEWAY and surface["code"] == "loop_error"




def test_interpreter_shutdown_copy_substitutes_the_real_session_id():
    agent = _Agent()
    agent.session_id = "20260914_abc"
    verdict = handle_outer_loop_error(
        agent, e=RuntimeError("cannot schedule new futures after interpreter shutdown"),
        _outer_error_count=0, api_call_count=1, messages=[], conversation_history=None,
        _turn_exit_reason="unknown", failed=False, final_response=None,
    )
    assert "hermes --resume 20260914_abc" in verdict.final_response
    assert "<session-id>" not in verdict.final_response


@pytest.mark.parametrize("code", sorted(SITE_FAILURE_CODES))
def test_site_failure_codes_never_collapse_to_unknown(code):
    """Every site code is listed in error_surface's layer table (no fall-through guesswork)."""
    from agent.error_surface import _REASON_TO_LAYER

    surface = build_error_surface_from_result({"failed": True, "error": "x", "failure_reason": code})
    assert surface["code"] == code
    assert code in _REASON_TO_LAYER
    assert surface["layer"] in (LAYER_GATEWAY, LAYER_PROVIDER)


def test_model_caused_codes_stay_on_the_provider_layer_and_runtime_codes_on_gateway():
    """Cut-off / empty / broken replies come from the model (provider layer, so the client's
    per-code copy applies); a busy session or loop bug is Hermes-side (gateway layer, so the
    client never offers Switch provider for it)."""
    layers = {c: build_error_surface_from_result({"failed": True, "error": "x", "failure_reason": c})["layer"]
              for c in ("truncated", "empty_response", "invalid_response", "session_busy", "loop_error")}
    assert layers["truncated"] == layers["empty_response"] == layers["invalid_response"] == LAYER_PROVIDER
    assert layers["session_busy"] == layers["loop_error"] == LAYER_GATEWAY


def _anthropic_agent(token):
    """An agent on Anthropic whose OAuth verdict comes from the adapter's own route predicate."""
    from agent.anthropic_credentials import anthropic_route_is_oauth

    class _AnthropicAgent(_Agent):
        provider = "anthropic"
        model = "claude-sonnet-4-6"
        base_url = "https://api.anthropic.com"
        _credential_pool = None
        _is_anthropic_oauth = anthropic_route_is_oauth("https://api.anthropic.com", token, provider="anthropic")

    return _AnthropicAgent()


@pytest.mark.parametrize("token, signed_in", [
    ("sk-ant-oat01-" + "x" * 40, True),   # Claude Code / Hermes login, or an ANTHROPIC_TOKEN setup-token
    ("sk-ant-api03-" + "k" * 40, False),  # a Console API key keeps the key copy
])
def test_anthropic_401_on_a_sign_in_gets_relogin_copy_not_api_key_copy(token, signed_in, monkeypatch, tmp_path):
    """Anthropic sits on the API-keys tab, but a rejected OAuth grant is fixed by signing in
    again, not by `hermes setup` or a key field (#158828)."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    result = _nonretryable(
        401, "HTTP 401: {'type': 'error', 'error': {'type': 'authentication_error', "
             "'message': 'OAuth access token is invalid'}}",
        provider="anthropic", model="claude-sonnet-4-6", agent=_anthropic_agent(token),
    )
    text = result["final_response"]
    surface = build_error_surface_from_result(result, provider="anthropic")
    if signed_in:
        assert "rejected your sign-in" in text and "`hermes auth add anthropic --type oauth`" in text
        assert "hermes setup" not in text and "API key" not in text
        assert surface["auth_kind"] == "oauth" and "api_key_env" not in surface
    else:
        assert "rejected your API key" in text
        assert surface["auth_kind"] == "api_key" and surface["api_key_env"] == "ANTHROPIC_API_KEY"


def test_relogin_hint_follows_the_turn_agents_credential_only_for_its_own_provider(monkeypatch, tmp_path):
    """The gateway 401 status hint names the sign-in for an OAuth Anthropic turn; a pooled OAuth
    row on a fallback provider never re-labels the provider that failed."""
    from agent.turn_failure_copy import relogin_command_hint

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    signed_in = _anthropic_agent("sk-ant-oat01-" + "x" * 40)
    assert relogin_command_hint("anthropic", signed_in) == "hermes auth add anthropic --type oauth"
    assert relogin_command_hint("anthropic") == "hermes auth add anthropic"
    fallback = SimpleNamespace(provider="openrouter", _is_anthropic_oauth=True,
                               _credential_pool=SimpleNamespace(current=lambda: SimpleNamespace(auth_type="oauth")))
    assert relogin_command_hint("anthropic", fallback) == "hermes auth add anthropic"
