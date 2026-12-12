"""Regression: an error that wraps an HTML page keeps the sentence in front of the page.

The Claude subscription provider failed with
``Native API error: API Error: User OAuth refresh failed (HTTP 404): <!DOCTYPE HTML>...``
(Python's default ``http.server`` 404 page). The HTML branch of ``_summarize_api_error`` kept
only the page ``<title>``, so the error card read "Error response" and the cause (a login that
could not be renewed) never reached the user. Pages without such a sentence keep the title.
"""

from run_agent import AIAgent

_PY_HTTP_SERVER_404 = (
    '<!DOCTYPE HTML>\n<html lang="en">\n    <head>\n        <meta charset="utf-8">\n'
    '        <style type="text/css">\n            :root {\n                color-scheme: light dark;\n'
    "            }\n        </style>\n        <title>Error response</title>\n    </head>\n"
    "    <body>\n        <h1>Error response</h1>\n        <p>Error code: 404</p>\n"
    "        <p>Message: Not Found.</p>\n"
    "        <p>Error code explanation: 404 - Nothing matches the given URI.</p>\n"
    "    </body>\n</html>\n"
)

_CLOUDFLARE_PAGE = (
    "<!DOCTYPE html><html><head><title>Just a moment...</title></head>"
    "<body>Cloudflare Ray ID: <strong>8f00aa11bb22cc33</strong></body></html>"
)


def _err(message: str, status_code=None) -> Exception:
    err = Exception(message)
    if status_code is not None:
        err.status_code = status_code  # type: ignore[attr-defined]
    return err


def test_sentence_before_html_page_replaces_generic_title():
    summary = AIAgent._summarize_api_error(
        _err("Native API error: API Error: User OAuth refresh failed (HTTP 404): " + _PY_HTTP_SERVER_404))

    assert summary.startswith("User OAuth refresh failed (HTTP 404)")
    assert "Error response" not in summary
    assert "<html" not in summary.lower() and "<!doctype" not in summary.lower()
    assert "Native API error" not in summary
    assert len(summary) < 300


def test_oauth_refresh_failure_says_to_sign_in_again():
    summary = AIAgent._summarize_api_error(
        _err("API Error: User OAuth refresh failed (HTTP 404): " + _PY_HTTP_SERVER_404))

    assert "sign in" in summary.lower()


def test_status_code_prefix_and_ray_id_survive_alongside_the_sentence():
    summary = AIAgent._summarize_api_error(_err("Upstream gateway refused the request: " + _CLOUDFLARE_PAGE, 503))

    assert summary.startswith("HTTP 503")
    assert "Upstream gateway refused the request" in summary
    assert "8f00aa11bb22cc33" in summary


def test_openai_sdk_error_code_wrapper_keeps_the_page_title():
    summary = AIAgent._summarize_api_error(_err("Error code: 403 - " + _CLOUDFLARE_PAGE, 403))

    assert "Just a moment..." in summary
    assert "Error code" not in summary
    assert "403" in summary


def test_lead_that_stops_inside_json_keeps_the_page_title():
    summary = AIAgent._summarize_api_error(_err(
        "Error code: 502 - {'error': {'message': \"litellm.BadGatewayError: OpenAIException - " + _PY_HTTP_SERVER_404, 502))

    assert "Error response" in summary
    assert "{" not in summary


def test_bare_html_page_still_uses_its_title():
    summary = AIAgent._summarize_api_error(_err(_PY_HTTP_SERVER_404, 502))

    assert "Error response" in summary
    assert "502" in summary
