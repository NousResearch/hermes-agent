"""Per-model ``reasoning_efforts`` for custom providers (#164122).

A custom endpoint whose chat template accepts only a subset of the OpenAI-compatible
effort levels (for example a llama.cpp Qwen template with ``low/high/xhigh`` and no
``medium``) must not receive the profile default ``medium``: every turn would 400.
The user declares the exact vocabulary per model in config.yaml, and both the entry
clamp and the custom profile's wire emission honour it.

Contract under test (behavior only — no source inspection):
  (a) a declared list without ``medium`` → the wired level is in the list and never
      ``medium`` (``medium`` clamps to the nearest weaker declared level);
  (b) no declaration → ``medium`` continues to go out (non-regression).
"""

from __future__ import annotations

import os
from pathlib import Path

from agent.transports.chat_completions import ChatCompletionsTransport
from providers import get_provider_profile

MODEL = "Qwen4-35B-A3B"
BASE_URL = "http://127.0.0.1:8080/v1"
PROFILE = "custom:qwen-local"


def _write_config(tmp_path: Path, model_block: str) -> None:
    """Install a synthetic config.yaml for this test's isolated Hermes home."""
    home = Path(os.environ["HERMES_HOME"])
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(
        "providers:\n"
        "  qwen-local:\n"
        f"    base_url: {BASE_URL}\n"
        "    models:\n"
        f"      {MODEL}:\n"
        f"{model_block}"
    )


def _wired_effort(tmp_path: Path, model_block: str, reasoning_config=None) -> str | None:
    """The ``reasoning_effort`` the chat-completions wire carries for the custom profile.

    With no explicit config the profile's own unset default is used, so this walks the
    real path: ``default_reasoning_config`` → entry clamp → ``build_api_kwargs_extras``.
    """
    _write_config(tmp_path, model_block)
    profile = get_provider_profile(PROFILE)
    config = profile.default_reasoning_config(MODEL) if reasoning_config is None else reasoning_config
    kwargs = ChatCompletionsTransport().build_kwargs(
        MODEL,
        [{"role": "user", "content": "hi"}],
        tools=None,
        provider_profile=profile,
        reasoning_config=config,
        base_url=BASE_URL,
    )
    return kwargs.get("reasoning_effort")


DECLARED_WITHOUT_MEDIUM = "        reasoning_efforts: [none, low, high, xhigh]\n"
UNDECLARED = "        context_length: 32768\n"


def test_declared_levels_never_send_medium(tmp_path):
    """The unset default ``medium`` clamps onto the declared template levels."""
    sent = _wired_effort(tmp_path, DECLARED_WITHOUT_MEDIUM)
    assert sent in {"none", "low", "high", "xhigh"}, sent
    assert sent != "medium", sent
    # Nearest weaker level: the 400-producing default becomes the template's floor.
    assert sent == "low", sent


def test_no_declaration_keeps_the_medium_default(tmp_path):
    """Without a per-model declaration the current wire behavior is untouched."""
    assert _wired_effort(tmp_path, UNDECLARED) == "medium"


def test_thinking_off_stays_off_when_the_declaration_omits_none(tmp_path):
    """``none`` is the Thinking-off switch, not a template level: a list without it still disables."""
    sent = _wired_effort(tmp_path, "        reasoning_efforts: [low, high, xhigh]\n", {"enabled": False, "effort": "none"})
    assert sent == "none", sent


def test_a_declared_ultra_is_ignored_like_a_typo(tmp_path):
    """The documented vocabulary stops at ``max``: Hermes-internal ``ultra`` in a declaration never
    reaches the wire, it clamps onto the rest of the list like any undeclared level."""
    sent = _wired_effort(tmp_path, "        reasoning_efforts: [high, ultra]\n", {"enabled": True, "effort": "ultra"})
    assert sent == "high", sent


def test_responses_reads_the_declaration_of_the_endpoint_it_calls(tmp_path):
    """Two named endpoints serving the same model id declare different lists; each request keeps its own."""
    from agent.transports.codex import _resolve_reasoning

    home = Path(os.environ["HERMES_HOME"])
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(
        "providers:\n"
        "  relay-a:\n    base_url: http://127.0.0.1:8081/v1\n"
        f"    models:\n      {MODEL}:\n        reasoning_efforts: [low, high]\n"
        "  relay-b:\n    base_url: http://127.0.0.1:8082/v1\n"
        f"    models:\n      {MODEL}:\n        reasoning_efforts: [medium, high]\n"
    )
    medium = {"enabled": True, "effort": "medium"}
    for base_url, wired in (("http://127.0.0.1:8082/v1", "medium"), ("http://127.0.0.1:8081/v1", "low")):
        params = {"provider": "custom", "base_url": base_url, "reasoning_config": medium}
        assert _resolve_reasoning(MODEL, params) == (wired, True), base_url


def test_session_reports_the_clamped_default_it_sends(tmp_path):
    """An unset effort goes out as the clamped default, so session info must say so: otherwise the
    Desktop pill reads "Med" while ``low`` is sent. Unset on a verbatim route stays unannotated."""
    from gateway.session_local import effort_fields

    _write_config(tmp_path, DECLARED_WITHOUT_MEDIUM)
    assert effort_fields(None, "", MODEL, "custom", BASE_URL)["reasoning_effort_wire"] == "low"
    # A profile whose unset default is a declared level (TokenHub: high) sends it verbatim: no clamp to report.
    assert effort_fields(None, "", MODEL, "tencent-tokenhub", BASE_URL)["reasoning_effort_wire"] == ""
    _write_config(tmp_path, UNDECLARED)
    assert effort_fields(None, "", MODEL, "custom", BASE_URL)["reasoning_effort_wire"] == ""
