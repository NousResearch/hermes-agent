"""Behaviour contracts for the voice live-chat value checks: what ``voice_live_config_errors``
reports (the PUT /api/config and PUT /api/config/raw 400 detail) and what ``_validate_voice``
surfaces as config issues for ``hermes config check`` and doctor."""

import copy

import pytest

from hermes_cli.config_defaults_voice import VOICE_DEFAULTS
from hermes_cli.config_issues import ConfigIssue
from hermes_cli.config_value_checks import _validate_voice, voice_live_config_errors


def _voice(**overrides):
    voice = copy.deepcopy(VOICE_DEFAULTS)
    voice.update(overrides)
    return voice


def _gemini(**overrides):
    voice = copy.deepcopy(VOICE_DEFAULTS)
    gemini_live = voice["gemini_live"]
    assert isinstance(gemini_live, dict)
    gemini_live.update(overrides)
    return voice


class TestShippedDefaults:

    def test_defaults_block_has_no_errors(self):
        assert voice_live_config_errors(copy.deepcopy(VOICE_DEFAULTS)) == []

    def test_defaults_block_reports_no_validate_voice_issues(self):
        issues: list[ConfigIssue] = []
        _validate_voice({"voice": copy.deepcopy(VOICE_DEFAULTS)}, issues)
        assert issues == []


class TestVoiceChatMode:

    @pytest.mark.parametrize("mode", ["chained", "gpt-live", "gemini-live"])
    def test_canonical_modes_pass(self, mode):
        assert voice_live_config_errors({"voice_chat_mode": mode}) == []

    @pytest.mark.parametrize("mode", ["GPT_Live", "gemini", None])
    def test_read_side_aliases_and_unset_mode_pass(self, mode):
        # live.voice_chat_mode reads these spellings too, so saving them is not an error.
        assert voice_live_config_errors({"voice_chat_mode": mode}) == []

    def test_unknown_mode_is_one_error_naming_the_key(self):
        errors = voice_live_config_errors({"voice_chat_mode": "realtime"})
        assert len(errors) == 1
        assert "voice_chat_mode" in errors[0]


class TestGeminiLiveApiKey:

    def test_api_key_in_config_is_rejected_and_points_at_env(self):
        errors = voice_live_config_errors(_gemini(api_key="sk-live-secret"))
        assert len(errors) == 1
        assert "GEMINI_LIVE_API_KEY" in errors[0]

    def test_api_key_value_is_never_echoed(self):
        errors = voice_live_config_errors(_gemini(api_key="sk-live-secret"))
        assert all("sk-live-secret" not in message for message in errors)


class TestGeminiLiveFields:

    @pytest.mark.parametrize("level", ["auto", "minimal", "low", "medium", "high", "HIGH"])
    def test_thinking_levels_are_case_insensitive(self, level):
        assert voice_live_config_errors(_gemini(thinking_level=level)) == []

    def test_unknown_thinking_level_is_one_error(self):
        errors = voice_live_config_errors(_gemini(thinking_level="ultra"))
        assert len(errors) == 1
        assert "thinking_level" in errors[0]

    @pytest.mark.parametrize("model", ["gemini-4-live", "models/gemini-4-live", "gemini-3.1-flash-live"])
    def test_model_ids_with_optional_models_prefix_pass(self, model):
        assert voice_live_config_errors(_gemini(model=model)) == []

    @pytest.mark.parametrize("model", ["gemini 4", "", "models/", "gemini_4", "Gemini-4-Live"])
    def test_malformed_model_ids_are_one_error(self, model):
        errors = voice_live_config_errors(_gemini(model=model))
        assert len(errors) == 1
        assert "model" in errors[0]

    @pytest.mark.parametrize("voice_name", ["Kore", "Puck", "Kore Two", "x" * 64])
    def test_voice_names_within_the_pattern_pass(self, voice_name):
        assert voice_live_config_errors(_gemini(voice=voice_name)) == []

    @pytest.mark.parametrize("voice_name", ["", "x" * 70])
    def test_empty_or_overlong_voice_names_are_one_error(self, voice_name):
        errors = voice_live_config_errors(_gemini(voice=voice_name))
        assert len(errors) == 1
        assert "voice" in errors[0]

    def test_instructions_at_the_limit_pass(self):
        assert voice_live_config_errors(_gemini(instructions="x" * 4000)) == []

    def test_unset_instructions_and_base_url_pass(self):
        assert voice_live_config_errors(_gemini(instructions=None, base_url=None)) == []

    def test_instructions_over_the_limit_is_one_error_not_echoed(self):
        errors = voice_live_config_errors(_gemini(instructions="x" * 4001))
        assert len(errors) == 1
        assert "instructions" in errors[0]
        assert "x" * 20 not in errors[0]

    @pytest.mark.parametrize("base_url", [
        "",
        "https://h.example/v1",
        "https://proxy.example/v",
        "https://x.example/v",
        "http://localhost:8080",
        "http://localhost:9",
        "http://127.0.0.1:9",
        "http://[::1]:9",
    ])
    def test_base_url_empty_https_or_loopback_http_passes(self, base_url):
        assert voice_live_config_errors(_gemini(base_url=base_url)) == []

    @pytest.mark.parametrize("base_url", ["ftp://x", "proxy.example", "http://proxy.example"])
    def test_base_url_other_schemes_or_cleartext_remote_hosts_are_one_error(self, base_url):
        errors = voice_live_config_errors(_gemini(base_url=base_url))
        assert len(errors) == 1
        assert "base_url" in errors[0]

    @pytest.mark.parametrize("base_url", [
        "https://[::1",
        "https://u:p@h.example",
        "https://h.example/?a=1",
        "https://h.example/#f",
        "https://h.example/ x",
        "https://proxy.example\\foo",
        "https://h.example/\x07",
        "https://@h.example",
        "https://h.example?",
        "https://h.example#",
        "https://h.example:99999",
        "https://h.example:x",
    ])
    def test_base_url_with_malformed_authority_credentials_query_fragment_or_blanks_is_one_error(self, base_url):
        # The permanent key rides every mint to this origin, so anything that could smuggle
        # credentials or a path/query override is refused even over https.
        errors = voice_live_config_errors(_gemini(base_url=base_url))
        assert len(errors) == 1
        assert "base_url" in errors[0]

    def test_base_url_userinfo_password_is_never_echoed(self):
        errors = voice_live_config_errors(_gemini(base_url="https://u:hunter2@h.example"))
        assert len(errors) == 1
        assert "hunter2" not in errors[0]


class TestGeminiLiveSectionShape:

    @pytest.mark.parametrize("section", ["oops", ["model", "voice"]])
    def test_non_mapping_section_is_an_error(self, section):
        errors = voice_live_config_errors({"gemini_live": section})
        assert len(errors) == 1
        assert "gemini_live" in errors[0]

    def test_missing_voice_mapping_is_not_an_error(self):
        assert voice_live_config_errors(None) == []


class TestPreviousExemption:
    """``previous`` is the voice mapping already saved. The Settings page PUTs its whole defaulted
    record, so a value that is unchanged is not judged again: a bad value already on disk must not
    block an unrelated save (doctor keeps reporting it). ``gemini_live.api_key`` is the one field
    that is never exempt, so it is never judged as unchanged."""

    def test_api_key_already_saved_and_unchanged_is_still_one_error_not_echoed(self):
        saved = _gemini(api_key="sk-live-secret")
        errors = voice_live_config_errors(_gemini(api_key="sk-live-secret"), saved)
        assert len(errors) == 1
        assert "GEMINI_LIVE_API_KEY" in errors[0]
        assert "sk-live-secret" not in errors[0]

    def test_bad_base_url_already_saved_and_unchanged_passes(self):
        saved = _gemini(base_url="https://h.example/?a=1")
        assert voice_live_config_errors(_gemini(base_url="https://h.example/?a=1"), saved) == []

    def test_api_key_newly_added_is_one_error_not_echoed(self):
        errors = voice_live_config_errors(_gemini(api_key="sk-live-secret"), _gemini())
        assert len(errors) == 1
        assert "GEMINI_LIVE_API_KEY" in errors[0]
        assert "sk-live-secret" not in errors[0]

    def test_changed_api_key_is_one_error_not_echoed(self):
        errors = voice_live_config_errors(_gemini(api_key="sk-new-secret"), _gemini(api_key="sk-old-secret"))
        assert len(errors) == 1
        assert "GEMINI_LIVE_API_KEY" in errors[0]
        assert "sk-new-secret" not in errors[0]
        assert "sk-old-secret" not in errors[0]

    def test_bad_thinking_level_already_saved_and_unchanged_passes(self):
        saved = _gemini(thinking_level="ultra")
        assert voice_live_config_errors(_gemini(thinking_level="ultra"), saved) == []

    def test_bad_thinking_level_newly_added_is_one_error(self):
        errors = voice_live_config_errors(_gemini(thinking_level="ultra"), _gemini())
        assert len(errors) == 1
        assert "thinking_level" in errors[0]

    def test_changed_bad_thinking_level_is_one_error(self):
        errors = voice_live_config_errors(_gemini(thinking_level="extreme"), _gemini(thinking_level="ultra"))
        assert len(errors) == 1
        assert "thinking_level" in errors[0]

    def test_saved_bad_values_do_not_block_an_unrelated_valid_change(self):
        saved = _gemini(thinking_level="ultra", base_url="http://example.com")
        save = _gemini(thinking_level="ultra", base_url="http://example.com", voice="Puck")
        assert voice_live_config_errors(save, saved) == []

    def test_only_the_newly_bad_field_is_reported_beside_saved_bad_values(self):
        saved = _gemini(thinking_level="ultra", base_url="http://example.com")
        save = _gemini(thinking_level="ultra", base_url="http://example.com", voice="")
        errors = voice_live_config_errors(save, saved)
        assert len(errors) == 1
        assert "voice" in errors[0]

    def test_unchanged_bad_mode_already_saved_passes(self):
        assert voice_live_config_errors({"voice_chat_mode": "realtime"}, {"voice_chat_mode": "realtime"}) == []


class TestValidateVoiceIssues:

    def test_bad_mode_is_an_error_issue_with_a_hint(self):
        issues: list[ConfigIssue] = []
        _validate_voice({"voice": _voice(voice_chat_mode="realtime")}, issues)
        assert len(issues) == 1
        assert issues[0].severity == "error"
        assert "voice_chat_mode" in issues[0].message
        assert "gemini-live" in issues[0].hint

    def test_api_key_issue_names_the_env_var(self):
        issues: list[ConfigIssue] = []
        _validate_voice({"voice": _gemini(api_key="sk-live-secret")}, issues)
        assert [issue.severity for issue in issues] == ["error"]
        assert "GEMINI_LIVE_API_KEY" in issues[0].message
        assert "sk-live-secret" not in issues[0].message

    def test_each_bad_gemini_field_is_its_own_error_issue(self):
        issues: list[ConfigIssue] = []
        _validate_voice({"voice": _gemini(thinking_level="ultra", voice="")}, issues)
        assert len(issues) == 2
        assert all(issue.severity == "error" for issue in issues)

    def test_absent_voice_section_is_silent(self):
        issues: list[ConfigIssue] = []
        _validate_voice({}, issues)
        assert issues == []
