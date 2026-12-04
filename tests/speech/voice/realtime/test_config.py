"""Tests for the xAI realtime voice settings and ``session.update`` payload (speech.voice.realtime.config)."""

import dataclasses

import pytest

from speech.voice.realtime import config as realtime_config
from speech.voice.realtime.config import (
    DEFAULT_REALTIME_KEYTERMS,
    DEFAULT_REALTIME_MODEL,
    INPUT_SAMPLE_RATE,
    RealtimeConfig,
    build_session_update,
    check_realtime_requirements,
    describe_xai_rejection,
    is_permanent_xai_rejection,
    load_realtime_config,
    realtime_voice_enabled,
)


# ---------------------------------------------------------------------------
# Config parsing
# ---------------------------------------------------------------------------

class TestLoadRealtimeConfig:
    def test_defaults_from_empty_config(self):
        cfg = load_realtime_config({})
        assert cfg.model == DEFAULT_REALTIME_MODEL
        assert cfg.brain == "supervisor" and cfg.supervisor
        assert cfg.vad_threshold is None
        assert cfg.vad_silence_ms is None
        assert cfg.language_hint == ""
        assert cfg.keyterms == ()
        assert cfg.idle_pause_seconds == 120.0
        assert cfg.discord_text_mirror is False

    def test_non_dict_voice_section_is_safe(self):
        # A hand-edited `voice: true` must not crash config loading.
        cfg = load_realtime_config(True)
        assert cfg.model == DEFAULT_REALTIME_MODEL

    def test_shipped_defaults_reproduce_the_dataclass_defaults(self):
        """DEFAULT_CONFIG's realtime block must be a complete, faithful
        spelling of RealtimeConfig: every setting the loader reads is
        declared there, and loading the shipped defaults changes nothing."""
        from hermes_cli.config_defaults import DEFAULT_CONFIG

        shipped = DEFAULT_CONFIG["voice"]["realtime"]
        loaded = load_realtime_config(DEFAULT_CONFIG["voice"])
        assert loaded == RealtimeConfig()
        # Every key the loader reads from the realtime block has a
        # documented default.
        for key in (
            "enabled", "model", "url", "brain", "voice", "instructions",
            "full_duplex", "vad_threshold", "vad_silence_ms",
            "vad_prefix_padding_ms", "language_hint", "keyterms",
            "idle_pause_seconds", "require_wake_name", "wake_names",
            "discord_text_mirror", "discord", "narrate_progress",
        ):
            assert key in shipped, key

    def test_overrides_applied(self):
        cfg = load_realtime_config({
            "realtime": {
                "model": "grok-voice-think-fast-2.0",
                "vad_threshold": 0.5,
                "vad_silence_ms": 1200,
                "vad_prefix_padding_ms": 500,
                "language_hint": "ja",
                "keyterms": ["Hermes", " Nous ", ""],
                "idle_pause_seconds": 0,
            },
        })
        assert cfg.model == "grok-voice-think-fast-2.0"
        assert cfg.vad_threshold == 0.5
        assert cfg.vad_silence_ms == 1200
        assert cfg.vad_prefix_padding_ms == 500
        assert cfg.language_hint == "ja"
        assert cfg.keyterms == ("Hermes", "Nous")
        assert cfg.idle_pause_seconds == 0

    def test_yaml_shape_corruption_falls_back(self):
        # bool is an int subclass — `vad_threshold: true` must not become 1.0.
        cfg = load_realtime_config({
            "realtime": {
                "vad_threshold": True,
                "vad_silence_ms": "soon",
                "keyterms": "not-a-list",
            },
        })
        assert cfg.vad_threshold is None
        assert cfg.vad_silence_ms is None
        assert cfg.keyterms == ()

    def test_out_of_range_threshold_rejected(self):
        cfg = load_realtime_config({"realtime": {"vad_threshold": 3.0}})
        assert cfg.vad_threshold is None

    @pytest.mark.parametrize("raw", [float("inf"), float("-inf"), float("nan"), 10**400])
    @pytest.mark.parametrize(
        "key", ["vad_threshold", "vad_silence_ms", "vad_prefix_padding_ms", "idle_pause_seconds"],
    )
    def test_non_finite_numbers_keep_the_default(self, key, raw):
        """YAML ``.inf`` / ``.nan`` (or an int too large for a float) is not a setting:
        loading never raises (``int(inf)`` would) and the field keeps its default."""
        cfg = load_realtime_config({"realtime": {key: raw}})
        assert getattr(cfg, key) == getattr(RealtimeConfig(), key)

    @pytest.mark.parametrize("raw", [float("inf"), float("nan"), 10**400])
    def test_non_finite_barge_multiplier_keeps_the_default(self, raw):
        cfg = load_realtime_config({"barge_in_threshold_multiplier": raw})
        assert cfg.barge_multiplier == RealtimeConfig().barge_multiplier

    def test_discord_text_mirror_default_false(self):
        assert load_realtime_config({}).discord_text_mirror is False
        assert load_realtime_config({"realtime": {}}).discord_text_mirror is False

    def test_discord_text_mirror_opt_in(self):
        cfg = load_realtime_config({"realtime": {"discord_text_mirror": True}})
        assert cfg.discord_text_mirror is True


class TestRealtimeVoiceEnabled:
    def test_disabled_by_default(self):
        assert realtime_voice_enabled({}) is False
        assert realtime_voice_enabled({"realtime": {}}) is False
        assert realtime_voice_enabled(None) is False
        assert realtime_voice_enabled({"realtime": "yes"}) is False

    def test_enabled(self):
        assert realtime_voice_enabled({"realtime": {"enabled": True}}) is True

    @pytest.mark.parametrize("raw", ["false", "0", "no", False])
    def test_quoted_false_keeps_realtime_off(self, raw):
        assert realtime_voice_enabled({"realtime": {"enabled": raw}}) is False


# The on/off settings, as (field, config block holding the key, default). ``barge_in`` sits in
# ``voice:`` beside the other barge knobs; the rest are in ``voice.realtime``.
SWITCHES = [
    ("enabled", "realtime", False),
    ("discord", "realtime", False),
    ("narrate_progress", "realtime", False),
    ("full_duplex", "realtime", False),
    ("discord_text_mirror", "realtime", False),
    ("barge_in", "voice", True),
]


def _voice_cfg_with(key: str, block: str, value) -> dict:
    if block == "voice":
        return {key: value}
    return {"realtime": {key: value}}


class TestSwitches:
    """A hand-edited quoted ``"false"`` used to read as on, because ``bool("false")`` is True."""

    @pytest.mark.parametrize(("key", "block", "default"), SWITCHES)
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [("false", False), ("0", False), ("no", False), (False, False), ("true", True), (True, True)],
    )
    def test_value_parses_as_a_bool(self, key, block, default, raw, expected):
        cfg = load_realtime_config(_voice_cfg_with(key, block, raw))
        assert getattr(cfg, key) is expected

    @pytest.mark.parametrize(("key", "block", "default"), SWITCHES)
    def test_absent_keeps_the_default(self, key, block, default):
        assert getattr(load_realtime_config({}), key) is default
        assert getattr(load_realtime_config({"realtime": {}}), key) is default
        assert getattr(RealtimeConfig(), key) is default


class TestFrozen:
    def test_fields_cannot_be_reassigned(self):
        cfg = load_realtime_config({"realtime": {"enabled": True}})
        with pytest.raises(dataclasses.FrozenInstanceError):
            cfg.full_duplex = True

    def test_variants_are_built_with_replace(self):
        cfg = load_realtime_config({"realtime": {"keyterms": ["Nous"]}})
        forced = dataclasses.replace(cfg, full_duplex=True, idle_pause_seconds=0.0)
        assert (forced.full_duplex, forced.idle_pause_seconds) == (True, 0.0)
        assert (cfg.full_duplex, cfg.idle_pause_seconds) == (False, 120.0)
        assert forced.keyterms == cfg.keyterms == ("Nous",)


# ---------------------------------------------------------------------------
# xAI HTTP rejections
# ---------------------------------------------------------------------------

# Live xAI body for a wrong API key (HTTP 400 on both /v1/realtime and /v1/realtime/client_secrets).
_BAD_KEY_BODY = (
    b'{"code":"Client specified an invalid argument",'
    b'"error":"Incorrect API key provided. You can obtain an API key from https://console.x.ai."}'
)


class TestXaiRejections:
    @pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
    def test_client_errors_are_permanent(self, status):
        assert is_permanent_xai_rejection(status) is True

    @pytest.mark.parametrize("status", [408, 429, 500, 502, 503, 101, 200])
    def test_timeouts_rate_limits_and_server_errors_are_not(self, status):
        assert is_permanent_xai_rejection(status) is False

    def test_bad_key_reads_as_xais_sentence_not_raw_json(self):
        assert describe_xai_rejection(400, _BAD_KEY_BODY, what="realtime connection") == (
            "xAI rejected the realtime connection (HTTP 400): Incorrect API key provided. "
            "You can obtain an API key from https://console.x.ai."
        )

    @pytest.mark.parametrize(("body", "text"), [
        ('{"error": {"message": "Token expired", "type": "auth"}}', "Token expired"),
        ('{"message": "Forbidden region"}', "Forbidden region"),
        ('{"code": "Client specified an invalid argument"}', "Client specified an invalid argument"),
        ("upstream exploded", "upstream exploded"),
        ("[1, 2]", "[1, 2]"),
    ])
    def test_other_body_shapes(self, body, text):
        assert describe_xai_rejection(403, body) == f"xAI rejected the request (HTTP 403): {text}"

    def test_empty_body_names_only_the_status(self):
        assert describe_xai_rejection(401, b"") == "xAI rejected the request (HTTP 401)"

    def test_long_body_is_capped(self):
        assert len(describe_xai_rejection(400, "x" * 5000)) < 400


class TestCheckRealtimeRequirements:
    """The contract the CLI relies on: always ``(ok, detail)``, never an exception."""

    def test_broken_credential_store_is_reported(self, monkeypatch):
        pytest.importorskip("numpy")
        pytest.importorskip("websockets")
        from hermes_cli import auth_xai as xai_http

        def _broken(**_kw):
            raise RuntimeError("keyring locked")

        monkeypatch.setattr(xai_http, "resolve_xai_http_credentials", _broken)
        assert check_realtime_requirements(require_local_audio=False) == (
            False, "xAI credential resolution failed: keyring locked",
        )

    def test_unexpected_failure_is_reported(self, monkeypatch):
        def _broken(_require_local_audio):
            raise AttributeError("half-installed extension")

        monkeypatch.setattr(realtime_config, "_check_realtime_requirements", _broken)
        assert check_realtime_requirements() == (
            False, "realtime voice requirements check failed: half-installed extension",
        )


# ---------------------------------------------------------------------------
# session.update payload
# ---------------------------------------------------------------------------

class TestBuildSessionUpdate:
    def test_full_payload_shape(self):
        payload = build_session_update(RealtimeConfig(brain="ears"))
        assert payload["type"] == "session.update"
        session = payload["session"]
        td = session["turn_detection"]
        assert td["type"] == "server_vad"
        # The relay must never answer: best-effort OpenAI-compat suppression.
        assert td["create_response"] is False
        assert session["reasoning"] == {"effort": "none"}
        audio_in = session["audio"]["input"]
        assert audio_in["format"] == {"type": "audio/pcm", "rate": INPUT_SAMPLE_RATE}
        assert audio_in["transcription"]["model"] == "grok-transcribe"
        assert session.get("instructions")

    def test_vad_tuning_forwarded_only_when_set(self):
        payload = build_session_update(RealtimeConfig(
            vad_threshold=0.6, vad_silence_ms=900, vad_prefix_padding_ms=250,
        ))
        td = payload["session"]["turn_detection"]
        assert td["threshold"] == 0.6
        assert td["silence_duration_ms"] == 900
        assert td["prefix_padding_ms"] == 250

        bare = build_session_update(RealtimeConfig(brain="ears"))["session"]["turn_detection"]
        assert "threshold" not in bare
        assert "silence_duration_ms" not in bare
        assert "prefix_padding_ms" not in bare

    def test_language_hint_and_keyterms(self):
        payload = build_session_update(RealtimeConfig(
            language_hint="es-MX", keyterms=("Hermes", "Nous"),
        ))
        tr = payload["session"]["audio"]["input"]["transcription"]
        assert tr["language_hint"] == "es-MX"
        assert tr["keyterms"] == [*DEFAULT_REALTIME_KEYTERMS, "Nous"]

    def test_keyterms_respect_xai_per_term_and_count_caps(self):
        """xAI rejects a term over its per-term cap with an ``error`` event, which would spend
        the session's one-shot minimal-config retry on a payload that stays invalid — so every
        term the payload carries, from config or a caller merge, fits the cap."""
        from speech.voice.realtime.config import (
            MAX_KEYTERM_CHARS,
            MAX_KEYTERMS,
            load_realtime_config,
            merge_realtime_keyterms,
        )

        long_term = "x" * (MAX_KEYTERM_CHARS * 3)
        cfg = load_realtime_config({"realtime": {"keyterms": [long_term, "Nous"]}})
        payload = build_session_update(cfg)
        terms = payload["session"]["audio"]["input"]["transcription"]["keyterms"]
        assert all(len(t) <= MAX_KEYTERM_CHARS for t in terms)
        assert "Nous" in terms

        merged = merge_realtime_keyterms(
            [long_term], [f"term{i}" for i in range(MAX_KEYTERMS + 20)],
        )
        assert len(merged) <= MAX_KEYTERMS
        assert all(len(t) <= MAX_KEYTERM_CHARS for t in merged)

    def test_minimal_variant_drops_compat_extras_keeps_core(self):
        payload = build_session_update(
            RealtimeConfig(brain="ears", vad_threshold=0.7), minimal=True,
        )
        session = payload["session"]
        assert "create_response" not in session["turn_detection"]
        assert "reasoning" not in session
        # Core VAD + transcription survive the downgrade.
        assert session["turn_detection"]["type"] == "server_vad"
        assert session["turn_detection"]["threshold"] == 0.7
        assert session["audio"]["input"]["transcription"]["model"] == "grok-transcribe"

    def test_supervisor_payload_shape(self):
        from speech.voice.realtime.config import (
            CONSULT_TOOL_NAME,
            OUTPUT_SAMPLE_RATE,
            STEER_TOOL_NAME,
        )

        payload = build_session_update(RealtimeConfig(
            brain="supervisor", voice="ara", instructions_extra="Speak like a pirate.",
        ))
        session = payload["session"]
        # grok answers in supervisor mode — auto-responses must NOT be muted.
        assert "create_response" not in session["turn_detection"]
        assert session["voice"] == "ara"
        assert session["audio"]["output"]["format"]["rate"] == OUTPUT_SAMPLE_RATE
        tools = session["tools"]
        assert [t["name"] for t in tools] == [CONSULT_TOOL_NAME, STEER_TOOL_NAME]
        assert "task" in tools[0]["parameters"]["properties"]
        assert "instruction" in tools[1]["parameters"]["properties"]
        assert "NOT queued" in session["instructions"]
        assert "steer_hermes" in tools[0]["description"]
        assert CONSULT_TOOL_NAME in session["instructions"]
        assert STEER_TOOL_NAME in session["instructions"]
        assert "Speak like a pirate." in session["instructions"]
        # Input half is identical to ears mode: server VAD + transcription.
        assert session["turn_detection"]["type"] == "server_vad"
        assert session["audio"]["input"]["transcription"]["model"] == "grok-transcribe"

    def test_brain_config_parsing(self):
        """supervisor is the default; ears is the explicit opt-in; anything else keeps the default."""
        assert load_realtime_config({}).supervisor
        assert load_realtime_config({"realtime": {"brain": "supervisor"}}).supervisor
        assert load_realtime_config({"realtime": {"brain": "nonsense"}}).supervisor
        assert not load_realtime_config({"realtime": {"brain": "ears"}}).supervisor
        assert load_realtime_config({"realtime": {"brain": " Ears "}}).brain == "ears"
        cfg = load_realtime_config({"realtime": {"voice": " rex "}})
        assert cfg.voice == "rex"
