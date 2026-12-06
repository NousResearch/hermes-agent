"""A reasoning stream that keeps restating its own sentences is recognised mid-stream.

``RunawayStreamWatch`` needs exact contiguous repeats to dominate a 64k-char tail. Two shapes
recorded with a hosted reasoning model slip past it: a multi-paragraph plan restated every few
thousand characters with other sentences in between (8 restatements in 54k chars, never cut),
and a slow spiral that only tightens into an exact loop later (cut at 64k of 409k chars, and the
turn then ended with an error). The fixtures reproduce those shapes with synthetic text; the
turn-level recovery is in ``test_repetition_recovery.py``.
"""

from __future__ import annotations

import tracemalloc
from types import SimpleNamespace

import pytest

from agent.circling_guard import (
    _MAX_DISTINCT_UNITS,
    DEFAULT_MIN_CHARS,
    CirclingSettings,
    CirclingStreamWatch,
    ReasoningStreamWatch,
    RecoverySettings,
    apply_repetition_guard_config,
    recovery_feedback,
    settings_from_config,
)
from agent.repetition_guard import RunawayStreamWatch
from tests.fakes.circling_text import PLAN, distinct_text, restated_plan


def _fired_at(watch, text: str, step: int = 37):
    for i in range(0, len(text), step):
        if watch.feed(text[i:i + step]):
            return i + step
    return None


def test_a_plan_that_starts_after_the_counter_fills_is_still_circling():
    watch = CirclingStreamWatch()
    for i in range(_MAX_DISTINCT_UNITS):
        assert not watch.feed(f"Observation {i}: checked a distinct sample in the input.\n")
    assert _fired_at(watch, restated_plan(80)) is not None
    assert len(watch._counts) <= _MAX_DISTINCT_UNITS


def test_long_lines_are_distinguished_without_retaining_their_text():
    watch = CirclingStreamWatch(CirclingSettings(min_chars=0))
    prefix = "x" * 65_536
    tracing = tracemalloc.is_tracing()
    if not tracing:
        tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        for i in range(128):
            assert not watch.feed(f"{prefix}{i}\n")
        retained = tracemalloc.get_traced_memory()[0] - before
    finally:
        if not tracing:
            tracemalloc.stop()

    assert retained < 1_000_000  # 8 MiB of distinct lines differing only in their final characters
    assert any(watch.feed(f"{prefix}127\n") for _ in range(100))


class TestCirclingStreamWatch:
    def test_restated_plan_is_caught_and_the_tail_watch_misses_it(self):
        text = restated_plan(80)
        assert len(text) > 50_000
        assert _fired_at(RunawayStreamWatch(), text) is None

        fired = _fired_at(CirclingStreamWatch(), text)

        assert fired is not None and fired < 30_000

    def test_fires_no_earlier_than_the_floor(self):
        loop = "Let me check the queue worker and try to start it again.\n" * 2_000

        assert _fired_at(CirclingStreamWatch(), loop) == pytest.approx(DEFAULT_MIN_CHARS, abs=100)

    def test_new_text_after_distinct_text_keeps_the_watch_quiet(self):
        assert _fired_at(CirclingStreamWatch(), distinct_text(200_000)) is None

    def test_loop_after_long_distinct_prefix_is_caught_within_one_window(self):
        prefix = distinct_text(100_000)

        fired = _fired_at(CirclingStreamWatch(), prefix + restated_plan(80))

        assert fired is not None and fired - len(prefix) < 30_000

    def test_one_restatement_is_not_circling(self):
        twice = distinct_text(9_000) + restated_plan(2) + distinct_text(9_000)

        assert _fired_at(CirclingStreamWatch(), twice) is None

    def test_short_units_are_ignored(self):
        code = "    else:\n        return None\n    }\n" * 3_000

        assert _fired_at(CirclingStreamWatch(), code) is None

    def test_a_plan_restated_on_one_long_line_is_judged_by_sentence(self):
        glued = restated_plan(80, paragraph_break=" ")
        assert "\n" not in glued.rstrip("\n")

        fired = _fired_at(CirclingStreamWatch(), glued)

        assert fired is not None and fired < 30_000  # judged as it streams, not at the closing newline

    @pytest.mark.parametrize("step", [37, 8_192, 65_536, 400_000])
    def test_unbroken_text_is_judged_whatever_the_delta_size(self, step):
        """No line or sentence break (minified JSON, CJK prose): released in slices, never held back."""
        unit = "abcdefghijklmnopqrstuvwxyz0123456789ABCD"  # 40 chars: every 4,000-char slice is the same
        watch = CirclingStreamWatch()

        fired = _fired_at(watch, unit * 10_000, step)

        assert fired is not None and fired <= 61 * 4_000 + step  # 60 slices fill the window

    def test_settings_trade_latency_for_strictness(self):
        text = restated_plan(80)
        loose = _fired_at(CirclingStreamWatch(CirclingSettings(window_units=24, stale_ratio=0.8, min_chars=0)), text)
        strict = _fired_at(CirclingStreamWatch(CirclingSettings(window_units=120, repeat_count=6)), text)

        assert loose < strict

    def test_feedback_counts_the_repeats_and_quotes_no_reasoning(self):
        watch = CirclingStreamWatch()
        _fired_at(watch, restated_plan(80))

        message = recovery_feedback(watch.repeated_counts())

        assert message.startswith("[System: ")
        assert f"{watch.repeated_counts()[0]} times" in message
        assert not any(sentence.lower() in message.lower() for sentence in PLAN)
        assert "blocker report" in message


# Text that repeats lines for good reasons must never look like circling (the controls the
# defaults were checked against). Repeating one sentence 500 times IS cut, after 8k chars.
_LEGITIMATE_REPETITION = {
    "asked-for-repeat": "Hello world, this is a sentence the user asked me to repeat many times.\n" * 50,
    "rows-sharing-a-suffix": "".join(
        f"| {i:05d} | status: pending review by the on-call engineer before the next release window |\n"
        for i in range(2_000)),
    "rows-sharing-a-sentence": "".join(
        f"Row {i} is done. It is pending review by the on-call engineer before the next release window.\n"
        for i in range(2_000)),
    "templated-yaml": "".join(
        f"- name: service-{i:03d}\n  image: registry.example.com/team/service-{i:03d}:1.4.{i}\n  replicas: 2\n"
        '  limits: {cpu: "500m", memory: "256Mi", ephemeral-storage: "1Gi"}\n'
        '  healthcheck: "curl -fsS http://localhost:8080/healthz || exit 1"\n'
        for i in range(300)),
    "test-boilerplate": "".join(
        f"def test_item_{i}(client):\n    response = client.get('/api/items/{i}?expand=owner')\n"
        "    assert response.status_code == 200, 'unexpected status for the item endpoint'\n"
        "    assert response.json()['owner'] == 'fixture-user', 'owner should be the fixture user'\n\n"
        for i in range(400)),
}


@pytest.mark.parametrize("text", _LEGITIMATE_REPETITION.values(), ids=_LEGITIMATE_REPETITION.keys())
def test_legitimate_repetition_is_not_circling(text):
    assert _fired_at(CirclingStreamWatch(), text) is None


class TestReasoningStreamWatch:
    def test_cut_names_the_detector_the_size_and_the_repeat_counts(self):
        watch = ReasoningStreamWatch()
        fired = _fired_at(watch, restated_plan(80))
        response = SimpleNamespace()

        watch.mark_cut(response, "reasoning")

        cut = response._repetition_cut
        assert (cut.channel, cut.detector, cut.chars) == ("reasoning", "circling", fired)
        assert cut.repeated_counts and all(count >= 3 for count in cut.repeated_counts)

    def test_an_exact_loop_is_still_cut_by_the_tail_watch(self):
        watch = ReasoningStreamWatch(SimpleNamespace(_circling_settings=None))
        loop = "De bot en de werkers blijven lopen. Ik zoek het punt waar de tekst binnenkomt. " * 2_000

        assert _fired_at(watch, loop) is not None
        assert watch.cut("reasoning").detector == "exact_loop"

    def test_disabled_circling_lets_a_restated_plan_through(self):
        assert _fired_at(ReasoningStreamWatch(SimpleNamespace(_circling_settings=None)), restated_plan(80)) is None

    @pytest.mark.parametrize("plain", [lambda i: ".", lambda i: f"Summary of part {i}: weighing the inputs."],
                             ids=["sparse-fragment", "distinct-summary"])
    def test_circling_in_the_details_is_cut_whatever_the_plain_field_carries(self, plain):
        watch = ReasoningStreamWatch()
        text = restated_plan(80)

        fired = any(watch.feed(plain(i), text[i:i + 200]) for i in range(0, len(text), 200))

        assert fired and watch.cut("reasoning").detector == "circling"
        assert 8_000 <= watch.cut("reasoning").chars < 30_000  # the size of what the user was shown

    def test_a_loop_in_the_details_alone_is_cut(self):
        watch = ReasoningStreamWatch()
        loop = "Weighing the same option again and again until something changes.\n"

        assert any(watch.feed(f"step {i}. ", loop * 10) for i in range(2_000))


def test_the_turn_summary_keeps_a_repeated_secret_out_of_the_stored_result():
    """The summary is merged into the turn result, which the gateway stores after a case-sensitive
    secret redaction: folded reasoning text would carry a lowercased key straight past it."""
    from gateway.session_results import _redacted

    from agent.circling_guard import RepetitionTurn

    key = "AKIAIOSFODNN7EXAMPLE"
    lap = f"The credential in the env file is {key} and I need to check it once more.\n" + "".join(
        f"Step {i}: re-read the configuration loader and compare the values again.\n" for i in range(4))
    watch = ReasoningStreamWatch()
    assert _fired_at(watch, lap * 200) is not None
    turn = RepetitionTurn()

    turn.note_cut(watch.cut("reasoning"))

    assert key.lower() not in str(_redacted(turn.summary())).lower()
    assert max(turn.summary()["repeated_counts"]) >= 3


class TestConfig:
    def test_missing_section_gives_the_defaults(self):
        agent = SimpleNamespace()

        apply_repetition_guard_config(agent, None)

        assert agent._circling_settings == CirclingSettings()
        assert (agent._repetition_recovery_limit, agent._repetition_recovery_reasoning_off) == (1, False)

    def test_section_is_read(self):
        section = {"circling": {"window_units": 40, "stale_ratio": 0.9, "repeat_count": 4, "min_chars": 12000},
                   "recovery": {"max_attempts": 0, "reasoning": False}}  # unquoted YAML ``off`` is False
        agent = SimpleNamespace()

        apply_repetition_guard_config(agent, section)

        assert agent._circling_settings == CirclingSettings(
            window_units=40, stale_ratio=0.9, repeat_count=4, min_chars=12_000)
        assert (agent._repetition_recovery_limit, agent._repetition_recovery_reasoning_off) == (0, True)

    @pytest.mark.parametrize("enabled", [False, "false", "off", "no"])
    def test_disabled_circling_is_none(self, enabled):
        assert settings_from_config({"enabled": enabled}) is None

    @pytest.mark.parametrize("enabled", [0, 0.0])
    def test_a_numeric_zero_disables_circling(self, enabled):
        assert settings_from_config({"enabled": enabled}) is None
        assert settings_from_config({"enabled": 1}) == CirclingSettings()

    def test_the_section_itself_set_to_false_disables_circling(self):
        agent = SimpleNamespace()

        apply_repetition_guard_config(agent, {"circling": False})  # ``circling: off`` in YAML

        assert agent._circling_settings is None

    @pytest.mark.parametrize("huge", [10**19, 1e19, 1e308, "9999999999999999999999"])
    def test_a_count_too_large_to_use_falls_back_to_the_default(self, huge):
        settings = settings_from_config({"window_units": huge, "repeat_count": huge})

        assert settings == CirclingSettings()
        assert CirclingStreamWatch(settings).feed("a window must be constructible\n") is False
        assert RecoverySettings.from_mapping({"max_attempts": huge}) == RecoverySettings()

    def test_a_ratio_past_the_float_range_falls_back_to_the_default(self):
        assert settings_from_config({"stale_ratio": 10**400}) == CirclingSettings()

    def test_bad_values_fall_back_to_the_defaults(self):
        d = CirclingSettings()

        settings = settings_from_config({
            "enabled": "maybe", "window_units": "wide", "stale_ratio": 1.5, "repeat_count": 1, "min_chars": -5})

        assert settings == d
        assert settings_from_config("not a mapping") == d
        assert settings_from_config({"window_units": True, "stale_ratio": 0}) == d
        assert RecoverySettings.from_mapping({"max_attempts": -1, "reasoning": "sometimes"}) == RecoverySettings()
        for count in (float("inf"), float("nan"), 0.5):  # YAML .inf (raised OverflowError at agent build), .nan, a fraction
            assert RecoverySettings.from_mapping({"max_attempts": count}) == RecoverySettings()
            assert settings_from_config({"window_units": count}) == d
        assert RecoverySettings.from_mapping([1]) == RecoverySettings()

    def test_bad_values_log_one_warning_naming_each_key_and_its_default(self, caplog):
        section = {"circling": {"enabled": "maybe", "window_units": "wide", "stale_ratio": 10**400,
                                "repeat_count": 3},
                   "recovery": {"max_attempts": float("inf"), "reasoning": "sometimes"}}
        agent = SimpleNamespace()

        with caplog.at_level("WARNING", logger="agent.circling_guard"):
            apply_repetition_guard_config(agent, section)

        assert agent._circling_settings == CirclingSettings(repeat_count=3)
        warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
        assert len(warnings) == 1
        d = CirclingSettings()
        for key, default in (("circling.enabled", True), ("circling.window_units", d.window_units),
                             ("circling.stale_ratio", d.stale_ratio), ("recovery.max_attempts", 1),
                             ("recovery.reasoning", "keep")):
            assert f"repetition_guard.{key} -> {default!r}" in warnings[0]
        assert "repeat_count" not in warnings[0]
        assert not any(bad in warnings[0] for bad in ("maybe", "wide", "inf", "sometimes"))  # no config text

    @pytest.mark.parametrize("section", [None, {}, {"circling": {"enabled": "off"}}, {"circling": False},
                                         {"circling": {"window_units": "40", "min_chars": 0},
                                          "recovery": {"max_attempts": 0, "reasoning": " OFF "}}])
    def test_good_or_missing_values_log_nothing(self, section, caplog):
        with caplog.at_level("WARNING", logger="agent.circling_guard"):
            apply_repetition_guard_config(SimpleNamespace(), section)

        assert not caplog.records

    def test_a_section_that_is_not_a_mapping_is_named(self, caplog):
        with caplog.at_level("WARNING", logger="agent.circling_guard"):
            apply_repetition_guard_config(SimpleNamespace(), {"circling": 5, "recovery": "twice"})

        (warning,) = [r.getMessage() for r in caplog.records]
        assert "repetition_guard.circling -> {" in warning and "'repeat_count': 3" in warning
        assert "repetition_guard.recovery -> {" in warning and "'max_attempts': 1" in warning
        assert "twice" not in warning


def test_the_character_floor_does_not_depend_on_how_the_stream_was_chunked():
    quote = "The worker is waiting for the next heartbeat.\n"
    prefix = quote * 80
    text = prefix + "".join(f"Observation {i}: this sample has its own distinct measurement.\n" for i in range(200))
    assert len(prefix) < DEFAULT_MIN_CHARS < len(text)
    streamed = CirclingStreamWatch()
    assert not any(streamed.feed(line) for line in text.splitlines(keepends=True))
    assert not CirclingStreamWatch().feed(text)


# ---- behaviours no test pinned (mutation survivors of the circling-guard change) ------------------

def _numbered(tag: str, count: int) -> list[str]:
    return [f"{tag} statement {i:04d} about the queue worker and its restart policy.\n" for i in range(count)]


def test_an_empty_delta_never_cuts():
    assert CirclingStreamWatch().feed("") is False
    assert ReasoningStreamWatch().feed("", "") is False


def test_distinct_units_are_capped():
    watch = CirclingStreamWatch()
    for line in _numbered("Distinct", _MAX_DISTINCT_UNITS + 50):
        watch.feed(line)

    assert len(watch._counts) == _MAX_DISTINCT_UNITS


def test_one_restatement_after_an_earlier_loop_is_not_circling():
    """The heavy share is judged over the window, not over the whole reply."""
    watch = CirclingStreamWatch(CirclingSettings(min_chars=20_000, repeat_count=3))
    earlier_loop = "".join(_numbered("Earlier", 40)) * 3
    fresh = "".join(_numbered("Fresh", 100))
    restated_once = "".join(_numbered("Later", 60)) * 2

    assert _fired_at(watch, earlier_loop + fresh + restated_once) is None


def test_repeat_counts_lead_with_the_most_repeated():
    watch = CirclingStreamWatch()
    often, twice = _numbered("Often", 1)[0], _numbered("Twice", 1)[0]
    for line in [often] * 5 + [twice] * 2:
        watch.feed(line)

    assert watch.repeated_counts() == [5, 2]
    assert watch.repeated_counts(limit=1) == [5]


@pytest.mark.parametrize("enabled", ["true", "yes", "on", "1", " ON "])
def test_enabled_words_keep_circling_on(enabled):
    assert settings_from_config({"enabled": enabled}) == CirclingSettings()


def test_a_boolean_ratio_falls_back_to_the_default():
    assert settings_from_config({"stale_ratio": True}) == CirclingSettings()


@pytest.mark.parametrize("value", ["off", " OFF "])
def test_quoted_off_turns_recovery_reasoning_off(value):
    assert RecoverySettings.from_mapping({"reasoning": value}).reasoning == "off"


def test_a_visible_text_cut_carries_no_reasoning_detail():
    watch = ReasoningStreamWatch()
    for i in range(0, 12_000, 200):
        watch.feed(restated_plan(80)[i:i + 200])

    cut = watch.cut("content")

    assert (cut.detector, cut.chars, cut.repeated_counts) == ("exact_loop", None, ())
