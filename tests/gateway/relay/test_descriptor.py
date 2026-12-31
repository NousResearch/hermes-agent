"""Tests for the experimental CapabilityDescriptor (relay Phase 0, Task 0.2)."""

from dataclasses import dataclass

import pytest

from gateway.relay.descriptor import CONTRACT_VERSION, CapabilityDescriptor


def _telegram_descriptor(**overrides) -> CapabilityDescriptor:
    base = dict(
        contract_version=CONTRACT_VERSION,
        platform="telegram",
        label="Telegram",
        max_message_length=4096,
        supports_draft_streaming=False,
        supports_edit=True,
        supports_threads=True,
        markdown_dialect="markdown_v2",
        len_unit="utf16",
        emoji="\u2708\ufe0f",
        platform_hint="You are on Telegram.",
        pii_safe=False,
    )
    base.update(overrides)
    return CapabilityDescriptor(**base)






# ─────────────── supported_ops (op-level capability discovery, Phase 1) ───────────────


def test_supports_op_legacy_connector_assumes_legacy_set():
    """An empty supported_ops means the connector predates op discovery: the
    legacy four ops are assumed supported (old connectors keep working), while
    NEW ops are not (discovery semantics — never probe by trying)."""
    d = _telegram_descriptor()  # no supported_ops
    for op in ("send", "edit", "typing", "follow_up"):
        assert d.supports_op(op) is True, op
    assert d.supports_op("get_chat_info") is False


def test_from_json_normalizes_malformed_supported_ops():
    """Non-list shapes and non-string members degrade to the legacy fallback
    (empty tuple), never raise — malformed input can't break the handshake."""
    base = (
        '{"contract_version": 1, "platform": "x", "label": "X", '
        '"max_message_length": 2000, "supports_draft_streaming": false, '
        '"supports_edit": true, "supports_threads": false, '
        '"markdown_dialect": "plain", "len_unit": "chars", '
    )
    d = CapabilityDescriptor.from_json(base + '"supported_ops": "send"}')
    assert d.supported_ops == ()
    d = CapabilityDescriptor.from_json(base + '"supported_ops": ["send", 7, null, ""]}')
    assert d.supported_ops == ("send",)


# ─────────────── trust boundary: a hostile frame degrades, never raises ───────────────


def _placeholder() -> CapabilityDescriptor:
    """The all-defaults descriptor: what any unusable frame must read as."""
    return _telegram_descriptor(
        platform="",
        label="",
        max_message_length=4096,
        supports_draft_streaming=False,
        supports_edit=False,
        supports_threads=False,
        markdown_dialect="plain",
        len_unit="chars",
        emoji="\U0001f50c",
        platform_hint="",
    )


@pytest.mark.parametrize(
    "payload",
    [
        "",  # nothing at all
        "not json",
        '{"platform": ',  # truncated
        "null",
        "[]",
        "3",
        '"x"',
        "{}",
        '{"platform": "x"}',  # required fields absent
        '{"platform": null}',
        '{"platform": 123, "contract_version": "bad", "supports_edit": "yes"}',
        '{"contract_version": true, "max_message_length": true}',
        '{"max_message_length": -1, "len_unit": ["chars"]}',
        '{"markdown_dialect": 7, "supports_threads": "on", "emoji": 3}',
        '{"supported_ops": 7}',
        '{"max_message_length": 1e309}',  # JSON parses this as float("inf")
        '{"max_message_length": Infinity}',
        '{"max_message_length": NaN}',
        pytest.param('{"max_message_length": ' + "9" * 5000 + "}", id="digit-bomb"),
        pytest.param("[" * 100_000 + "]" * 100_000, id="nested-bomb"),
    ],
)
def test_from_json_never_raises_on_an_unusable_frame(payload):
    """The handshake payload is attacker-controlled: garbage must read as a
    degraded descriptor, never raise into the read loop."""
    d = CapabilityDescriptor.from_json(payload)
    assert d.contract_version == CONTRACT_VERSION
    assert isinstance(d.max_message_length, int) and d.max_message_length > 0
    assert d.supports_op("send")  # legacy fallback stays readable
    CapabilityDescriptor.from_json(d.to_json())  # wire form still round-trips


@pytest.mark.parametrize("payload", ["{}", "null", "[]", "3", "", "not json"])
def test_from_json_falls_back_to_the_placeholder_descriptor(payload):
    assert CapabilityDescriptor.from_json(payload) == _placeholder()


def test_from_json_survives_parser_limits():
    """A 5000-digit integer trips int(str)'s digit limit and a deep array blows the
    parser's stack; both are ValueError/RecursionError, not a failed handshake."""
    assert CapabilityDescriptor.from_json('{"max_message_length": ' + "9" * 5000 + "}") == _placeholder()
    assert CapabilityDescriptor.from_json("[" * 100_000 + "]" * 100_000) == _placeholder()


@pytest.mark.parametrize("payload", ["1e309", "1e999", "Infinity", "-Infinity", "NaN"])
def test_from_json_survives_a_non_finite_length(payload):
    """JSON floats have no bound, so ``int()`` can raise OverflowError:
    a non-finite length must read as the 4096 default, not tear down the reader."""
    d = CapabilityDescriptor.from_json('{"max_message_length": ' + payload + "}")
    assert d.max_message_length == 4096


def test_from_json_coerces_a_numeric_length_string():
    """A connector sending the length as a string keeps its value, as an int."""
    assert CapabilityDescriptor.from_json('{"max_message_length": "2400"}').max_message_length == 2400


def test_from_json_round_trips_a_well_formed_descriptor():
    """Normalization must not touch a frame the current connector sends."""
    original = _telegram_descriptor(supported_ops=("send", "edit"))
    assert CapabilityDescriptor.from_json(original.to_json()) == original


def test_from_json_honors_a_field_added_to_the_dataclass():
    """Normalization walks the dataclass fields, so an optional field added to
    ``CapabilityDescriptor`` is read from the frame (and keeps its own default
    when absent) instead of being silently dropped."""

    @dataclass(frozen=True)
    class Extended(CapabilityDescriptor):
        supports_reactions: bool = True

    assert Extended.from_json('{"platform": "slack", "supports_reactions": false}').supports_reactions is False
    assert Extended.from_json('{"platform": "slack"}').supports_reactions is True


def test_from_json_drops_unknown_future_keys():
    """Additive schema evolution: a newer connector's extra keys are ignored."""
    frame = '{"contract_version": 1, "platform": "slack", "future_knob": {"x": 1}}'
    assert CapabilityDescriptor.from_json(frame).platform == "slack"


# ─────────────── malformed handshake payloads (issue #180174, carried from PR #180266) ───────────────


def test_from_json_non_str_inputs_degrade_to_the_placeholder():
    """Non-str inputs (a caller passing the raw decoded value) degrade to the
    all-defaults descriptor instead of raising TypeError from json.loads."""
    for payload in (None, 7, ["x"], {"platform": "slack"}):
        assert CapabilityDescriptor.from_json(payload) == _placeholder(), payload


def test_from_json_zero_length_string_and_bool_length_fall_back_to_default():
    """``max_message_length`` given as a non-positive string or a bool maps to 4096."""
    assert CapabilityDescriptor.from_json('{"platform": "slack", "max_message_length": "0"}').max_message_length == 4096
    d = CapabilityDescriptor.from_json('{"platform": "slack", "max_message_length": true}')
    assert d.max_message_length == 4096
