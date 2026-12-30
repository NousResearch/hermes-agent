"""Tests for the experimental CapabilityDescriptor (relay Phase 0, Task 0.2)."""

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


# ─────────────── malformed handshake payloads (issue #180174) ───────────────


def test_from_json_falls_back_to_defaults_on_corrupt_or_non_object_payloads():
    """A corrupt descriptor string or a non-object JSON payload degrades to the
    safe default descriptor instead of leaking JSONDecodeError/AttributeError
    through the transport's read loop (which ends the handshake)."""
    expected = CapabilityDescriptor(
        contract_version=CONTRACT_VERSION,
        platform="",
        label="",
        max_message_length=4096,
        supports_draft_streaming=False,
        supports_edit=False,
        supports_threads=False,
        markdown_dialect="plain",
        len_unit="chars",
    )
    for payload in ("{bad", "", "[]", "null", '"x"', "7", "true"):
        assert CapabilityDescriptor.from_json(payload) == expected, payload
    # Non-str inputs (e.g. a caller passing the raw decoded value) degrade the same way.
    for payload in (None, 7, ["x"]):
        assert CapabilityDescriptor.from_json(payload) == expected, payload


def test_from_json_fills_missing_required_fields_with_defaults():
    """``missing keys default`` holds for the required fields too: the transport
    serializes a descriptor frame with no ``descriptor`` key as ``{}``, and a
    connector may omit fields its contract marks required."""
    d = CapabilityDescriptor.from_json("{}")
    assert d == CapabilityDescriptor(
        contract_version=CONTRACT_VERSION,
        platform="",
        label="",
        max_message_length=4096,
        supports_draft_streaming=False,
        supports_edit=False,
        supports_threads=False,
        markdown_dialect="plain",
        len_unit="chars",
    )
    partial = CapabilityDescriptor.from_json('{"platform": "slack", "max_message_length": 0}')
    assert partial.platform == "slack"
    assert partial.max_message_length == 4096
    assert partial.len_unit == "chars"


def test_from_json_keeps_a_valid_descriptor_round_trip():
    """A well-formed descriptor is parsed exactly as before."""
    d = _telegram_descriptor(supported_ops=("send", "edit"))
    assert CapabilityDescriptor.from_json(d.to_json()) == d
