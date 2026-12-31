"""CapabilityDescriptor — the relay handshake payload. EXPERIMENTAL.

The connector hands one to the gateway's ``RelayAdapter`` at handshake: which
platform it fronts and which capabilities to advertise to the stream consumer
(char limit, draft streaming, edit/threading, markdown dialect, length unit), so
one adapter serves every platform without per-platform branching. Schema evolution
is additive-only, gated by ``contract_version`` (apps/docs/content/en/developer-guide/relay-connector-contract.md).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

# Bump additively (never reinterpret an existing field); a breaking change
# requires updating both repos in lockstep.
CONTRACT_VERSION = 1

# Documented chunking bound (docs/relay-connector-contract.md) used whenever a
# wire value is missing, non-positive or garbage.
DEFAULT_MAX_MESSAGE_LENGTH = 4096

# Fallback values for the required fields (the ones with no dataclass default):
# a payload that is corrupt, not a JSON object, or omits them still yields a
# descriptor. The fallback names no platform and advertises no optional
# capability; the relay transport refuses a descriptor with no platform, so a
# malformed handshake fails over to a re-dial rather than becoming the session
# default (gateway/relay/ws_transport.py::_on_descriptor).
_REQUIRED_FIELD_DEFAULTS = {
    "contract_version": CONTRACT_VERSION,
    "platform": "",
    "label": "",
    "max_message_length": DEFAULT_MAX_MESSAGE_LENGTH,
    "supports_draft_streaming": False,
    "supports_edit": False,
    "supports_threads": False,
    "markdown_dialect": "plain",
    "len_unit": "chars",
}


@dataclass(frozen=True)
class CapabilityDescriptor:
    """Immutable capability profile negotiated at relay handshake (frozen: fixed for the connection)."""

    contract_version: int
    platform: str
    label: str
    max_message_length: int
    supports_draft_streaming: bool
    supports_edit: bool
    supports_threads: bool
    markdown_dialect: str
    len_unit: str  # "chars" | "utf16"
    emoji: str = "\U0001f50c"  # 🔌 (matches PlatformEntry default)
    platform_hint: str = ""
    pii_safe: bool = False
    # Optional bits default False/empty so an older connector that never sends
    # them reads as "not supported" — additive within contract_version 1
    # (from_json drops unknown keys, so newer connectors are safe against older gateways).
    # Connector can supply surrounding channel/group CONTEXT for an addressed turn.
    supports_context: bool = False
    # Platform can host a FLAT continuable cron surface (native Slack's
    # ``cron_continuable_surface: in_channel``); the scheduler fails safe to
    # thread mode when False (D6 gate).
    supports_inchannel_continuable: bool = False
    # Platform sender renders block-level formatting from raw markdown; when True
    # AND the operator enables rich_blocks/markdown_blocks, the gateway stamps
    # ``format_hints`` on outbound send/edit metadata.
    supports_block_formatting: bool = False
    # Outbound op names the connector implements for this platform. Empty = the
    # connector predates the field; callers MUST treat that as LEGACY_OPS, not
    # "nothing supported". Tuple keeps the frozen dataclass hashable.
    supported_ops: tuple = ()

    # Assumed capability set when a legacy connector sends no supported_ops.
    LEGACY_OPS = ("send", "edit", "typing", "follow_up")

    def supports_op(self, op: str) -> bool:
        """Whether the connector advertises ``op`` (legacy set when none advertised).

        A NEW op is therefore only True when explicitly advertised — capability
        can be probed without trying the op and parsing an error.
        """
        return op in (self.supported_ops or self.LEGACY_OPS)

    def to_json(self) -> str:
        """Compact, stable JSON for the handshake frame."""
        return json.dumps(asdict(self), sort_keys=True, ensure_ascii=False)

    @classmethod
    def from_json(cls, data: str) -> CapabilityDescriptor:
        """Deserialize a handshake JSON string; unknown keys ignored, missing keys default.

        Trust-boundary normalization (malformed input never breaks the handshake):
        corrupt JSON, a non-object payload, or missing required fields fall back
        to the defaults (a descriptor naming no platform and advertising no
        capability; the relay transport treats that as a failed handshake and
        re-dials); a non-positive/garbage ``max_message_length`` ("no limit", or
        hostile) maps to the documented 4096 default so the adapter can always
        chunk; ``supported_ops`` becomes a tuple of non-empty strings, or ()
        (legacy fallback) when malformed.
        """
        try:
            raw = json.loads(data)
        except (TypeError, ValueError):
            raw = None
        known = cls.__dataclass_fields__  # type: ignore[attr-defined]
        filtered = (
            {k: v for k, v in raw.items() if k in known}
            if isinstance(raw, dict)
            else {}
        )
        for name, default in _REQUIRED_FIELD_DEFAULTS.items():
            filtered.setdefault(name, default)
        if "max_message_length" in filtered:
            try:
                if int(filtered["max_message_length"]) <= 0:
                    filtered["max_message_length"] = DEFAULT_MAX_MESSAGE_LENGTH
            except (TypeError, ValueError):
                filtered["max_message_length"] = DEFAULT_MAX_MESSAGE_LENGTH
        if "supported_ops" in filtered:
            raw_ops = filtered["supported_ops"]
            filtered["supported_ops"] = (
                tuple(str(op) for op in raw_ops if isinstance(op, str) and op)
                if isinstance(raw_ops, (list, tuple))
                else ()
            )
        return cls(**filtered)
