"""CapabilityDescriptor — the relay handshake payload. EXPERIMENTAL.

The connector hands one to the gateway's ``RelayAdapter`` at handshake: which
platform it fronts and which capabilities to advertise to the stream consumer
(char limit, draft streaming, edit/threading, markdown dialect, length unit), so
one adapter serves every platform without per-platform branching. Schema evolution
is additive-only, gated by ``contract_version`` (apps/docs/content/en/developer-guide/relay-connector-contract.md).
"""

from __future__ import annotations

import json
from dataclasses import MISSING, Field, asdict, dataclass, fields as dataclass_fields
from typing import Any

# Bump additively (never reinterpret an existing field); a breaking change
# requires updating both repos in lockstep.
CONTRACT_VERSION = 1

# Documented chunk size when a connector sends no usable length ("no limit", or
# hostile): the adapter must always be able to chunk.
_DEFAULT_LENGTH = 4096

# Safe placeholder for each REQUIRED field: a frame that omits one, or sends the
# wrong type, takes this so one bad frame degrades the advertised capabilities
# instead of failing the handshake. Optional fields use their own dataclass
# default (see _placeholder), so adding one needs no change here.
_REQUIRED_DEFAULTS: dict[str, Any] = {
    "contract_version": CONTRACT_VERSION,
    "platform": "",
    "label": "",
    "max_message_length": _DEFAULT_LENGTH,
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
        an unparseable frame or a non-object payload (``null``, ``[]``, ``3``) reads
        as all placeholders; a non-positive/garbage ``max_message_length`` ("no
        limit", or hostile) maps to the documented 4096 default so the adapter can
        always chunk; ``supported_ops`` becomes a tuple of non-empty strings, or ()
        (legacy fallback) when malformed; every other field that is missing or of
        the wrong type takes its placeholder, so a hostile frame cannot raise here.
        """
        raw = _claimed(data)
        if "max_message_length" in raw:
            raw["max_message_length"] = _positive_length(raw["max_message_length"])
        if "supported_ops" in raw:
            raw_ops = raw["supported_ops"]
            raw["supported_ops"] = (
                tuple(str(op) for op in raw_ops if isinstance(op, str) and op)
                if isinstance(raw_ops, (list, tuple))
                else ()
            )
        values: dict[str, Any] = {}
        for spec in dataclass_fields(cls):
            placeholder = _placeholder(spec)
            value = raw.get(spec.name, placeholder)
            values[spec.name] = value if _is_type(value, type(placeholder)) else placeholder
        return cls(**values)


def _claimed(data: str) -> dict[str, Any]:
    """The frame's payload; {} when it is not a JSON object at all."""
    try:
        raw = json.loads(data)
    except (TypeError, ValueError, RecursionError):
        # ValueError covers a 4300+ digit int (and JSONDecodeError); RecursionError
        # a pathologically nested payload. Neither may break the handshake.
        return {}
    return raw if isinstance(raw, dict) else {}


def _placeholder(spec: Field[Any]) -> Any:
    """The safe placeholder for one descriptor field.

    An optional field keeps its dataclass default, so a new one is honored here
    with no change; every required field has an entry in ``_REQUIRED_DEFAULTS``.
    """
    if spec.default is not MISSING:
        return spec.default
    if spec.default_factory is not MISSING:
        return spec.default_factory()
    return _REQUIRED_DEFAULTS[spec.name]


def _positive_length(value: Any) -> int:
    """``value`` as a positive char count; "no limit" (<=0) or garbage is the default."""
    if isinstance(value, bool):
        return _DEFAULT_LENGTH
    try:
        length = int(value)
    except (TypeError, ValueError, OverflowError):
        # OverflowError: JSON accepts 1e309/Infinity, whose int() has no bound.
        return _DEFAULT_LENGTH
    return length if length > 0 else _DEFAULT_LENGTH


def _is_type(value: Any, kind: type) -> bool:
    """``value`` is ``kind`` — a bool is not an int (True is not length 1)."""
    return isinstance(value, kind) and not (kind is int and isinstance(value, bool))
