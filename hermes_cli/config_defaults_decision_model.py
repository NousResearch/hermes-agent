"""Decision-model pre-screen defaults shared by configuration loaders and the gate.

The log-only keys are documented in the configuration reference; ``enforce``, ``prompt_band`` and
``auto_pass_classes`` belong to enforcement and change nothing until ``enforce`` is true.
"""

DECISION_MODEL_DEFAULTS = {
    # Master switch: no call, no record, no notice until the block is on.
    "enabled": False,
    # Enforcement switch: with true, a model pass on an auto-pass class ends the gate with
    # an approval and a prompt_band score prompts by model.
    "enforce": False,
    # Endpoint root, e.g. "https://decision.example"; the scorer posts <base_url>/v1/systemone.
    "base_url": "",
    # The endpoint's model tag.
    "model": "",
    # Endpoint mode name, sent in the request when set to a non-empty string.
    "mode": "",
    # Environment variable the bearer token is read from at call time; missing variable = no header.
    "api_key_env": "OLLAMA_API_KEY",
    # Who may receive the bearer header: auto (public hosts only), always (any host), never (none).
    "auth": "auto",
    # Band edge: a gate score below this is the low band.
    "pass_threshold": 0.2,
    # Band edge: a gate score at or above this is the high band.
    "prompt_threshold": 0.5,
    # With true, a high-band score prompts by model under enforce.
    "prompt_band": False,
    # Pattern-class names (as shown on approval cards) a low-band score may auto-pass under
    # enforce; any other class stays on the normal gate.
    "auto_pass_classes": [],
    # One notice per scored command that runs without a prompt (carries the record id).
    "calibration_notice": False,
    # Request window in milliseconds.
    "timeout_ms": 2000,
    # A command whose every simple segment starts with one of these words skips the call.
    "read_prefixes": [],
    # One policy line per rule question, asked alongside the gate question.
    "policy": [],
    # Reserved for a later build; not implemented in this one.
    "hold_seconds": 0,
}
