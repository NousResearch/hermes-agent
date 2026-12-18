"""Decision-model pre-screen defaults shared by configuration loaders and the gate."""

DECISION_MODEL_DEFAULTS = {
    # Log-only pre-screen: score every flagged terminal command with a decision-model endpoint
    # and append one record per scored call to logs/decision_gate.jsonl. The score never approves
    # or blocks a command; the model's reason is appended to the description of the approval card
    # the pattern layer already raises. Off until enabled is true; every other key keeps the
    # default listed here.
    "enabled": False,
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
    # One notice per scored command that runs without a prompt (carries the record id).
    "calibration_notice": False,
    # Request window in milliseconds.
    "timeout_ms": 2000,
    # A command whose every simple segment starts with one of these words skips the call.
    "read_prefixes": [],
    # One policy line per rule question, asked alongside the gate question.
    "policy": [],
}
