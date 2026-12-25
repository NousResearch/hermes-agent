"""Background-completion keys of ``DEFAULT_CONFIG["display"]``, kept beside ``config_defaults.py``."""

COMPLETION_NOTICE_DEFAULTS = {
    # Gateway notices when a terminal(background=true) process finishes: "concise" (one line;
    # failures append an output tail) | "all" (running updates + final raw output) | "result"
    # (final raw only) | "error" (raw only on non-zero exit) | "off".
    "background_process_notifications": "concise",
    # Seconds to hold a background-completion wake turn after a final reply in the same session (#166435); 0 = off.
    "completion_settle_seconds": 0,
    "completion_settle_cap_seconds": 120,
}
