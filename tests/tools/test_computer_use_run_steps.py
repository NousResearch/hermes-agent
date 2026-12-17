"""run_steps batches only existing input actions and keeps every single-action protection per step."""
from tools.computer_use import tool


def test_batch_refuses_per_step_targeting_delivery_and_blocked_input():
    refused = {
        "foreground step": [{"action": "type", "text": "x", "delivery_mode": "foreground"}],
        "other-app step": [{"action": "click", "element": 1, "app": "Terminal"}],
        "native driver shape": [{"tool": "type_text", "args": {"text": "x"}}],
        "non-input action": [{"action": "focus_app", "app": "Terminal"}],
        "unhashable action": [{"action": ["click"]}, {"action": {"a": 1}}],
        "blocked combo later": [{"action": "type", "text": "ok"}, {"action": "key", "keys": "ctrl+alt+delete"}],
        "blocked text": [{"action": "type", "text": "rm -rf /"}],
    }
    for name, steps in refused.items():
        assert tool._reject_unsafe("run_steps", {"action": "run_steps", "steps": steps}) is not None, name
    assert tool._reject_unsafe("run_steps", {"action": "run_steps", "steps": [{"action": "type", "text": "hi"},
                                                                             {"action": "key", "keys": "return"}]}) is None

