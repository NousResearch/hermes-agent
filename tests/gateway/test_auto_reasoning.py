from gateway.auto_reasoning import promote_if_heavy


def test_normal_question_stays_low():
    cfg = {"enabled": True, "effort": "low"}
    resolved, reason = promote_if_heavy(cfg, "What is the weather today?")
    assert resolved == cfg
    assert reason == ""


def test_coding_request_promotes_to_high():
    resolved, reason = promote_if_heavy(
        {"enabled": True, "effort": "low"},
        "Implement the database migration and fix the Python config bug in C:\\work\\app.py.",
    )
    assert resolved["effort"] == "high"
    assert reason


def test_explicit_low_wins():
    cfg = {"enabled": True, "effort": "low"}
    resolved, reason = promote_if_heavy(cfg, "Debug the API gateway", explicit=True)
    assert resolved == cfg
    assert reason == ""
