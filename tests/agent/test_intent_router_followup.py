from agent.intent_router import TIER_DEEP, classify_intent


def test_short_action_confirmations_keep_tools_available():
    for message in ("go", "ok go", "do it", "continue", "look into this", "https://example.com/item"):
        assert classify_intent(message).tier == TIER_DEEP
