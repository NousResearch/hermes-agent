"""Desktop hides the gateway's model-facing wrapper text on a notice row by matching
``apps/desktop/src/lib/chat-messages/notice-wrappers.json``. That file is derived from the
templates and locale catalogs the gateway builds the wrappers from; this keeps the two in step.

Regenerate after changing a wrapper template or a ``gateway.kanban.wake.review_detail`` string:
``python tests/gateway/test_desktop_notice_wrappers.py``.
"""

import json
from pathlib import Path

WRAPPERS = Path(__file__).resolve().parents[2] / "apps/desktop/src/lib/chat-messages/notice-wrappers.json"


def derived_wrappers() -> dict:
    from agent.completion_notices.rendering import hook_wake_display_text
    from agent.i18n import SUPPORTED_LANGUAGES, t
    from agent.peer_messages import PeerMessage, render
    from gateway.run_notifications import INTERNAL_NOTIFICATION_FOOTER
    from session_rules.agent_message_view import ASK_NOTE
    from session_rules.turns import HOOK_WAKE_PREFIX

    # The review_detail template's lines after the ``{reason}`` line address the model only.
    review = {line for lang in SUPPORTED_LANGUAGES
              for line in t("gateway.kanban.wake.review_detail", lang=lang, reason="").split("\n")[1:]}
    label, close = render(PeerMessage("ID", "SENDER", "BODY")).split("\nBODY\n")
    return {
        "agentMessageAskNote": ASK_NOTE,
        "agentMessageClose": close,
        "agentMessagePrefix": label.partition("SENDER")[0],
        "footer": INTERNAL_NOTIFICATION_FOOTER,
        "hookWakePrefix": HOOK_WAKE_PREFIX,
        "hookWakeTitle": hook_wake_display_text({}),
        "kanbanReviewInstructions": sorted(review),
    }


def test_desktop_notice_wrappers_match_the_gateway_templates():
    assert json.loads(WRAPPERS.read_text(encoding="utf-8-sig")) == derived_wrappers(), (
        "notice-wrappers.json is stale: run python tests/gateway/test_desktop_notice_wrappers.py")


if __name__ == "__main__":
    WRAPPERS.write_text(json.dumps(derived_wrappers(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
