"""A typed Discord reply to the bot's OWN voice note is the user's text, not their speech (#150824).

The replied-to message's attachments ride into the turn (#46107), so the bot's voice note decided the
reply's type: the gateway transcribed the bot's own reply audio and handed it to the model as the
user's words. REAL gateway + adapter + discord.py against the Discord stand-in; the model's recorded
request is the ground truth for what the user "said".
"""

from __future__ import annotations

import sys

import pytest

from tests.e2e.core.platforms._contract import merge
from tests.e2e.core.platforms._drv_discord import DiscordDriver
from tests.e2e.core.platforms._helpers import Director, GatewayUnderTest
from tests.fakes.fake_llm_provider import FakeLLMServer
from tests.fakes.platforms._standin import wait_until

pytestmark = [  # as test_discord_contract.py: the general suite (it has discord.py), not the OS-only jobs
    pytest.mark.spawns_gateway_lookalike,
    pytest.mark.skipif(sys.platform == "win32", reason="POSIX process-group gateway harness"),
]


def _user_text(body: dict) -> str:
    users = [m for m in body.get("messages", []) if m.get("role") == "user"]
    return Director._text(users[-1]) if users else ""


def test_typed_reply_to_the_bots_voice_note_reaches_the_model_as_text_only(tmp_path):
    drv = DiscordDriver()
    drv.start()
    director = Director()
    llm = FakeLLMServer(director)
    llm.start()
    cfg = merge(drv.gateway_config(), {"streaming": {"enabled": False}})
    gw = GatewayUnderTest(tmp_path / "rig", llm_base_url=llm.base_url, config=cfg, env=drv.gateway_env(),
                          ready=drv.connected)
    st = drv.standin
    try:
        gw.start()
        dm = st.dm_channel(drv.user_id)
        voice = st.attachment("voice-message.ogg", b"OggS" + bytes(200), "audio/ogg")
        voice.update(duration_secs=2.0, waveform="AAAA")
        bot_note = {"id": st.snowflake(), "channel_id": dm["id"], "author": st._bot_user(), "content": "",
                    "timestamp": "2026-12-12T00:00:00+00:00", "edited_timestamp": None, "tts": False,
                    "mention_everyone": False, "mention_roles": [], "mentions": [], "attachments": [voice],
                    "embeds": [], "components": [], "pinned": False, "type": 0, "flags": 8192}
        reply = st.inbound_message(dm["id"], drv.user_id, "typed answer to your note [in:r]", dispatch=False)
        reply.update(type=19, message_reference={"message_id": bot_note["id"], "channel_id": dm["id"]},
                     referenced_message=bot_note)
        st.dispatch("MESSAGE_CREATE", reply)

        wait_until(lambda: director.requests.get("r"), "the reply's model turn", timeout=90,
                   on_timeout=lambda: f"{drv.describe()}\n{gw.tail(4000)}")
        said = _user_text(director.requests["r"][0])
        assert "typed answer to your note" in said
        # The bot's audio is not the user's: no transcript, no "user sent audio/voice" note, no cached path.
        assert not any(w in said.lower() for w in ("voice", "audio", ".ogg", "transcri")), said
    finally:
        gw.stop()
        llm.stop()
        drv.stop()
