"""A basic group that Telegram turned into a supergroup keeps its bot, through the REAL gateway.

The group is allowlisted by its old id only, and the writer is on no user allowlist, so an answer in
the new chat proves the old id's authorization carried over. The stand-in refuses every call that
names the old id with the Bot API's own ``migrate_to_chat_id`` body.
"""

from __future__ import annotations

import pytest

import hermes_yaml as yaml
from tests.e2e.core.platforms import _contract as C
from tests.e2e.core.platforms._drv_telegram import TelegramDriver
from tests.e2e.core.platforms._helpers import Director, GatewayUnderTest
from tests.fakes.fake_llm_provider import FakeLLMServer
from tests.fakes.platforms._standin import wait_until

pytestmark = [
    pytest.mark.spawns_gateway_lookalike,
    pytest.mark.platforms("posix"),
]

OLD, NEW, CLAIMANT = -4012345678, -1002012345678, -1002099999999
GROUP = {"id": OLD, "type": "group", "title": "Team"}
SUPERGROUP = {"id": NEW, "type": "supergroup", "title": "Team"}
MOVED = {"ok": False, "error_code": 400, "parameters": {"migrate_to_chat_id": NEW},
         "description": "Bad Request: group chat was upgraded to a supergroup chat"}
CHAT_METHODS = ("sendMessage", "sendRichMessage", "sendPhoto", "sendDocument", "sendChatAction",
                "editMessageText", "setMessageReaction", "deleteMessage")


@pytest.mark.parametrize("learned_from", ["refusal", "service message"])
def test_group_upgraded_to_supergroup_keeps_replies_rights_and_conversation(tmp_path, learned_from) -> None:
    drv = TelegramDriver()
    drv.start()
    director = Director()
    llm = FakeLLMServer(director)
    llm.start()
    cfg = C.merge(drv.gateway_config(), {"platforms": {"telegram": {"extra": {
        "require_mention": False, "allowed_chats": [str(OLD)], "group_allowed_chats": [str(OLD)]}}}})
    gw = GatewayUnderTest(tmp_path / "rig", llm_base_url=llm.base_url, config=cfg,
                          env=drv.gateway_env(), ready=drv.connected)
    st, writer = drv.standin, int(drv.other_user_id)

    def refused():
        return [c.method for c in st.calls if c.faulted and str(c.params.get("chat_id")) == str(OLD)]

    def answered(chat_id, token):
        wait_until(lambda: any(f"reply to {token}" in v.text for v in st.visible(chat_id)),
                   f"the reply to {token} in {chat_id}", on_timeout=lambda: st.describe() + gw.tail())

    try:
        gw.start()
        st._inbound(GROUP, writer, text="the code word is heron [in:before]")
        answered(OLD, "before")
        # A chat naming our group as its past is only a claim: it must not inherit anything.
        claimant = {"id": CLAIMANT, "type": "supergroup", "title": "Not the team"}
        st._inbound(claimant, writer, migrate_from_chat_id=OLD)
        st._inbound(claimant, writer, text="let me in [in:claim]")

        for method in CHAT_METHODS:
            st.fail(method, MOVED, status=400, times=1000, match=lambda p: str(p.get("chat_id")) == str(OLD))
        st.chats[str(NEW)] = SUPERGROUP
        if learned_from == "service message":
            st._inbound(GROUP, writer, migrate_to_chat_id=NEW)
        else:  # a turn still running in the old chat when it was replaced
            st._inbound(GROUP, writer, text="still there? [in:moving]")
            answered(NEW, "moving")
            assert refused()
        gw.wait_idle()

        learned = len(refused())
        st._inbound(SUPERGROUP, writer, text="what was the code word? [in:after]")
        answered(NEW, "after")
        assert "heron" in str(director.requests["after"][0]["messages"])
        gw.stop()
        gw.start()
        st._inbound(SUPERGROUP, writer, text="and now? [in:restarted]")
        answered(NEW, "restarted")
        assert "heron" in str(director.requests["restarted"][0]["messages"])
        assert len(refused()) == learned, refused()
        assert not director.turns.get("claim")
    finally:
        gw.stop()
        llm.stop()
        drv.stop()


def test_settings_added_under_the_new_id_apply_to_the_same_group(tmp_path) -> None:
    """The user keeps the allowlist (old id), then configures the ids Telegram shows now."""
    drv = TelegramDriver()
    drv.start()
    director = Director()
    llm = FakeLLMServer(director)
    llm.start()
    routed_old, routed_new, topics_old, topics_new = OLD - 1, NEW - 1, OLD - 2, NEW - 2
    listed = [str(OLD), str(routed_old), str(topics_old)]
    cfg = C.merge(drv.gateway_config(), {
        "gateway": {"multiplex_profiles": True, "profile_routes": [
            {"name": "team", "platform": "telegram", "profile": "work", "chat_id": str(routed_new)}]},
        "platforms": {"telegram": {
            "channel_overrides": {str(NEW): {"model": "override-model"}},
            "extra": {"require_mention": False, "allowed_chats": listed, "group_allowed_chats": listed,
                      "free_response_topics": [f"{topics_new}:12"]}}}})
    gw = GatewayUnderTest(tmp_path / "rig", llm_base_url=llm.base_url, config=cfg,
                          env=drv.gateway_env(), ready=drv.connected)
    work = yaml.safe_load((gw.hermes_home / "config.yaml").read_text(encoding="utf-8"))
    work.pop("platforms"), work.pop("gateway")
    work["model"]["default"] = "work-model"
    profile = gw.hermes_home / "profiles" / "work"
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_text(yaml.safe_dump(work), encoding="utf-8")
    st, writer = drv.standin, int(drv.other_user_id)

    def ask(chat_id, token, **chat):
        st._inbound({**SUPERGROUP, "id": chat_id, **chat}, writer, text=f"hello [in:{token}]")

    def model_for(chat_id, token):
        wait_until(lambda: any(f"reply to {token}" in v.text for v in st.visible(chat_id)),
                   f"the reply to {token} in {chat_id}", on_timeout=lambda: st.describe() + gw.tail())
        return director.requests[token][0]["model"]

    try:
        gw.start()
        for old, new in ((OLD, NEW), (routed_old, routed_new), (topics_old, topics_new)):
            st._inbound({**GROUP, "id": old}, writer, migrate_to_chat_id=new)
        ask(CLAIMANT, "unlisted")
        ask(NEW, "override")
        ask(routed_new, "route")
        ask(topics_new, "general", is_forum=True)
        assert model_for(NEW, "override") == "override-model"
        assert model_for(routed_new, "route") == "work-model"
        assert model_for(topics_new, "general")
        assert not director.turns.get("unlisted")
    finally:
        gw.stop()
        llm.stop()
        drv.stop()


def test_standalone_send_and_upload_follow_the_group_and_remember_it(tmp_path) -> None:
    drv = TelegramDriver()
    drv.start()
    llm = FakeLLMServer()
    llm.start()
    st = drv.standin
    for method in CHAT_METHODS:
        st.fail(method, MOVED, status=400, times=1000, match=lambda p: str(p.get("chat_id")) == str(OLD))
    gw = GatewayUnderTest(tmp_path / "rig", llm_base_url=llm.base_url, config=drv.gateway_config(),
                          env=drv.gateway_env(), ready=drv.connected)
    photo = gw.home / "chart.png"
    photo.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 64)
    try:
        for message in (f"MEDIA:{photo}", "second message"):
            result = gw.run_cli("send", "--to", f"telegram:{OLD}", message)
            assert result.returncode == 0, result.stdout + result.stderr
        calls = [(c.method, int(c.params["chat_id"])) for c in st.calls_of("sendPhoto", "sendMessage", "sendRichMessage")]
        uploads = [c.params["photo"] for c in st.calls_of("sendPhoto")]
    finally:
        llm.stop()
        drv.stop()
    assert calls[:2] == [("sendPhoto", OLD), ("sendPhoto", NEW)]
    assert uploads[0] == uploads[1] and uploads[1]["size"] == 72  # the retry carries the whole file
    assert [chat for _, chat in calls[2:]] == [NEW]
