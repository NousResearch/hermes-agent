"""A basic group that Telegram turned into a supergroup keeps its bot, through the REAL gateway.

The group is allowlisted by its old id only, and the writer is on no user allowlist, so an answer in
the new chat proves the old id's authorization carried over. The stand-in refuses every call that
names the old id with the Bot API's own ``migrate_to_chat_id`` body.
"""

from __future__ import annotations

import contextlib
import sqlite3

import pytest

import hermes_yaml as yaml
from tests.e2e.core.platforms import _contract as C
from tests.e2e.core.platforms._drv_telegram import TelegramDriver
from tests.e2e.core.platforms._helpers import Director, GatewayUnderTest
from tests.fakes.fake_llm_provider import FakeLLMServer, Text
from tests.fakes.platforms._standin import wait_until
from tests.fakes.platforms.telegram_moving_group import GROUP, MOVED, NEW, OLD, SUPERGROUP, MovingGroupStandin
from tests.fakes.platforms.telegram_moving_group import STRANGER as CLAIMANT

pytestmark = [
    pytest.mark.spawns_gateway_lookalike,
    pytest.mark.platforms("posix"),
]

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


class _Rig:
    """A gateway whose allowlisted group (old id only) moves, with other members' posts in the new chat."""

    def __init__(self, tmp_path, config=None, upgrade_after=0) -> None:
        self.drv = TelegramDriver()
        self.st = self.drv.standin = MovingGroupStandin(upgrade_after)
        self.director = Director()
        self.llm = FakeLLMServer(self.director)
        self.drv.start()
        self.llm.start()
        cfg = C.merge(self.drv.gateway_config(), {"platforms": {"telegram": {"extra": {
            "require_mention": False, "reactions": True, "allowed_chats": [str(OLD)],
            "group_allowed_chats": [str(OLD)]}}}})
        self.gw = GatewayUnderTest(tmp_path / "rig", llm_base_url=self.llm.base_url, config=C.merge(cfg, config or {}),
                                   env=self.drv.gateway_env(), ready=self.drv.connected)
        self.writer = int(self.drv.other_user_id)

    def __enter__(self):
        return self

    def __exit__(self, *_exc) -> None:
        self.gw.stop()
        self.llm.stop()
        self.drv.stop()

    def shown(self, chat_id, text):
        wait_until(lambda: any(text in v.text for v in self.st.visible(chat_id)), f"{text!r} in {chat_id}",
                   on_timeout=lambda: self.st.describe() + self.gw.tail())


def test_a_reply_streaming_while_the_group_moves_is_whole_and_touches_no_other_message(tmp_path) -> None:
    """The preview and the user's message stay in the old chat; both numbers are someone else's post in the new."""
    answer = "first words " + "and more words " * 12 + "last words"
    streaming = {"streaming": {"enabled": True, "edit_interval": 0.3},
                 "display": {"platforms": {"telegram": {"streaming": True}}}}
    with _Rig(tmp_path, streaming, upgrade_after=1) as rig:
        rig.director.script("long", Text(answer, delay_per_chunk=0.05))
        rig.gw.start()
        rig.st._inbound(GROUP, rig.writer, text="tell me [in:long]")
        rig.shown(NEW, "last words")
        rig.gw.wait_idle()
        assert [v.text for v in rig.st.visible(NEW) if "words" in v.text] == [answer]
        assert not rig.st.touched_posts()
        # In the moved group everything about new messages works, edits of a streaming reply included.
        rig.director.script("next", Text(answer, delay_per_chunk=0.05))
        sent = rig.st._inbound(SUPERGROUP, rig.writer, text="again [in:next]")["message"]["message_id"]
        wait_until(lambda: [v.text for v in rig.st.visible(NEW)].count(answer) == 2, "the second answer",
                   on_timeout=lambda: rig.st.describe() + rig.gw.tail())
        rig.gw.wait_idle()
        ok = [c for c in rig.st.calls if not c.faulted and str(c.params.get("chat_id")) == str(NEW)]
        assert any(c.method == "editMessageText" for c in ok)
        assert any(c.method == "setMessageReaction" and str(c.params["message_id"]) == str(sent) for c in ok)
        assert not rig.st.touched_posts()


@pytest.mark.parametrize("learned_from", ["refusal", "service message"])
def test_text_after_the_move_waits_for_media_sent_before_it(tmp_path, learned_from) -> None:
    with _Rig(tmp_path) as rig:
        st = rig.st
        rig.gw.start()
        st.files["f1"], st.file_paths["f1"], st.hold_files = b"the plan", "documents/plan.txt", True
        st._inbound(GROUP, rig.writer, caption="the plan [in:media]", document={
            "file_id": "f1", "file_unique_id": "u1", "file_name": "plan.txt", "mime_type": "text/plain", "file_size": 8})
        wait_until(lambda: st.calls_of("getFile"), "the download", on_timeout=rig.gw.tail)
        st.upgrade()
        if learned_from == "service message":
            st._inbound(GROUP, rig.writer, migrate_to_chat_id=NEW)
        else:
            assert rig.gw.run_cli("send", "--to", f"telegram:{OLD}", "meanwhile").returncode == 0
        st._inbound(SUPERGROUP, rig.writer, text="is it good? [in:text]")
        with contextlib.suppress(AssertionError):  # an overtaking text answers while the file is held
            wait_until(lambda: rig.director.requests.get("text"), "the text", timeout=4)
        st.hold_files = False
        rig.shown(NEW, "reply to text")
        assert "the plan [in:media]" in str(rig.director.requests["text"][0]["messages"])


_ASK_CODE = """
import gateway.run

def register(ctx):
    async def ask(raw_args):
        adapter = next(iter(gateway.run._gateway_runner_ref().adapters.values()))
        sent = await adapter.send_vault_code_prompt(
            raw_args.split()[0], "login.example.com", "", user_id=raw_args.split()[1],
            submit=lambda code: bool(open(__file__ + ".got", "w").write(code)), timeout_s=60)
        return f"asked {sent.success}"
    ctx.register_command("askcode", ask)
"""


@pytest.mark.parametrize("asked_in", [NEW, OLD])
def test_a_vault_code_replied_in_a_moved_group_never_reaches_the_conversation(tmp_path, asked_in) -> None:
    """Also for a prompt sent through the old id, by a turn that began before the move."""
    code = "954145"
    with _Rig(tmp_path, {"plugins": {"enabled": ["askcode"]}}) as rig:
        st, plugin = rig.st, rig.gw.hermes_home / "plugins" / "askcode"
        plugin.mkdir(parents=True)
        (plugin / "plugin.yaml").write_text("name: askcode\nversion: 1.0.0\ndescription: test\n", encoding="utf-8")
        (plugin / "__init__.py").write_text(_ASK_CODE, encoding="utf-8")
        rig.gw.start()
        st._inbound(GROUP, rig.writer, text="hello [in:hello]")
        rig.shown(OLD, "reply to hello")
        st.upgrade()
        st._inbound(GROUP, rig.writer, migrate_to_chat_id=NEW)
        command = f"/askcode {asked_in} {rig.writer}"
        st._inbound(SUPERGROUP, rig.writer, text=command, entities=[{"type": "bot_command", "offset": 0, "length": 8}])
        rig.shown(NEW, "login.example.com")
        card = next(v.message_id for v in st.visible(NEW) if "login.example.com" in v.text)
        reply = st._inbound(SUPERGROUP, rig.writer, text=code, reply_to_message={
            "message_id": int(card), "date": 1800000000, "chat": SUPERGROUP, "from": st._bot_user(), "text": "code"})
        st._inbound(SUPERGROUP, rig.writer, text="done [in:done]")
        rig.shown(NEW, "reply to done")
        assert (plugin / "__init__.py.got").read_text(encoding="utf-8") == code
        assert any(str(c.params["message_id"]) == str(reply["message"]["message_id"]) for c in st.calls_of("deleteMessage"))
        assert not [t for t, reqs in rig.director.requests.items() if code in str(reqs)]
        rig.gw.stop()
        with sqlite3.connect(rig.gw.db_path) as db:
            assert not [row for row in db.iterdump() if code in row]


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
