"""Contract tests for public human-prompt fields emitted on ``message.start`` so peer viewers
(e.g. Desktop watching an open session while Mobile sends into it) render messages and attachments
live without waiting for a full transcript reload."""

from gateway.session_display import (
    HIDDEN,
    start_user_prompt_payload,
    tui_start_user_prompt_payload,
)
from tui_gateway.contracts.events import MessageStartPayload
from agent import skill_commands
from tools import skills_tool


def test_start_user_prompt_payload_carries_text_and_attachment_refs_for_mobile_submit():
    row = {
        "request_id": "sub-mobile-1",
        "payload": {
            "text": "Look at these two error screenshots",
            "attachments_v1": {
                "media": [
                    {"path": "/tmp/hermes/err 1.png", "sha256": "a" * 64, "size": 1200},
                    {"path": "/tmp/hermes/trace.log", "sha256": "b" * 64, "size": 400},
                ],
                "media_types": ["image/png", "text/plain"],
            },
            "surface_v1": {"client": "mobile"},
        },
    }
    fields = start_user_prompt_payload(row)
    assert fields == {
        "user_submission_id": "sub-mobile-1",
        "user_text": "Look at these two error screenshots",
        "user_attachment_refs": [
            "@image:`/tmp/hermes/err 1.png`",
            "@file:/tmp/hermes/trace.log",
        ],
    }
    parsed = MessageStartPayload.model_validate(fields)
    assert parsed.user_text == "Look at these two error screenshots"
    assert parsed.user_attachment_refs == fields["user_attachment_refs"]
    assert parsed.user_submission_id == "sub-mobile-1"


def test_start_user_prompt_payload_extracts_native_platform_text_and_media_without_provenance():
    row = {
        "request_id": "sub-native-1",
        "payload": {
            "native_text_v1": {
                "event": {
                    "text": "Check this screenshot",
                    "media_types": ["image/jpeg"],
                    "source": {"user_id": "secret-user", "token": "never-expose"},
                },
                "media": [{"path": "/cache/native/shot.jpg"}],
                "provenance": {"internal": True},
            }
        },
    }
    fields = start_user_prompt_payload(row)
    assert fields == {
        "user_submission_id": "sub-native-1",
        "user_text": "Check this screenshot",
        "user_attachment_refs": ["@image:/cache/native/shot.jpg"],
    }
    assert "secret-user" not in str(fields)
    assert "never-expose" not in str(fields)


def test_start_user_prompt_payload_omits_hidden_and_automation_turns():
    assert start_user_prompt_payload({
        "request_id": "sub-hidden",
        "payload": {"text": "internal wake", "display_v1": {"kind": HIDDEN}},
    }) == {}
    assert start_user_prompt_payload({
        "request_id": "sub-auto",
        "payload": {"text": "job done", "local_automation_v1": {"identity": "k1"}},
    }) == {}
    assert start_user_prompt_payload({
        "request_id": "sub-native-auto",
        "payload": {"native_text_v1": {"event": {"text": "job done"}, "automation": {"identity": "k2"}}},
    }) == {}


def test_start_user_prompt_payload_defers_oversized_pastes():
    huge = "x" * 70_000
    fields = start_user_prompt_payload({"request_id": "sub-big", "payload": {"text": huge}})
    assert fields == {"user_submission_id": "sub-big", "user_prompt_deferred": True}


def test_tui_start_user_prompt_payload_handles_images_and_hidden_turns():
    assert tui_start_user_prompt_payload("hi", ["/tmp/a.png"], None, {"submission_id": "s1"}) == {
        "user_submission_id": "s1",
        "user_text": "hi",
        "user_attachment_refs": ["@image:/tmp/a.png"],
    }
    assert tui_start_user_prompt_payload("hidden prompt", [], "hidden", {"submission_id": "s2"}) == {}


def test_a_queue_batch_starts_with_the_words_people_sent_and_no_scaffolding():
    batched_row = {
        "goal_reply": ((3, "hello from mobile"), (4, "and one more thing")),
        "request_id": "auto-req-1",
        "batch_ids": ("adm-human-2",),
        "submission_ids": ["sub-human-2"],
        "payload": {
            "text": "[Internal notification, not user input]\njob done\n\n[User message]\nhello from mobile\n\n"
                    "[User message]\nand one more thing",
        },
    }
    fields = start_user_prompt_payload(batched_row)
    assert fields == {
        "user_submission_id": "sub-human-2",
        "user_prompt_deferred": True,
        "user_prompt_batch": True,
        "user_text": "hello from mobile\n\nand one more thing",
    }
    assert "Internal notification" not in str(fields)
    parsed = MessageStartPayload.model_validate(fields)
    assert parsed.user_prompt_batch is True


def test_start_user_prompt_payload_defers_quoted_sends_so_hydration_paints_the_quote_header():
    quoted = {
        "request_id": "sub-quote-1",
        "payload": {
            "text": "Yes, ship it",
            "display_v1": {
                "reply_to": {"author": "assistant", "excerpt": "Deploy on Friday?", "message_id": "m1"},
            },
        },
    }
    assert start_user_prompt_payload(quoted) == {
        "user_submission_id": "sub-quote-1",
        "user_prompt_deferred": True,
        "user_text": "Yes, ship it",
    }


def test_tui_start_user_prompt_payload_preserves_audio_and_video_clip_kinds():
    assert tui_start_user_prompt_payload(
        "watch these",
        ["/tmp/hermes/photo.png", "/tmp/hermes/clip.mp4", "/tmp/hermes/note.ogg"],
        None,
        {"submission_id": "s-clips"},
    ) == {
        "user_submission_id": "s-clips",
        "user_text": "watch these",
        "user_attachment_refs": [
            "@image:/tmp/hermes/photo.png",
            "@file:/tmp/hermes/clip.mp4",
            "@file:/tmp/hermes/note.ogg",
        ],
    }


def test_tui_start_user_prompt_payload_defers_quoted_sends():
    assert tui_start_user_prompt_payload(
        "Agreed",
        None,
        None,
        {
            "submission_id": "s-quote",
            "reply_to": {"author": "user", "excerpt": "Ship it?", "message_id": "m7"},
        },
    ) == {"user_submission_id": "s-quote", "user_prompt_deferred": True, "user_text": "Agreed"}


def test_start_user_prompt_payload_projects_expanded_skill_invocations(tmp_path, monkeypatch):
    skills_dir = tmp_path / "skills"
    for name, body in (
        ("github", "Full GitHub skill instructions that must never leak into the live user bubble."),
        ("work", "Detailed workflow guide. " * 4000),
    ):
        skill_dir = skills_dir / name
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: {name}\n---\n\n# {name}\n\n{body}\n"
        )
    monkeypatch.setattr(skills_tool, "SKILLS_DIR", skills_dir)
    monkeypatch.setattr(skill_commands, "_skill_commands_by_key", {})
    skill_commands.scan_skill_commands()

    bare = skill_commands.build_skill_invocation_message("/github")
    with_instruction = skill_commands.build_skill_invocation_message("/work", user_instruction="fix it")
    assert isinstance(bare, str) and isinstance(with_instruction, str)
    assert len(with_instruction) > 65_536

    assert start_user_prompt_payload({"request_id": "sub-gh", "payload": {"text": bare}}) == {
        "user_submission_id": "sub-gh",
        "user_text": "/github",
    }
    assert tui_start_user_prompt_payload(bare, None, None, {"submission_id": "sub-gh"}) == {
        "user_submission_id": "sub-gh",
        "user_text": "/github",
    }
    assert start_user_prompt_payload({"request_id": "sub-work", "payload": {"text": with_instruction}}) == {
        "user_submission_id": "sub-work",
        "user_text": "/work fix it",
    }
    assert tui_start_user_prompt_payload(with_instruction, None, None, {"submission_id": "sub-work"}) == {
        "user_submission_id": "sub-work",
        "user_text": "/work fix it",
    }


def test_start_user_prompt_payload_defers_native_messages_enriched_after_admission():
    # Match ``gateway/session_envelope._snapshot_native``'s real payload schema: top-level
    # ``text``, top-level ``native_text_v1['message_type']`` and ``native_text_v1['source']``.
    voice_row = {
        "request_id": "tg-msg-42",
        "payload": {
            "text": "",
            "native_text_v1": {
                "message_type": "voice",
                "source": {"chat_type": "dm"},
                "event": {"media_types": ["audio/ogg"]},
                "media": [{"path": "/tmp/voice_42.ogg"}],
            },
        },
    }
    reply_row = {
        "request_id": "tg-msg-43",
        "payload": {
            "text": "Yes, please",
            "native_text_v1": {
                "source": {"chat_type": "dm"},
                "event": {
                    "reply_to_message_id": "10",
                    "reply_to_text": "Can you check the deploy logs?",
                },
            },
        },
    }
    group_row = {
        "request_id": "tg-msg-44",
        "payload": {
            "text": "Deploy now",
            "native_text_v1": {
                "source": {"chat_type": "group", "user_name": "Alice"},
                "event": {},
            },
        },
    }
    assert start_user_prompt_payload(voice_row) == {
        "user_submission_id": "tg-msg-42",
        "user_prompt_deferred": True,
    }
    assert start_user_prompt_payload(reply_row) == {
        "user_submission_id": "tg-msg-43",
        "user_prompt_deferred": True,
    }
    reply = reply_row["payload"]["native_text_v1"]["event"]
    reply.update(reply_to_text=None, reply_to_context_explicit=True)
    assert start_user_prompt_payload(reply_row)["user_prompt_deferred"] is True
    reply["reply_to_context_explicit"] = False
    assert start_user_prompt_payload(reply_row)["user_text"] == "Yes, please"
    assert start_user_prompt_payload(group_row) == {
        "user_submission_id": "tg-msg-44",
        "user_prompt_deferred": True,
    }


def test_tui_run_prompt_submit_omits_start_fields_for_synthesized_turns_only(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from tui_gateway import server

    emitted: list[tuple[str, dict | None]] = []
    monkeypatch.setattr(server, "_ensure_session_db_row", lambda _s: True)
    monkeypatch.setattr(server, "_admit_prompt_turn", lambda *_a, **_kw: ([], SimpleNamespace(session_id="s1")))
    monkeypatch.setattr(server, "_session_profile_runtime_scope", lambda _s: nullcontext())
    monkeypatch.setattr(server, "_emit", lambda event, _sid, payload=None: emitted.append((event, payload)))
    monkeypatch.setattr(server, "_routing_provenance_db", lambda _s: nullcontext(None))
    monkeypatch.setattr(server, "_start_session_work", lambda *_a, **_kw: object())
    synth_session = {"session_key": "s1", "_turn_claim": server.TurnClaim()}
    server._run_prompt_submit("r-goal", "s1", synth_session, "[Continuing toward your standing goal]")
    server._run_prompt_submit("r-drain", "s1", synth_session, "queued human prompt", user_prompt=True)
    mixed_claim = server.TurnClaim()
    mixed_claim.start_text = "hello"  # the drain's human text, owned by the batch's claim
    mixed_session = {"session_key": "s1", "_turn_claim": mixed_claim}
    server._run_prompt_submit(
        "r-mixed",
        "s1",
        mixed_session,
        "[User message]\nhello\n\n[Internal notification, not user input]\njob done",
        user_prompt=True,
    )
    server._run_prompt_submit("r-human", "s1", {"session_key": "s1"}, "direct human prompt")

    start_payloads = [payload for event, payload in emitted if event == "message.start"]
    assert start_payloads == [
        None,
        {"user_text": "queued human prompt"},
        {"user_text": "hello"},
        {"user_text": "direct human prompt"},
    ]


def test_queued_hidden_prompt_forwards_display_kind_and_omits_user_text(monkeypatch):
    import threading
    from contextlib import nullcontext
    from types import SimpleNamespace
    from tui_gateway import server

    emitted: list[tuple[str, dict | None]] = []
    monkeypatch.setattr(server, "_session_turn_admission", lambda _s: nullcontext(True))
    monkeypatch.setattr(server, "_session_uses_compute_host", lambda _s: False)
    monkeypatch.setattr(server, "_ac_resolve_batch", lambda _s, b: (b, [e["text"] for e in b]))
    monkeypatch.setattr(server, "_notif_take_for_turn", lambda _sid, _s: ("bg note", lambda _ok: None))
    monkeypatch.setattr(server, "_replace_batch_user_rows", lambda *_a, **_kw: None)
    monkeypatch.setattr(server, "_replace_queued_user_row_for_turn", lambda *_a, **_kw: None)
    monkeypatch.setattr(server, "_ensure_session_db_row", lambda _s: True)
    monkeypatch.setattr(server, "_admit_prompt_turn", lambda *_a, **_kw: ([], SimpleNamespace(session_id="s1")))
    monkeypatch.setattr(server, "_session_profile_runtime_scope", lambda _s: nullcontext())
    monkeypatch.setattr(server, "_emit", lambda event, _sid, payload=None: emitted.append((event, payload)))
    monkeypatch.setattr(server, "_routing_provenance_db", lambda _s: nullcontext(None))
    monkeypatch.setattr(server, "_start_session_work", lambda *_a, **_kw: object())

    hidden_session = {
        "session_key": "s1",
        "history_lock": threading.RLock(),
        "running": False,
        "queued_prompt": {"text": "secret hidden prompt", "_queued_display_kind": "hidden"},
        "queued_prompts": [],
        "_queued_prompt_generation": 1,
    }
    visible_session = {
        "session_key": "s1",
        "history_lock": threading.RLock(),
        "running": False,
        "queued_prompt": {"text": "Go"},
        "queued_prompts": [],
        "_queued_prompt_generation": 1,
    }
    server._drain_queued_prompt("r-hid", "s1", hidden_session)
    server._drain_queued_prompt("r-vis", "s1", visible_session)

    start_payloads = [payload for event, payload in emitted if event == "message.start"]
    assert start_payloads == [None, {"user_text": "Go"}]


def test_admission_submission_matches_native_event_via_admission_id():
    from types import SimpleNamespace
    from gateway.session_display import admission_submission, submission_turn_scope

    native_event = SimpleNamespace(message_id="telegram-provider-msg-99", _admission_id="adm-1")
    other_event = SimpleNamespace(message_id="other-msg")
    with submission_turn_scope("adm-1", "req-mobile-1"):
        assert admission_submission(native_event) == {"submission_id": "req-mobile-1"}
        assert admission_submission(other_event) == {}
