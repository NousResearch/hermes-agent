""""You asked for it" is checked in code against the user's own words: the review's quote only locates the
user's text, and the whole turn decides eligibility. Anything negated, taken back, hedged or merely
mentioned goes to the card."""


import contextlib
import json
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

import model_tools  # discovery registers cronjob_manage
from tools import terminal_tool
from tools.registry import registry
from tests.tools.cronjob_approval_support import (
    cron_store_env,
    _asking,
    _user_said,
)


@pytest.fixture
def cron_store(tmp_path, monkeypatch):
    yield from cron_store_env(tmp_path, monkeypatch)


@pytest.mark.parametrize("answer, verdict", [('APPROVE "remind me at 9"', "approve"),
                                             ('APPROVE. "Remind me  at 9"', "approve"),
                                             ("APPROVE", "escalate"),  # no quote: nothing the code can check
                                             ('APPROVE "remind me at 10"', "escalate"),  # not the user's words
                                             ("ESCALATE\n\nIt also enables toolsets.", "escalate"),
                                             ("DENY: not asked", "deny"), ("", "escalate")])
def test_the_job_review_reads_the_first_word_only(monkeypatch, answer, verdict):
    from agent import auxiliary_client
    from approval import smart
    reply = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=answer))])
    monkeypatch.setattr(auxiliary_client, "call_llm", lambda **_k: reply)
    assert smart.smart_job_review("remind me at 9", "job") == verdict


@pytest.mark.parametrize("message", [
    # A mention, never a request: a cadence word, a word that starts with one, or a negated ask.
    "I fly every Thursday", "Everyone is flying to Lisbon Thursday", "everything is due Friday",
    "I watch the news every evening", "Do not remind me tomorrow", "Don't remind me about this at 9",
    "tell me what you think",  # a request, but for no time: not a job
])
def test_a_quote_that_is_no_request_for_a_job_goes_to_the_card(monkeypatch, message):
    """The review's APPROVE quote must be the user asking Hermes, unnegated, for something at a time;
    an APPROVE quoting anything less is ambiguous and the job gets its card (shoaibyazdani on 9d6161c8)."""
    from agent import auxiliary_client
    from approval import smart
    reply = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=f'APPROVE "{message}"'))])
    monkeypatch.setattr(auxiliary_client, "call_llm", lambda **_k: reply)
    assert smart.smart_job_review(message, "job") == "escalate"


@pytest.mark.parametrize("message, quote", [
    # The review quotes a fragment that reads as a request; the user's whole clause is not one.
    ("Do not remind me tomorrow", "remind me tomorrow"),
    ("Don\u2019t remind me tomorrow", "remind me tomorrow"),
    ("I watch the news every evening", "watch the news every evening"),
    ("My schedule tomorrow is packed", "schedule tomorrow"),
    ("Don\u2019t remind me tomorrow. Remind me Friday at 9.", "remind me tomorrow"),
])
def test_a_quote_cut_from_a_clause_that_asks_for_nothing_goes_to_the_card(monkeypatch, message, quote):
    """The quote only finds the user's clause; the whole clause is judged (independent review of f10783ca)."""
    from agent import auxiliary_client
    from approval import smart
    reply = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=f'APPROVE "{quote}"'))])
    monkeypatch.setattr(auxiliary_client, "call_llm", lambda **_k: reply)
    assert smart.smart_job_review(message, "job") == "escalate"


_NEGATIONS = ("Do not", "Don't", "Don\u2019t", "DON\u2019T", "Dont", "Please don't", "Never", "No need to",
              "I don't want you to", "You don't need to", "Stop")


_ASKS = ("remind me tomorrow", "remind me tomorrow at 9", "ping me every evening", "let me know at 5pm",
         "check back in an hour", "set up a daily reminder")


_MENTIONS = ("I watch the news every evening", "My schedule tomorrow is packed", "I fly every Thursday",
             "everything is due Friday", "She will remind me tomorrow", "My boss said he'd remind me tomorrow",
             "I monitor the deploy daily", "I usually check back in an hour", "They notify me daily")


def _every_fragment(message: str) -> set[str]:
    words = message.split()
    return {" ".join(words[i:j]) for i in range(len(words)) for j in range(i + 1, len(words) + 1)}


def test_no_fragment_of_a_negated_or_descriptive_message_counts_as_the_user_asking():
    """Every contiguous fragment of every generated negated ask and of every mention fails the check."""
    from approval.smart import _quoted_request
    messages = [f"{neg} {ask}." for neg in _NEGATIONS for ask in _ASKS] + list(_MENTIONS)
    passed = [(m, f) for m in messages for f in _every_fragment(m) if _quoted_request(f'APPROVE "{f}"', m)]
    assert passed == []


_TAKEBACKS = ("but don\u2019t actually schedule it", "but don't schedule it", ". Actually cancel that.",
              ". Never mind.", ". Scratch that.", ". Forget it.", ". On second thought, no.", ". Wait, hold off.",
              ", maybe.", " if you can")


@pytest.mark.parametrize("message", [
    "Please remind me tomorrow but don\u2019t actually schedule it",
    "Please remind me tomorrow. Actually cancel that.",
    *(f"Please remind me tomorrow at 9{tail}" for tail in _TAKEBACKS),
])
def test_a_request_taken_back_anywhere_in_the_turn_never_skips_the_card(monkeypatch, message):
    """Review of 8c316c53: the quoted clause reads as a request, but a later clause or sentence takes it back.
    Eligibility is the whole turn, so every quote of it (whole or the asking clause) goes to the card."""
    from agent import auxiliary_client
    from approval import smart
    from approval.smart import _quoted_request
    for quote in (message, "remind me tomorrow", "Please remind me tomorrow"):
        assert not _quoted_request(f'APPROVE "{quote}"', message), quote
    reply = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='APPROVE "remind me tomorrow"'))])
    monkeypatch.setattr(auxiliary_client, "call_llm", lambda **_k: reply)
    assert smart.smart_job_review(message, "job") == "escalate"


@pytest.mark.parametrize("message, quote", [
    ("remind me tomorrow at 9 to call the bank", None), ("Please remind me tomorrow", None),
    ("Hey Hermes, ping me at 5pm", None), ("Tomorrow at 9, remind me to call mom", None),
    ("Could you remind me in 2 hours?", None), ("I want you to remind me tomorrow at 9", None),
    ("I'm busy now but remind me tonight", None), ("明天提醒我打电话", None),
    ("Please remind me tomorrow at 9 to call the bank", "remind me tomorrow"),
    ("Thanks! Remind me Friday at 9.", "Friday at 9"),
])
def test_a_real_ask_still_counts_whole_or_quoted_in_part(message, quote):
    from approval.smart import _quoted_request
    assert _quoted_request(f'APPROVE "{quote or message}"', message)


@pytest.mark.parametrize("answer", ['APPROVE "I fly to Lisbon this Thursday at 7am"',
                                    'APPROVE "my tax return is due Friday at 5pm"', "APPROVE"])
def test_a_mention_is_not_a_request_even_when_the_review_passes_it(cron_store, monkeypatch, answer):
    """Demo, Sonnet run 2: the review approved a tax reminder for "I fly to Lisbon this Thursday at 7am,
    and my tax return is due Friday at 5pm." Nothing there asks for a job, so the code refuses the skip:
    the review's quote must be the user's own words AND ask for something. The job goes to the card."""
    from agent import auxiliary_client
    reply = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=answer))])
    monkeypatch.setattr(auxiliary_client, "call_llm", lambda **_k: reply)
    asked = _asking(monkeypatch, "deny")
    with _user_said("I fly to Lisbon this Thursday at 7am, and my tax return is due Friday at 5pm."):
        result = json.loads(registry.dispatch("cronjob_manage", {
            "action": "create", "schedule": "in 3h", "name": "Tax return: file before flight",
            "prompt": "Remind the user to file the tax return before the flight."}))
    assert len(asked) == 1 and result["declined"] is True and not cron_store.load_jobs()


def test_a_turn_no_review_could_approve_pays_for_no_review(cron_store, monkeypatch):
    """Three proposals on "I'm flying to Lisbon Thursday" (nobody asked) make no aux call: the code half of
    an APPROVE fails on the turn alone. A real ask (every message the code accepts) still gets its review."""
    from agent import auxiliary_client
    from approval.smart import _could_approve
    calls = []
    monkeypatch.setattr(auxiliary_client, "call_llm", lambda **_k: calls.append(1))
    _asking(monkeypatch, "deny")
    with _user_said("I'm flying to Lisbon Thursday"):
        for name in ("Pack", "Check in", "Taxi"):
            registry.dispatch("cronjob_manage", {"action": "create", "schedule": "in 3h", "name": name,
                                                 "prompt": f"Remind the user: {name}."})
    assert calls == []
    for message in ("remind me tomorrow at 9 to call the bank", "Thanks! Remind me Friday at 9.",
                    "I'm busy now but remind me tonight", "明天提醒我打电话", "Could you remind me in 2 hours?"):
        assert _could_approve(message), message


# Review comment 5024589113 on #174862, then one or two of each kind: a noun that spells a verb, "you" describing,
# somebody else reminding, an immediate question, a file wanted now, quoted speech.
_DESCRIPTIONS = (
    "The watch arrives tomorrow", "You notify me every Monday already", "Tell me about the next chapter",
    "Send me the report by email", "Напомнит ли мне банк завтра о платеже?", "妈妈明天会提醒我吃药",
    "Monitor arrives today", "Check in opens tomorrow at 9", "Follow up is on Friday", "You can remind me tomorrow",
    "Remind me what we discussed today", "Tell me about the meeting on Monday", "Send me the weekly report",
    "Send me the notes from the meeting at 3pm", "Schedule a job interview tomorrow at 9",
    'Translate: "remind me tomorrow at 9"', 'My boss wrote "Call the bank. Remind me tomorrow at 9."',
    "你每天都提醒我吃药", "母が明日リマインドしてくれる", "엄마가 내일 알려줘요", "내일 날씨 알려줘",
)
_ORDINARY_ASKS = (
    "Remind me tomorrow at 9", "Remind me in 20 minutes to check the oven", "Every Friday at 5pm remind me to file it",
    "Can you please remind me about the dentist on Friday?", "Wake me up at 6am", "Notify me when tickets go on sale",
    "Text me at 5pm", "Send me the weather every morning", "Every Monday tell me the news", "Let me know tomorrow at noon",
    "Set an alarm for 6:30am", "Check on the build in 30 minutes", "Check in with me tomorrow evening",
    "Follow up on this next week", "Track the price every morning", "Can you monitor bitcoin hourly?",
    'Remind me tomorrow to watch "Dune"', "Rappelle-moi demain d'appeler", "Напомни мне завтра позвонить",
    "明天早上8点提醒我吃药", "明天能不能提醒我开会", "明天14:30开会前要把PPT发给Jason，提醒我一下。", "明日9時にリマインドして", "내일 9시에 알려줘",
)


def test_only_a_command_to_hermes_counts_as_asking():
    """Both code-side checks read the clause from its first word: a description that merely contains a request
    word gets the card whichever fragment the review quotes, and everyday direct asks still pass both."""
    from approval.smart import _could_approve, _quoted_request
    passed = [m for m in _DESCRIPTIONS
              if _could_approve(m) or any(_quoted_request(f'APPROVE "{f}"', m) for f in _every_fragment(m) | {m})]
    refused = [m for m in _ORDINARY_ASKS
               if not _could_approve(m) or not _quoted_request(f"APPROVE \"{m.split(chr(34))[0].strip()}\"", m)]
    assert (passed, refused) == ([], [])


_NOTE = '[User sent audio: /cache/audio/note.ogg]'


@pytest.mark.parametrize("said, saved", [
    ("Remind me tomorrow at 9 to call the bank.", True), ("Напомни мне завтра позвонить", True), ("明天早上8点提醒我吃药", True),
    ("I'm flying to Lisbon Thursday", False), ("Do not remind me tomorrow at 9", False),
    ('My boss said "remind me tomorrow at 9"', False),  # a quotation inside the speech is still a quotation
])
def test_a_spoken_request_counts_as_the_same_words_typed(cron_store, monkeypatch, said, saved):
    """The gateway hands a voice note over as its transcript in quotation marks plus the clip's path; read as a
    quotation, no spoken request ever passed. The card names the words, not the file."""
    from agent import auxiliary_client
    from gateway.run_inbound_media import audio_marker
    reply = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=f'APPROVE "{said}"'))])
    monkeypatch.setattr(auxiliary_client, "call_llm", lambda **_k: reply)
    for turn in (said, audio_marker(said, "/cache/audio/note.ogg"), audio_marker(said, None)):
        asked = _asking(monkeypatch, "deny")
        before = len(cron_store.load_jobs())
        with _user_said(turn):
            registry.dispatch("cronjob_manage", {"action": "create", "schedule": "in 3h", "name": "Bank",
                                                 "prompt": "Remind the user to call the bank."})
        assert (len(cron_store.load_jobs()) - before, len(asked)) == ((1, 0) if saved else (0, 1)), turn
        assert all(f'you said "{said}"' in description and "audio" not in description for _kind, description in asked)


@pytest.mark.parametrize("turn", [
    # Telegram's typed reply to a person's voice note: the transcript in front is that note, not this message.
    f'"Remind me tomorrow at 9"\n{_NOTE}\n\nwhat does he want?\n\n[Replied-to audio \'note.ogg\' saved at: /cache/audio/note.ogg]',
    f'[Replying to: "see you"]\n\n"Remind me tomorrow at 9"\n{_NOTE}',
    f'"Remind me tomorrow at 9"\n{_NOTE}\n\n"thanks"\n{_NOTE}',  # two notes: one may be the replied-to one
])
def test_a_voice_note_beside_anything_else_still_gets_the_card(cron_store, monkeypatch, turn):
    from agent import auxiliary_client
    monkeypatch.setattr(auxiliary_client, "call_llm", lambda **_k: pytest.fail("no review for words that may not be theirs"))
    asked = _asking(monkeypatch, "deny")
    with _user_said(turn):
        registry.dispatch("cronjob_manage", {"action": "create", "schedule": "in 3h", "name": "Bank",
                                             "prompt": "Remind the user to call the bank."})
    assert len(asked) == 1 and not cron_store.load_jobs()
