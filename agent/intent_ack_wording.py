"""Wording rules shared by the "said it would act, then stopped" re-prompts.

A re-prompt is a synthetic user row saying "Continue now", so sending one after a reply that waits
for the user hands the model an authorization the user never gave. ``waits_on_user`` only ever
WITHHOLDS a re-prompt; when a reply both announces work and hands over, a missed re-prompt costs the
user one message, while a wrong one starts work they had not agreed to.
"""

import re

# "let me know" asks the user for something; it announces nothing.
FUTURE_RE = re.compile(r"\b(i['’]ll|i will|let me(?! know\b)|i can do that|i can help with that)\b")
# Bounded on the left so "bread", "already" and "latest" are not actions; endings stay open for
# "reading" / "analyzing", minus the "ready" family.
ACTION_RE = re.compile(
    r"\b(?:re-?)?(?:look into|look at|inspect|scan|check|analyz|review|explore|read(?!y|i(?:ly|ness))|open"
    r"|run|test|fix|debug|search|find|walkthrough|report back|summarize)"
)
# Bounded on the right so "report", "projected" and "pathway" are not a workspace; "profiles" is not files.
WORKSPACE_RE = re.compile(
    r"(?:directory|current dir|cwd|repo(?:s|sitory|sitories)?|codebases?|projects?|folders?"
    r"|filesystems?|file tree|(?<!pro)files|path(?:s|names?)?)(?![a-z])"
)

_REPLY = (
    r"(?:explicit |clear |next |final )?(?:approval|permission|go-ahead|go|ok|okay|confirmation|consent"
    r"|authori[sz]ation|decision|choice|selection|answer|reply|response|input|instructions?|signal|call|word)\b"
)
_APPROVE = r"(?:approve|confirm|authori[sz]e|agree|say so|say go|say yes|give me|tell me)"
_CONSENTED = r"(?:approved|confirmed|authori[sz]ed|agreed|decided|replied|responded|told me|given me)"
# "once you confirm, I'll ...", "if you'd like, I'll ...": the step belongs to the user. "When you reply"
# usually describes a bug, so the looser verbs need "once" / "after" / "until".
_GATED_RE = re.compile(
    r"\b(?:once|after|until|as soon as)\s+you\s+(?:decide|choose|pick|reply|respond|let me know)\b"
    rf"|\b(?:once|after|until|as soon as|when|whenever|if|unless)\s+you(?:\s+(?:explicitly\s+|separately\s+)?{_APPROVE}\b"
    rf"|(?:['’]ve| have)\s+{_CONSENTED}\b|(?:['’]d| would)\s+(?:like|prefer|rather)\b|\s+(?:want|prefer)\b)"
)
# "without changing anything until you approve" limits the work; it does not postpone it.
_LIMIT_RE = re.compile(r"\b(?:without|not|nothing|no|never)\b|n['’]t\b")
_LEAD_RE = re.compile(r"\b(?:will|can|let me)\b|['’]ll\b")
# Requests addressed to the user, read one sentence at a time. ``_SAY`` keeps "that will tell me whether" out.
_SAY = r"(?:^|[,;:—–-]\s*|\b(?:please|just|and|or|then|so)\s+)"
_ASK_RE = re.compile(
    r"\b(?:give|send)\s+(?:me\s+)?(?:a\s+|the\s+|your\s+)?(?:clear\s+|explicit\s+)?(?:go|go-ahead|green light)\b"
    rf"|{_SAY}(?:let me know|tell me)\s+(?:when|once|which|whether|what|how|if you(?:['’]d| would)?\s+(?:like|want|prefer|approve|agree))\b"
    rf"|{_SAY}(?:say|reply|respond)\s+(?:with\b|when\b|once\b|go\b|[\"“'‘`*])"
    r"|\b(?:please|explicitly)\s+(?:explicitly\s+)?(?:confirm|approve|authori[sz]e|initiate|choose|pick|select|decide|reply|respond)\b"
    r"|\b(?:when|whenever|once|if)\s+you(?:['’]re| are)\s+(?:ready|happy|good to go)\b|\bready when you are\b"
    r"|^(?!(?:then |next,? |now )?(?:i\b|let me\b)).*\bwhen(?:ever)? ready\b"
    r"|\b(?:shall|should|may|can) i\b[^?]*\?|\b(?:do you want|would you like|want) me to\b[^?]*\?"
    r"|^(?:(?:for now|next|now|so|then),?\s+)?(?:i['’]ll |i will |i['’]m |i am |let me )?(?:now )?"
    rf"(?:(?:wait|hold|holding|pause|pausing|waiting)(?: here)? (?:for|on|until) (?:you\b|your {_REPLY})|await(?:ing)? your {_REPLY})"
    r"|\bi (?:won['’]t|will not) (?:run|start|do|proceed|continue|begin|call|fetch|execute|go)\b.*\b(?:until|unless|before) you\b"
)
_MEANWHILE_RE = re.compile(r"\b(?:meanwhile|in the meantime|while (?:you|i wait)|right now)\b")
_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?…])[\"'”’)*_`]*\s+|\n+")

# What may not follow the stall guard's lead ("next, i", "i'll now"): a wait on the user.
NOT_A_WAIT_ON_USER = (
    r"(?!(?:\s+will|['’]ll)?(?:\s+now)?\s+(?:(?:wait|hold|pause)(?: here)? (?:for|on|until) "
    rf"(?:you\b|your {_REPLY})|await your {_REPLY}))"
)


def _announces(sentence: str) -> bool:
    return bool(FUTURE_RE.search(sentence) and ACTION_RE.search(sentence))


def _gated(sentence: str) -> bool:
    """Whether the sentence's announced step waits for the user ("once you approve, I'll ...")."""
    gate = _GATED_RE.search(sentence)
    if not gate or not _LEAD_RE.search(sentence):
        return False
    before = sentence[: gate.start()]
    # "I'll check the repo now and once you approve I'll edit": the first step needs no answer.
    return not (_announces(before) and (_LIMIT_RE.search(before) or _LEAD_RE.search(sentence[gate.end():])))


def waits_on_user(text: str) -> bool:
    """Whether a reply hands the next step to the user instead of announcing its own.

    A request to the user ends the turn wherever it stands: what follows describes what happens
    after the answer. So does a closing question. A conditional ("once you approve, I'll ...") ends
    it only when no earlier sentence announced work that needs no answer. Work explicitly done
    meanwhile keeps the reply unfinished either way.
    """
    parts = (part.strip(" \t-*_>#`\"“”") for part in _SENTENCE_BREAK_RE.split((text or "").lower()))
    sentences = [part for part in parts if part]
    announced = False
    for index, sentence in enumerate(sentences):
        rest = sentences[index + 1:]
        if _ASK_RE.search(sentence) or (_gated(sentence) and not announced) or (not rest and sentence.endswith("?")):
            return not any(_LEAD_RE.search(later) and _MEANWHILE_RE.search(later) for later in rest)
        announced = announced or _announces(sentence)
    return False
