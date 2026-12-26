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
_APPROVE = r"(?:approve|confirm|authori[sz]e|agree|say(?= (?:so|go|yes|the word|[\"“`]))|give (?:me|the go|your)|tell me)"
_CONSENTED = r"(?:approved|confirmed|authori[sz]ed|agreed|decided|replied|responded|told me|given me)"
# "once you confirm, I'll ...", "if you'd like, I'll ...": the step belongs to the user. "When you reply"
# usually describes a bug, so the looser verbs need "once" / "after" / "until".
_GATED_RE = re.compile(
    r"\b(?:once|after|until|as soon as)\s+you\s+(?:decide|choose|pick|reply|respond|let me know)\b"
    rf"|\b(?:once|after|until|as soon as|when|whenever|if|unless)\s+you(?:\s+(?:explicitly\s+|separately\s+)?{_APPROVE}\b"
    rf"|(?:['’]ve| have)\s+{_CONSENTED}\b|(?:['’]d| would)\s+(?:like|prefer|rather)\b|\s+(?:want|prefer)\b)"
    r"|\b(?:once|as soon as)\s+you\s+(?:send|share|provide|upload)\b"
    rf"|\b(?:once|after|when|as soon as) i (?:have|get) your {_REPLY}|\b(?:pending|only with|with) your {_REPLY}"
    r"|\bif (?:that|this|it)(?:['’]s| is| works| sounds) (?:ok|okay|fine|good|all right|alright|for) (?:with |by |to )?you\b"
)
# "the tests that fail when you confirm the dialog" describes a bug, not a condition.
_EVENT_RE = re.compile(
    r"\b(?:that|which|what|where|how|why|whether)\b.*\b(?:happens?|fails?|crash(?:es)?|breaks?|appears?|shows?"
    r"|opens?|runs?|fires?|occurs?|changes?|loads?|renders?|is|are|gets?)\b"
)
_UI_OBJECT_RE = re.compile(r"^ (?:the|a|an) (?:[\w-]+ ){0,2}(?:dialog|popup|modal|window|menu|button|form)\b")
# "without changing anything until you approve" limits the work; it does not postpone it.
_LIMIT_RE = re.compile(r"\b(?:without|not|nothing|no|never)\b|n['’]t\b")
_LEAD_RE = re.compile(r"\b(?:will|can|let me)\b|['’]ll\b")
# Requests addressed to the user, read one sentence at a time. ``_SAY`` keeps "that will tell me whether" out.
_SAY = r"(?:^|[,;:—–-]\s*|\b(?:please|just|and|or|then|so)\s+)"
_ASK_RE = re.compile(
    r"(?<!you )\b(?:give|send)\s+(?:me\s+)?(?:a\s+|the\s+|your\s+)?(?:clear\s+|explicit\s+)?(?:go|go-ahead|green light)\b"
    rf"|{_SAY}(?:let me know|tell me)\s+(?:when|once|which|whether|what|how|if you)\b"
    rf"|{_SAY}(?:say|reply|respond)\s+(?:with\b|when\b|once\b|go\b|the word\b|[\"“'‘`*])"
    r"|\b(?:please|explicitly)\s+(?:explicitly\s+)?(?:confirm|approve|authori[sz]e|initiate|choose|pick|select|decide|reply|respond)\b"
    r"|\b(?:when|whenever|once|if)\s+you(?:['’]re| are)\s+(?:ready|happy|good to go)\b|\bready when you are\b"
    r"|^(?!(?:then |next,? |now )?(?:i\b|let me\b)).*\bwhen(?:ever)? ready\b"
    r"|\b(?:shall|should|may|can) i\b[^?]*\?|\b(?:do you want|would you like|want) me to\b[^?]*\?"
    r"|^(?:can|could) you\b[^?]*\?|\bok(?:ay)? to (?:proceed|start|continue|go)\b[^?]*\?"
    r"|^(?:(?:for now|next|now|so|then),?\s+)?(?:i['’]ll |i will |i['’]m |i am |let me )?(?:now )?"
    rf"(?:(?:wait|hold|holding|pause|pausing|waiting)(?: here)? (?:for|on|until) (?:you\b|your {_REPLY})|await(?:ing)? your {_REPLY})"
    r"|\bi (?:won['’]t|will not) (?:run|start|do|proceed|continue|begin|call|fetch|execute|go)\b.*\b(?:until|unless|before) you\b"
)
# An optional extra ("let me know if you want a write-up") leaves announced work standing.
_OPTIONAL_RE = re.compile(r"\b(?:let me know|tell me) if you\b")
# What an approval covers: "before <scope>", "won't proceed with <scope> until you ...", "once you approve, I'll <scope>".
_SCOPE_RES = (
    re.compile(r"\bbefore (?!you\b)(?:i\b)?(?P<scope>.*)"),
    re.compile(r"\bi (?:won['’]t|will not)(?P<scope>.*)\b(?:until|unless|before) you\b"),
)
_RESUME_WORDS = frozenset(
    "proceed proceeding start starting begin beginning continue continuing go going ahead run running do doing "
    "execute executing fetch fetching call calling move moving forward with it that this them anything any further "
    "the a an i i'll will then on now can".split()
)
_WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")
_RESUME_VERB_RE = re.compile(r"\b(?:run|execut|fetch|call|start|proceed|continu|begin|do)")
_QUOTED_RE = re.compile(r"“[^”\n]*”|\"[^\"\n]*\"|`[^`\n]*`|(?<!\w)‘[^’\n]*’")
_MEANWHILE_RE = re.compile(r"\b(?:meanwhile|in the meantime|while (?:you|i wait)|right now)\b")
_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?…])[\"'”’)*_`]*\s+|\n+")

# What may not follow the stall guard's lead ("next, i", "i'll now"): a wait on the user.
NOT_A_WAIT_ON_USER = (
    r"(?!(?:\s+will|['’]ll)?(?:\s+now)?\s+(?:(?:wait|hold|pause)(?: here)? (?:for|on|until) "
    rf"(?:you\b|your {_REPLY})|await your {_REPLY}|need (?:you to\b|your {_REPLY})))"
)


def _announces(sentence: str) -> bool:
    return bool(FUTURE_RE.search(sentence) and ACTION_RE.search(sentence))


def _gated(sentence: str) -> bool:
    """Whether the sentence's announced step waits for the user ("once you approve, I'll ...")."""
    gate = _GATED_RE.search(sentence)
    if not gate or not _LEAD_RE.search(sentence):
        return False
    before, after = sentence[: gate.start()], sentence[gate.end():]
    if _EVENT_RE.search(before) or _UI_OBJECT_RE.search(after):
        return False
    # "I'll check the repo now and once you approve I'll edit": the first step needs no answer.
    return not (_announces(before) and (_LIMIT_RE.search(before) or _LEAD_RE.search(after)))


def _covers_other_work(sentence: str, earlier: list[str]) -> bool:
    """Whether the wait is about a later step than the work ``earlier`` announced.

    "I'll wait for your approval before making changes" leaves "I'll inspect the project now"
    standing; "... before I proceed" and "... before running the retrieval" (when the retrieval is
    what was announced) do not.
    """
    if _OPTIONAL_RE.search(sentence):
        return True
    match = next((m for m in (rx.search(sentence) for rx in _SCOPE_RES) if m), None)
    if match:
        scope = match["scope"]
        words = set(_WORD_RE.findall(scope.replace("’", "'"))) - _RESUME_WORDS
        same = words & {w for part in earlier for w in _WORD_RE.findall(part)}
        return bool(words) and not (same and _RESUME_VERB_RE.search(scope))
    if _ASK_RE.search(sentence):
        return False
    gate = _GATED_RE.search(sentence)
    rest = (sentence[: gate.start()] + sentence[gate.end():]) if gate else sentence
    return bool(set(_WORD_RE.findall(rest.replace("’", "'"))) - _RESUME_WORDS)


def waits_on_user(text: str) -> bool:
    """Whether a reply hands the next step to the user instead of announcing its own.

    A closing question, a request to the user, or a step conditional on them ends the turn; what
    follows describes what happens after the answer. Work announced before it still counts when the
    wait only covers a later step, as does work explicitly done meanwhile. Quoted text is never the
    agent speaking.
    """
    plain = _QUOTED_RE.sub(lambda m: m[0][0] + m[0][-1], (text or "").lower())
    parts = (part.strip(" \t-*_>#") for part in _SENTENCE_BREAK_RE.split(plain))
    sentences = [part for part in parts if part]
    announced = False
    for index, sentence in enumerate(sentences):
        rest = sentences[index + 1:]
        if not rest and sentence.endswith("?"):
            return True
        if (_ASK_RE.search(sentence) or _gated(sentence)) and not (
            announced and _covers_other_work(sentence, sentences[:index])
        ):
            return not any(_LEAD_RE.search(later) and _MEANWHILE_RE.search(later) for later in rest)
        announced = announced or _announces(sentence)
    return False
