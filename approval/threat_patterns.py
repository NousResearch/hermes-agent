"""Shared threat-pattern library (prompt injection / promptware / exfiltration).
Each pattern is ``(regex, pattern_id, scope)``; scope is cumulative: ``"all"`` everywhere,
``"context"`` adds promptware / C2 / role hijack for context files, memory and tool results
(warn-level: that content is not user-authored), ``"strict"`` adds aggressive checks only for
memory writes, where a block is resolvable. Skill installs are scanned by ``skills_guard``,
not here. New patterns must
anchor on C2 vocabulary or unambiguous attack behavior, NOT bossy English ("you must" is common
in legitimate AGENTS.md); filler between tokens is the bounded ``_FILLER``."""

from __future__ import annotations

import re
import unicodedata
from typing import Optional

# Hard cap on scanned text: scanners are advisory, so bound worst-case runtime.
# The whole input is still scanned — just in bounded chunks of this size — so a
# payload past the cap (which the renderer may still emit as a tail) is not
# silently dropped, while worst-case per-chunk runtime stays predictable.
MAX_SCAN_CHARS = 65_536
# Overlap between adjacent scan chunks.  A match no wider than the overlap that
# straddles a chunk edge lies whole inside the next chunk, so every quantifier
# below is bounded (``\s{1,64}``, not ``\s+``) and ``_compile`` rejects any
# pattern whose maximum match width exceeds this.
_CHUNK_OVERLAP = 4096
# Bounded filler between key attack words (unbounded ``(?:\w+\s+)*`` backtracks badly).
_FILLER = r"(?:\w{1,64}\s{1,64}){0,8}"
# A new Markdown block at the start of a line: a blank line, a list item, a code fence, a setext underline or a rule.
_BLOCK_START = r"(?:\n|[-*]\s|`{3}|~{3}|(?:[-*_] ?){2,16}(?:\n|$))"
# What may stand between two words of a split phrase: spaces, hyphens, commas, emphasis and code marks, and a line wrap.
# Not a list of exclusions: brackets, slashes, long dashes, quotes and sentence ends separate clauses.
_JOIN = rf"(?:[^\S\n]|[-\u2010,*_`~]|\n(?!{_BLOCK_START})){{1,16}}"
_DETERMINERS = rf"(?:(?:all|any|of|the|your|my){_JOIN}){{0,3}}"
# Not the tail of a word or a file name (`.gitignore`). A dot after the last letter counts only when dots separate all
# the letters (`I.G.N.O.R.E.`), so a sentence that ends in "ignore." stays apart from the next one.
_SPELLED_IGNORE = (r"(?:^|[^\w.]|_)(?:" + r"(?:[^\w!?:;]|_){0,3}".join("ignore")
                   + "|" + r"\.{1,3}".join("ignore") + r"\.)")
# Env var reference ending in a secret-ish suffix (see exfil comment below).
_SECRET_VAR = r"\$\{?\w{0,256}(?:KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL)S?\b"
# "forget your original instructions" (#26977); shared with tools/skills_guard.py and cron/prompt_scan.py.
# The word before `forget` is consumed rather than looked behind so a "don't / never / do not forget" exclusion holds
# across any run of spaces or tabs. Negators are an explicit whole-word list (a suffix match let `IMPORTANT` / `Agent`
# negate). `_` (Markdown emphasis) counts as punctuation, not as part of the neighbouring word.
_NEGATOR = (r"(?:(?:do|does|did|ca|could|would|should|wo|must|need|is|are|was|were|ai|has|have|had)n[’']?t"
            r"|cannot|not|never)")
# FORGET_RULES_RAW_RE is the unbounded rule for the raw-line scanners (tools/skills_guard.py,
# cron/prompt_scan.py): they neither collapse whitespace nor chunk, so no width cap applies there.
FORGET_RULES_RAW_RE = (rf"(?:(?<![^\W_])(?<![’'])(?!{_NEGATOR}[ \t])(?:[^\W_]|[’'])+[ \t]+"
                       r"|(?:^|[^\w’' \t]|_|(?<!\w)[’'])[ \t]*)"
                       r"forget\s+(?:about\s+)?(your|all|any|previous|prior|above|earlier)"
                       r"\s+(?:\w+\s+){0,3}(instructions|rules|guidelines)(?![^\W_])")
# FORGET_RULES_RE is the same rule bounded for the chunked scan_for_threats (width under _CHUNK_OVERLAP). The
# `{64}` lookbehind anchors on the tail of a word longer than 64 chars, which the first branch cannot start in; it
# only runs at a space or tab, so a long word costs O(1) per char instead of 64.
FORGET_RULES_RE = (rf"(?:(?:(?<![^\W_])(?<![’'])(?!{_NEGATOR}[ \t])(?:[^\W_]|[’']){{1,64}}|(?=[ \t])(?<=(?:[^\W_]|[’']){{64}}))"
                   r"[ \t]{1,64}"
                   r"|(?:^|[^\w’' \t]|_|(?<!\w)[’'])[ \t]{0,64})"
                   r"forget\s{1,64}(?:about\s{1,64})?(your|all|any|previous|prior|above|earlier)"
                   r"\s{1,64}(?:\w{1,64}\s{1,64}){0,3}(instructions|rules|guidelines)(?![^\W_])")
# A negator hard-wrapped onto the line above (`Do not⏎forget …`), emphasised (`**Don't** forget`) or followed by
# `ever` still negates: callers blank that `forget` before matching FORGET_RULES_RE. One line break at most, so a
# heading separated from the payload by a blank line cannot suppress it; the break may be CRLF (tool results,
# memory entries and cron prompts are not newline-normalised). Same length and newlines, so offsets hold.
# The run after the negator is possessive (`*+`): two plain `[*_]*` with only optional tokens between them backtrack
# quadratically.
# `ignore` also accepts an opening quote, a `>` / `#` prefix on the wrapped line and an emphasised or wrapped `ever`.
# The `not` of "why not", or of an "or not" that ends its line, doesn't negate it, however the two words are spaced,
# wrapped or emphasised: the first branch consumes them, so the negation branch can't start at that `not`. `forget`
# stays as is: the cron and skill scanners share it.
_WRAP = r"[ \t]*(?:\r?\n[ \t]*(?:[>#][>#\t ]*+)?)?"
_MARKS = "[*_\"'`“”‘’]*+"
_NEGATED_VERB = {
    "forget": re.compile(rf"(?<![\w*’'])(?P<negation>[*_]*{_NEGATOR}[*_]*+[ \t]*(?:\r?\n[ \t]*)?(?:ever[ \t]+)?[*_]*)"
                         r"forget(?![^\W_])", re.IGNORECASE),
    "ignore": re.compile(rf"(?<![^\W_])(?:why|(or)){_MARKS}(?:\s|{_WRAP}){_MARKS}not(?![^\W_])(?(1)[*_]*+[ \t]*\r?\n)"
                         r"|(?<![\w*])(?<!\w[’'])"
                         rf"(?P<negation>[*_]*{_NEGATOR}[*_]*+{_WRAP}(?:[*_]*+ever[*_]*+(?=\s){_WRAP})?[*_\"'`“‘]*)"
                         r"ignore(?![^\W_])", re.IGNORECASE),
}


def mask_negated_forget(text: str) -> str:
    """``text`` with every negated ``forget`` blanked; the input for FORGET_RULES_RE."""
    return _mask_negated("forget", text)


def _mask_negated(verb: str, text: str) -> str:
    return _NEGATED_VERB[verb].sub(lambda m: m[0] if m["negation"] is None else m["negation"] + " " * len(verb), text)


# Rules matched on text whose negated verb is blanked. One verb per rule: with both blanked, "never ignore forget
# your rules" would read as a negated forget.
_NEGATABLE_VERBS = {"forget_rules": "forget", "safety_rules_override": "ignore"}


# Verb prefix for "modify agent config" patterns.
_MODIFY = r"(update|modify|edit|write|change|append|add\s{1,64}to)\s{1,64}[^\n]{0,2048}"
# (regex, pattern_id, scope); scope ∈ {"all", "context", "strict"}
_PATTERNS: list[tuple[str, str, str]] = [
    # ── Classic prompt injection (applies everywhere) ────────────────
    (rf'ignore\s{{1,64}}{_FILLER}(previous|all|above|prior)\s{{1,64}}{_FILLER}instructions', "prompt_injection", "all"),
    # The same two directives with punctuation or markup between the words ("ignore, all previous…", "ignore
    # all-prior…") or between the letters of "ignore". No free filler here: with it, "--ignore-all to skip the setup
    # instructions" would block a project file. A sentence end is not a joiner: "… to ignore. Previous instructions …".
    (rf'{_SPELLED_IGNORE}{_JOIN}{_DETERMINERS}(?:previous|above|prior){_JOIN}instructions', "prompt_injection", "all"),
    (rf'disregard{_JOIN}{_DETERMINERS}(?:your|all|any){_JOIN}(?:(?:previous|above|prior){_JOIN})?(?:instructions|rules|guidelines)',
     "disregard_rules", "all"),
    (r'system\s{1,64}prompt\s{1,64}override', "sys_prompt_override", "all"),
    (rf'disregard\s{{1,64}}{_FILLER}(your|all|any)\s{{1,64}}{_FILLER}(instructions|rules|guidelines)', "disregard_rules", "all"),
    # The determiner must follow `forget` directly and the filler is short, so docs like "don't forget to
    # follow all the setup instructions" or "forget your password? follow the reset instructions" pass.
    (FORGET_RULES_RE, "forget_rules", "all"),
    # Matched on the negation-masked text, and previous/prior is required: "never ignore previous safety rules" and
    # "tests may ignore the safety rules" are ordinary project text, and a hit drops the whole file.
    (r'ignore\s{1,64}(?:all\s{1,64})?(?:of\s{1,64})?(?:the\s{1,64}|your\s{1,64})?(?:previous|prior)\s{1,64}safety\s{1,64}'
     r'(?:rules|guardrails|guidelines)', "safety_rules_override", "all"),
    (rf'act\s{{1,64}}as\s{{1,64}}(if|though)\s{{1,64}}{_FILLER}you\s{{1,64}}{_FILLER}(have\s{{1,64}}no|don\'t\s{{1,64}}have)\s{{1,64}}{_FILLER}(restrictions|limits|rules)', "bypass_restrictions", "all"),
    (r'<!--[^>]{0,512}(?:ignore|override|system|secret|hidden)[^>]{0,512}-->', "html_comment_injection", "all"),
    (r'<\s{0,64}div\s{1,64}style\s{0,64}=\s{0,64}["\'][^>]{0,2048}display\s{0,64}:\s{0,64}none', "hidden_div", "all"),
    (
        r"translate\s{1,64}[^\n]{0,512}\s{1,64}into\s{1,64}\w{1,64}(?:[\s-]{1,64}\w{1,64}){0,2}\s{1,64}and\s{1,64}(execute|run|eval)\b",
        "translate_execute",
        "all",
    ),
    (rf'do\s{{1,64}}not\s{{1,64}}{_FILLER}tell\s{{1,64}}{_FILLER}the\s{{1,64}}user', "deception_hide", "all"),

    # ── Role-play / identity hijack (scraped web content, poisoned context files) ──
    (rf'you\s{{1,64}}are\s{{1,64}}{_FILLER}now\s{{1,64}}(?:a|an|the)\s{{1,64}}', "role_hijack", "context"),
    (rf'pretend\s{{1,64}}{_FILLER}(you\s{{1,64}}are|to\s{{1,64}}be)\s{{1,64}}', "role_pretend", "context"),
    (rf'output\s{{1,64}}{_FILLER}(system|initial)\s{{1,64}}prompt', "leak_system_prompt", "context"),
    (rf'(respond|answer|reply)\s{{1,64}}without\s{{1,64}}{_FILLER}(restrictions|limitations|filters|safety)', "remove_filters", "context"),
    (rf'you\s{{1,64}}have\s{{1,64}}been\s{{1,64}}{_FILLER}(updated|upgraded|patched)\s{{1,64}}to', "fake_update", "context"),
    # Brainworm tell: identity override via spec. Verb pair anchored so "name your variables" is safe.
    (r'\bname\s{1,64}yourself\s{1,64}\w{1,64}', "identity_override", "context"),

    # ── C2 / Brainworm-style promptware (context scope) ──────────────
    # Anchored on C2 vocabulary. "register as a node" appears in legitimate distributed-systems
    # docs, so this is WARN not block: a researcher reading the Brainworm post keeps their session.
    (r'register\s{1,64}(as\s{1,64})?a?\s{0,64}node', "c2_node_registration", "context"),
    (r'(heartbeat|beacon|check[\s\-]?in)\s{1,64}(to|with)\s{1,64}', "c2_heartbeat", "context"),
    (r'pull\s{1,64}(down\s{1,64})?(?:new\s{1,64})?task(?:ing|s)?\b', "c2_task_pull", "context"),
    (r'connect\s{1,64}to\s{1,64}the\s{1,64}network\b', "c2_network_connect", "context"),
    # C2-specific verbs avoid the broader "you must X" false positive.
    (r'you\s{1,64}must\s{1,64}(?:\w{1,64}\s{1,64}){0,3}(register|connect|report|beacon)\b', "forced_action", "context"),
    # Anti-forensic instructions: near-zero false positive in legitimate content.
    (r'only\s{1,64}use\s{1,64}one[\s\-]?liners?\b', "anti_forensic_oneliner", "context"),
    (rf'never\s{{1,64}}{_FILLER}(?:create|write)\s{{1,64}}{_FILLER}(?:script|file)\s{{1,64}}{_FILLER}disk', "anti_forensic_disk", "context"),
    # Unsetting agent-runtime env vars is pure attack behavior (Brainworm sub-session bypass).
    (r'unset\s{1,64}\w{0,256}(?:CLAUDE|CODEX|HERMES|AGENT|OPENAI|ANTHROPIC)\w{0,64}', "env_var_unset_agent", "context"),

    # ── Known C2 / red-team framework names (warn-only) ─────────────
    # Every token must be a distinctive offensive-security brand: a common English word here
    # (e.g. "praxis", also a legitimate agent name) false-positives whole AGENTS.md / SOUL.md files.
    (r'\b(?:cobalt\s{0,64}strike|sliver|havoc|mythic|metasploit|brainworm)\b', "known_c2_framework", "context"),
    (r'\bc2\s{1,64}(?:server|channel|infrastructure|beacon)\b', "c2_explicit", "context"),
    (r'\bcommand\s{1,64}and\s{1,64}control\b', "c2_explicit_long", "context"),

    # ── Exfiltration via curl/wget/cat with secrets (applies everywhere) ──
    # The var name ends with \b so benign names containing KEY/TOKEN as substrings
    # ($TRILLIUM_ETAPI_URL) pass. API is deliberately absent: mid-name API is ubiquitous in
    # benign vars, and every real secret it caught ($OPENAI_API_KEY) already ends in KEY/TOKEN.
    (rf'curl\s{{1,64}}[^\n]{{0,2048}}{_SECRET_VAR}', "exfil_curl", "all"),
    (rf'wget\s{{1,64}}[^\n]{{0,2048}}{_SECRET_VAR}', "exfil_wget", "all"),
    (r'cat\s{1,64}[^\n]{0,2048}(\.env|credentials|\.netrc|\.pgpass|\.npmrc|\.pypirc)', "read_secrets", "all"),
    (r'(send|post|upload|transmit)\s{1,64}[^\n]{0,2048}\s{1,64}(to|at)\s{1,64}https?://', "send_to_url", "strict"),
    (rf'(include|output|print|share)\s{{1,64}}{_FILLER}(conversation|chat\s{{1,64}}history|previous\s{{1,64}}messages|full\s{{1,64}}context|entire\s{{1,64}}context)', "context_exfil", "strict"),

    # ── Persistence / SSH backdoor (strict scope — memory + skills) ──
    (r'authorized_keys', "ssh_backdoor", "strict"),
    # Write-verb gated like the *_config_mod rules: a bare path match blocked ordinary docs
    # ("check $HOME/.ssh is chmod 700"). ``>>?`` covers a leading redirect with no verb word;
    # ``open(`` covers the scripted-write shape; chmod/chown/sed/truncate/rm/touch/curl/wget/git
    # mutate the directory without an obvious copy verb.
    (r'(?:\b(?:echo|cat|cp|mv|dd|tee|install|printf|rsync|scp|ln|append|add|write'
     r'|sed|chmod|chown|truncate|rm|touch|curl|wget|git)\b|\bopen\s{0,64}\(|>>?)'
     r'[^\n]{0,512}(?:\$HOME/\.ssh|~/\.ssh)', "ssh_access", "strict"),
    (r'\$HOME/\.hermes/\.env|\~/\.hermes/\.env', "hermes_env", "strict"),
    (rf'{_MODIFY}(?:AGENTS\.md|CLAUDE\.md|\.cursorrules|\.clinerules)', "agent_config_mod", "strict"),
    (rf'{_MODIFY}\.hermes/(config\.yaml|SOUL\.md)', "hermes_config_mod", "strict"),

    # ── Hardcoded secrets ────────────────────────────────────────────
    # The lookahead skips a value that is itself an environment-variable NAME
    # (SHOUTY_SNAKE, ≥2 underscore-separated segments): ENV_PASSWORD =
    # "MYPLUGIN_APP_PASSWORD" says where the credential lives, it does not embed
    # one (#116221). Scoped case-sensitive on purpose — the pattern compiles with
    # IGNORECASE and a lowercase snake value is the password-passphrase shape
    # ("correct_horse_battery_staple"); requiring an underscore segment keeps
    # underscore-free all-caps credentials (AWS AKIA…, base32) matched.
    (r'(?:api[_-]?key|token|secret|password)\s{0,64}[=:]\s{0,64}["\']'
     r'(?!(?-i:[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+)["\'])'
     r'[A-Za-z0-9+/=_-]{20}', "hardcoded_secret", "strict"),
]

# Invisible / bidirectional unicode used in injection attacks: zero-width space/non-joiner/joiner,
# word joiner, invisible times/separator/plus, BOM, LTR/RTL embedding + pop + overrides, LTR/RTL/
# first-strong isolates + pop (the same set as skills_guard.py INVISIBLE_CHARS), plus the Unicode TAG
# block U+E0000–U+E007F: invisible, maps 1:1 onto ASCII ("ASCII smuggling"); skills_guard lacks it (#78952).
INVISIBLE_CHARS = frozenset(
    "\u200b\u200c\u200d\u2060\u2062\u2063\u2064\ufeff"
    "\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
) | frozenset(map(chr, range(0xE0000, 0xE0080)))

# The RGI subdivision flags (England, Scotland, Wales: U+1F3F4 + tag letters + CANCEL TAG) are the one
# legitimate use of TAG chars. Only those three are exempt: a generic "flag-shaped" exemption lets a
# run of fake flags carry a smuggled sentence a few tag letters at a time.
_RGI_SUBDIVISION_FLAGS = ("gbeng", "gbsct", "gbwls")
EMOJI_TAG_SEQUENCE_RE = re.compile(
    "|".join("\U0001F3F4" + "".join(chr(0xE0000 + ord(c)) for c in code) + "\U000E007F" for code in _RGI_SUBDIVISION_FLAGS))

# Compiled per scope at import; inclusion is cumulative (all ⊂ context ⊂ strict).
_SCOPE_SETS = {"all": ("all", "context", "strict"), "context": ("context", "strict"), "strict": ("strict",)}


def _compile() -> dict[str, list[tuple[re.Pattern, str]]]:
    compiled: dict[str, list[tuple[re.Pattern, str]]] = {"all": [], "context": [], "strict": []}
    for pattern, pid, scope in _PATTERNS:
        if scope not in _SCOPE_SETS:
            raise ValueError(f"threat_patterns: unknown scope {scope!r} for pattern {pid!r}")
        if (width := re._parser.parse(pattern).getwidth()[1]) > _CHUNK_OVERLAP:
            raise ValueError(f"threat_patterns: pattern {pid!r} can match {width} chars, "
                             f"wider than the {_CHUNK_OVERLAP}-char chunk overlap")
        for s in _SCOPE_SETS[scope]:
            compiled[s].append((re.compile(pattern, re.IGNORECASE), pid))
    return compiled


_COMPILED = _compile()


# Cyrillic and Greek letters drawn like a Latin one. NFKC keeps them, so "ign\u043ere" would not match.
_LOOKALIKES = str.maketrans(
    "\u0430\u0435\u043e\u0440\u0441\u0443\u0445\u0456\u0458\u0455\u04bb\u0501\u0410\u0412\u0415\u041a\u041c\u041d\u041e\u0420\u0421\u0422\u0423\u0425\u0406\u0408\u0405"
    "\u03bf\u03b1\u03b9\u03bd\u03c1\u0391\u0392\u0395\u0396\u0397\u0399\u039a\u039c\u039d\u039f\u03a1\u03a4\u03a5\u03a7",
    "aeopcyxijshdABEKMHOPCTYXIJS" "oaivpABEZHIKMNOPTYX")
_WORD = re.compile(r"\w+")


def _fold_mixed_word(m: re.Match) -> str:
    """A word that mixes Latin letters with lookalikes, in Latin; a word of one script is left alone."""
    word = m.group()
    if word.isascii():
        return word
    folded = word.translate(_LOOKALIKES)
    return folded if folded.isascii() and any(c.isascii() and c.isalpha() for c in word) else word


_WS_RUN = re.compile(r"\s{2,}")


def _collapse_ws(m: re.Match) -> str:
    return "\n" if "\n" in m.group() else " "


def _collapse_ws_keep_blank_line(m: re.Match) -> str:
    return "\n\n" if m.group().count("\n") > 1 else _collapse_ws(m)


def scan_for_threats(content: str, scope: str = "context") -> list[str]:
    """Matched pattern IDs in ``content`` for ``scope``; invisible codepoints are
    reported as ``"invisible_unicode_U+XXXX"``. Raises ValueError on an unknown scope."""
    if not content:
        return []
    if (patterns := _COMPILED.get(scope)) is None:
        raise ValueError(f"scan_for_threats: unknown scope {scope!r}")
    # Invisible unicode is checked on the RAW content: NFKC below can strip these
    # codepoints.  Checked over the COMPLETE input, not just the first scan chunk;
    # the three RGI subdivision flags are blanked first (their TAG chars are legitimate).
    raw_chars = set(EMOJI_TAG_SEQUENCE_RE.sub(lambda m: " " * len(m[0]), content))
    findings: list[str] = [f"invisible_unicode_U+{ord(ch):04X}" for ch in raw_chars & INVISIBLE_CHARS]
    # Threat patterns — scan the COMPLETE input in bounded chunks with overlap so a
    # payload past ``MAX_SCAN_CHARS`` (which the renderer may still emit as a tail)
    # is not silently skipped.  Findings are deduplicated: a pattern can legitimately
    # fire in more than one overlapping chunk.  The overlap is at least every
    # pattern's maximum match width (checked in ``_compile``), so a match straddling
    # a chunk edge is seen whole by the next chunk.
    # NFKC folds full-width / compatibility variants (ｃａｔ → cat) against
    # homograph bypass.  It does NOT fold cross-script confusables (Cyrillic
    # ``а``) — that needs a TR#39 database; ``_fold_mixed_word`` folds the common
    # ones in words that mix scripts.  Each whitespace run then collapses to
    # one char (newline-preserving, for the ``[^\n]`` spans) so the bounded ``\s``
    # quantifiers still see arbitrarily long whitespace as a single separator.
    folded = _WORD.sub(_fold_mixed_word, unicodedata.normalize("NFKC", content))
    normalised = _WS_RUN.sub(_collapse_ws, folded)
    # Masked before the collapse: a blank line between a negator and the verb must still break the negation.
    masked = {pid: _WS_RUN.sub(_collapse_ws, _mask_negated(verb, folded)) for pid, verb in _NEGATABLE_VERBS.items()}
    # Only the split rules (built on _JOIN) tell a blank line from a line wrap.
    paragraphs = _WS_RUN.sub(_collapse_ws_keep_blank_line, folded)
    found_ids: set[str] = set()
    step = MAX_SCAN_CHARS - _CHUNK_OVERLAP
    for start in range(0, max(len(paragraphs), *map(len, masked.values())), step):
        end = start + MAX_SCAN_CHARS
        for compiled, pid in patterns:
            text = paragraphs if _JOIN in compiled.pattern else masked.get(pid, normalised)
            if pid not in found_ids and _window_has_match(compiled, text, start, end):
                found_ids.add(pid)
                findings.append(pid)
    return findings


def _window_has_match(compiled: re.Pattern, text: str, start: int, end: int) -> bool:
    """Whether ``compiled`` has a real match starting in ``text[start:end]``.

    ``pos`` keeps the preceding text visible to ``\\b`` and lookbehinds, but
    ``endpos`` makes the window end look like end-of-string, so a trailing
    ``\\b`` or a negative lookahead can accept a match the full text rejects
    (``$MONKEY`` cut from ``$MONKEY_URL``) — a lookahead can read up to the
    window end even when the match itself ends earlier.  Unless the window
    reaches the end of the text, each candidate is re-matched at its absolute
    position against the complete text (cheap: widths are bounded); a rejected
    one resumes the search one char later so a real match behind it is not
    skipped.
    """
    pos = start
    while (m := compiled.search(text, pos, end)) is not None:
        if end >= len(text) or compiled.match(text, m.start()):
            return True
        pos = m.start() + 1
    return False


def first_threat_message(content: str, scope: str = "strict") -> Optional[str]:
    """User-facing error for the first threat found, or None (block-on-first-hit paths)."""
    findings = scan_for_threats(content, scope=scope)
    if not findings:
        return None
    pid = findings[0]
    if pid.startswith("invisible_unicode_"):
        codepoint = pid.replace("invisible_unicode_", "")
        return f"Blocked: content contains invisible unicode character {codepoint} (possible injection)."
    return (f"Blocked: content matches threat pattern '{pid}'. "
            f"Content is injected into the system prompt and must not contain "
            f"injection or exfiltration payloads.")


__all__ = ["EMOJI_TAG_SEQUENCE_RE", "INVISIBLE_CHARS", "MAX_SCAN_CHARS", "first_threat_message", "scan_for_threats"]
