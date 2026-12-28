"""The pre-gates of agent.redact may never skip a pattern that would have matched."""
import itertools
import random
import re
import string
from re import _parser as sre_parse

import pytest

from agent import redact, redact_connstr, redact_control_split, redact_db_url, redact_discord, redact_headers, redact_zhipu
from agent.redaction import field_dumps, gates
from agent.redaction.lazy_pattern import LazyPattern

_ANY = "\0"  # one character of a class: matches no gate literal
FOLDS = {"s": "\u017f", "i": "\u0130", "k": "\u212a"}


def _expansions(tree):
    """Every string of literals a match can spell, classes as ``_ANY``; a repeat contributes its two shortest lengths."""
    parts = []
    for op, arg in tree:
        name = str(op)
        if name == "LITERAL":
            parts.append({chr(arg)})
        elif name == "IN" and all(str(kind) == "LITERAL" and chr(char).isalpha() for kind, char in arg):  # ``[Kk]``
            parts.append({chr(char).lower() for _, char in arg})
        elif name in {"IN", "ANY", "NOT_LITERAL", "GROUPREF"}:
            parts.append({_ANY})
        elif name == "SUBPATTERN":
            parts.append(_expansions(arg[3]))
        elif name == "ATOMIC_GROUP":
            parts.append(_expansions(arg))
        elif name == "BRANCH":
            parts.append(set().union(*(_expansions(branch) for branch in arg[1])))
        elif name == "GROUPREF_EXISTS":
            parts.append(_expansions(arg[1]) | (_expansions(arg[2]) if arg[2] else {""}))
        elif name in {"MAX_REPEAT", "MIN_REPEAT", "POSSESSIVE_REPEAT"}:
            low, high, item = arg
            one = {_ANY} if all(set(s) <= {_ANY} for s in _expansions(item)) else _expansions(item)
            lengths = {min(low, 2), min(low + 1, high, 2)}
            parts.append({"".join(p) for n in lengths for p in itertools.product(one, repeat=n)})
        elif name not in {"ASSERT", "ASSERT_NOT", "AT", "FAILURE"}:
            raise AssertionError(f"unhandled regex node {name}")
    strings = {""}
    for part in parts:
        strings = {a + b for a in strings for b in part}
        strings = {re.sub("\0+", "\0", s) for s in strings}
        assert len(strings) < 400_000
    return strings


_H, _R, _G = redact_headers, redact, gates
_HEADER = [_H._SECRET_HEADER_LINE_RE, _H._SECRET_HEADER_INLINE_RE]
_HEADER_CURL = [_H._SECRET_HEADER_DOUBLE_QUOTED_RE, _H._SECRET_HEADER_SINGLE_QUOTED_RE, _H._SECRET_HEADER_UNQUOTED_CURL_RE]
_COOKIE = [_H._COOKIE_HEADER_LINE_RE, _H._COOKIE_HEADER_INLINE_RE]
_COOKIE_CURL = [_H._COOKIE_HEADER_DOUBLE_QUOTED_RE, _H._COOKIE_HEADER_SINGLE_QUOTED_RE, _H._COOKIE_HEADER_UNQUOTED_CURL_RE]
_FIELDS = [_H._SECRET_HEADER_JSON_RE, _H._SECRET_HEADER_JSON_UNTERMINATED_RE, _H._COOKIE_HEADER_JSON_RE,
           _H._COOKIE_HEADER_JSON_UNTERMINATED_RE, _R._JSON_FIELD_RE, _R._JSON_FIELD_ESCAPED_RE, _R._YAML_ASSIGN_RE]
# The callbacks of the any-key passes mask only a key one of these accepts.
_KEY_POLICIES = [_R._YAML_CFG_WORD_RE, _R._PASSWORD_WORD_RE, _R._JSON_KEY_NAMES_FULL_RE]

LITERAL_GATES = [
    *((p, _G.SECRET_HEADER_LITERALS) for p in _HEADER + _HEADER_CURL),
    *((p, ("cookie:",)) for p in _COOKIE + _COOKIE_CURL),
    *((p, _G.CURL_HEADER_LITERALS) for p in _HEADER_CURL + _COOKIE_CURL),
    (_H._COOKIE_ASSIGN_RE, _G.COOKIE_LITERALS),
    *((p, _G.FIELD_KEY_LITERALS + _G.COOKIE_LITERALS) for p in _FIELDS),
    *((p, _G.FIELD_KEY_LITERALS) for p in _KEY_POLICIES),
    (_R._CLI_SECRET_FLAG_RE, _G.CLI_FLAG_LITERALS),
    (_R._CLI_LOGIN_GATE, _G.CONTAINER_CLI_LITERALS),
    (_R._CLI_LOGIN_P_RE, _G.CONTAINER_CLI_LITERALS),
    (_R._CLI_SECRET_ARGV_RE, _G.CLI_FLAG_LITERALS + _G.CONTAINER_CLI_LITERALS),
    (redact_connstr._CONNSTR_SECRET_KEY_RE, _G.CONNSTR_LITERALS),
    (redact_connstr._KV_CONNSTR_GATE_RE, _G.KV_PASSWORD_LITERALS),
    (field_dumps._LABELLED_FIELD_RE, ("field",)),
    (_R._BASIC_PAIR_NAME_RE, _G.BASIC_PAIR_NAME_LITERALS),
    (_R._DB_CONNSTR_RE, _G.DB_SCHEME_LITERALS),
    (redact_db_url._DB_URL_QUERY_RE, _G.DB_SCHEME_LITERALS),
    (_R._WEBHOOK_URL_RE, _G.WEBHOOK_LITERALS),
]
REGEX_GATES = [
    (redact_zhipu._ZHIPU_API_KEY_RE, _G.ZHIPU_GATE_RE), (redact_discord._DISCORD_TOKEN_RE, _G.DISCORD_GATE_RE),
    (_R._TELEGRAM_RE, _G.TELEGRAM_GATE_RE), (_R._URL_BARE_TOKEN_RE, _G.URL_BARE_TOKEN_GATE_RE),
    (_R._NETWORK_PATH_USERINFO_RE, _G.NETWORK_PATH_GATE_RE), (_R._SIGNAL_PHONE_RE, _G.PHONE_GATE_RE),
]


def test_fold_covers_every_character_ignorecase_accepts_for_an_ascii_one():
    every = "".join(map(chr, itertools.chain(range(0xD800), range(0xE000, 0x110000))))
    for char in string.ascii_lowercase + string.digits + "-_:./@ ":
        accepted = re.findall(re.escape(char), every, re.IGNORECASE)
        assert {gates.fold(c) for c in accepted} == {char}
    # Folding is per character: a neighbour never changes what an accepted character becomes.
    assert gates.fold("Coo\u212a\u0130e: PA\u017f\u017fword \u03a3\u03a3") == "cookie: password \u03c3\u03c2"


@pytest.mark.parametrize("pattern, literals", LITERAL_GATES,
                         ids=lambda v: v.pattern[:40] if isinstance(v, (re.Pattern, LazyPattern)) else "")
def test_every_match_contains_a_gate_literal(pattern, literals):
    missing = [s for s in _expansions(sre_parse.parse(pattern.pattern, pattern.flags))
               if not any(literal in s.lower() for literal in literals)]
    assert not missing, missing[:5]


def test_key_policy_names_contain_a_field_literal():
    names = {*redact._PYTHON_REPR_SECRET_KEYS, *(s.lower() for s in redact._PYTHON_REPR_ENV_SUFFIXES),
             *redact._PYTHON_REPR_CREDENTIAL_SUFFIXES, "master_key"}  # _is_qualified_key_name: always ends in ``key``
    assert not [n for n in names if not any(literal in n for literal in gates.FIELD_KEY_LITERALS)]


def _char(rng, items):
    for op, arg in items:
        if str(op) == "NEGATE":
            return rng.choice("aZ7_")
    op, arg = rng.choice(items)
    if str(op) == "LITERAL":
        return chr(arg)
    if str(op) == "RANGE":
        return chr(rng.randint(*arg))
    return {"CATEGORY_DIGIT": "7", "CATEGORY_SPACE": rng.choice(" \t\n"), "CATEGORY_WORD": rng.choice("aZ7_"),
            "CATEGORY_NOT_SPACE": rng.choice("aZ7_%")}[str(arg)]


def _generate(rng, tree, groups):
    """A random string *tree* is likely to match (lookarounds are ignored, callers re-check the match)."""
    out = []
    for op, arg in tree:
        name = str(op)
        if name == "LITERAL":
            out.append(chr(arg))
        elif name == "NOT_LITERAL":
            out.append(rng.choice([c for c in "aZ7_/" if ord(c) != arg]))
        elif name == "ANY":
            out.append(rng.choice("aZ7 :="))
        elif name == "IN":
            out.append(_char(rng, arg))
        elif name == "SUBPATTERN":
            out.append(_generate(rng, arg[3], groups))
            groups[arg[0]] = out[-1]
        elif name == "ATOMIC_GROUP":
            out.append(_generate(rng, arg, groups))
        elif name == "GROUPREF":
            out.append(groups.get(arg, ""))
        elif name == "BRANCH":
            out.append(_generate(rng, rng.choice(arg[1]), groups))
        elif name == "GROUPREF_EXISTS":
            out.append(_generate(rng, arg[1] if groups.get(arg[0]) else arg[2] or [], groups))
        elif name == "ASSERT" and arg[0] == 1:  # a lookahead body (the Discord candidates sit in one)
            out.append(_generate(rng, arg[1], groups))
        elif name in {"MAX_REPEAT", "MIN_REPEAT", "POSSESSIVE_REPEAT"}:
            low, high, item = arg
            out.extend(_generate(rng, item, groups) for _ in range(rng.randint(low, min(high, low + 12))))
    return "".join(out)


def _patterns():
    modules = (redact, redact_headers, redact_connstr, redact_control_split, redact_db_url, redact_discord,
               redact_zhipu, field_dumps)
    found = {v.pattern: v for m in modules for v in vars(m).values() if isinstance(v, (re.Pattern, LazyPattern))}
    found |= {p: re.compile(p) for p in redact._PREFIX_PATTERNS}
    return [found[key] for key in sorted(found)]


def _disguise(rng, text):
    """Random casing, IGNORECASE look-alikes, control characters inside tokens."""
    how = rng.randrange(6)
    if how == 1:
        return "".join(rng.choice((c.upper(), c.lower())) for c in text)
    if how == 2:
        return "".join(FOLDS.get(c.lower(), c) if rng.random() < 0.3 else c for c in text)
    if how == 3 and text:
        at = rng.randrange(len(text))
        return text[:at] + rng.choice(["\x1b[32m", "\n", "\u200b", "\x9b0m", "\\\n", "\t"]) + text[at:]
    return text


FRAMES = ("{}", "{}\n", "é {} …\n", "x-{}", "log_{}", 'curl -H "{}" https://h/x', "k: v\n{}\na=b", '{{"output": "{}"}}',
          "'{}'", "param_id=3 {} task_name", "\x1b[1m{}\x1b[0m")
CLEAN = ("def f(param_id: int) -> str:  # a decorator @x, naïve\n", "2026-12-25 10:00:00 INFO done status=ok http://h/p?a=1\n",
         '{"id": 12, "items": ["a", "b"], "keyboard": "us"}\n', "Σ ß ﬁ İstanbul ılık ſtraße Kelvin\n")


def samples(seed, per_pattern):
    rng = random.Random(seed)
    for pattern in _patterns():
        tree = sre_parse.parse(pattern.pattern, pattern.flags)
        for _ in range(per_pattern):
            text = _disguise(rng, _generate(rng, tree, {}))
            yield rng.choice(FRAMES).format(text) if rng.random() < 0.8 else rng.choice(CLEAN) + text + rng.choice(CLEAN)
    yield from CLEAN


MODES = ({}, {"force": True}, {"code_file": True}, {"file_read": True}, {"secret_file": True},
         {"secret_file": True, "file_read": True}, {"force": True, "redact_url_credentials": True})


def test_structural_gates_accept_every_generated_match():
    rng = random.Random(14)
    for pattern, gate in REGEX_GATES:
        tree = sre_parse.parse(pattern.pattern, pattern.flags)
        matched = [t for t in (_generate(rng, tree, {}) for _ in range(400)) if pattern.search(t)]
        assert len(matched) > 20, pattern.pattern
        assert not [t for t in matched if not gate.search(t)]


class _AlwaysMatch:
    @staticmethod
    def search(_text):
        return True


def _run(texts):
    return [redact.redact_sensitive_text(t, **mode) for t in texts for mode in MODES]


def test_gated_output_equals_ungated_output(monkeypatch):
    texts = list(samples(1, 12))
    gated = _run(texts)
    monkeypatch.setattr(gates.FoldedText, "contains", lambda *_: True)
    monkeypatch.setattr(redact, "may_have_assignment_key", lambda _text: True)
    monkeypatch.setattr(redact, "_may_start_prefixed_token", lambda _text: True)
    for name in ("ZHIPU", "DISCORD", "TELEGRAM", "URL_BARE_TOKEN", "NETWORK_PATH", "PHONE"):
        monkeypatch.setattr(redact, f"{name}_GATE_RE", _AlwaysMatch)
    ungated = _run(texts)
    assert gated == ungated
    changed = sum(out != text for out, text in zip(gated, (t for t in texts for _ in MODES), strict=True))
    assert len(texts) > 1000 and changed > 1000  # the corpus does hold secrets


def test_prefix_gates_equal_a_substring_scan(monkeypatch):
    texts = list(samples(2, 6))
    assert [redact._has_known_prefix_substring(t) for t in texts] == [
        any(p in t for p in redact._PREFIX_SUBSTRINGS) for t in texts]
    for text in texts:
        if redact._PREFIX_RE.search(text) or redact._PREFIX_SUB_RE.search(text):
            assert redact._may_start_prefixed_token(text), text


def test_plugin_prefix_with_optional_last_character_still_masks():
    try:
        assert redact.register_redaction_patterns([r"acme_?[A-Z0-9]{12,}"], source="test") == 1
        out = redact.redact_sensitive_text("xacme_ docs\nkey acmeQ1W2E3R4T5Y6 end", force=True)
        assert "Q1W2E3R4T5Y6" not in out
    finally:
        redact._reset_plugin_redaction_patterns()
    assert not redact._has_known_prefix_substring("acme_x")


def test_shadow_gate_removes_exactly_what_the_shadow_removes():
    for text in samples(3, 6):
        assert redact_control_split._NOISE_RE.sub("", text) == redact_control_split._strip_shadow(text)[0]
