"""Tests for the plugin redaction-pattern registry.

Covers ``agent.redact.register_redaction_patterns`` (validation,
dedupe, additive semantics, matcher rebuild), the
``PluginContext.register_redaction_patterns`` wiring, and a synthetic
plugin written at test time for the ``register()`` end-to-end path.

All tests call ``redact_sensitive_text(..., force=True)`` so results
don't depend on the HERMES_REDACT_SECRETS environment of the test run,
and reset the plugin registry around each test so module-global state
never leaks between tests.
"""

import importlib.util

import pytest

import agent.redact as redact_mod
from agent.redact import (
    _reset_plugin_redaction_patterns,
    redact_sensitive_text,
    register_redaction_patterns,
)


NVAPI_KEY = "nvapi-AbCdEfGhIjKlMnOpQrStUvWxYz0123456789_-abcdEFGH"
NVAPI_PATTERN = r"nvapi-[A-Za-z0-9_-]{20,}"


@pytest.fixture(autouse=True)
def _clean_registry():
    _reset_plugin_redaction_patterns()
    yield
    _reset_plugin_redaction_patterns()


# ── Core registry semantics ─────────────────────────────────────────────


def test_registered_pattern_masks_token():
    assert not redact_mod.contains_secret_prefix(NVAPI_KEY)
    assert register_redaction_patterns([NVAPI_PATTERN], source="test") == 1
    assert redact_mod.contains_secret_prefix(f"key={NVAPI_KEY}")
    out = redact_sensitive_text(f"connect failed: {NVAPI_KEY}", force=True)
    assert NVAPI_KEY not in out
    # Head/tail mask preserved for debuggability (same rule as built-ins).
    assert "nvapi-" in out and "..." in out






def test_builtins_unaffected_by_registration():
    register_redaction_patterns([NVAPI_PATTERN], source="test")
    sk = "sk-proj-AbCdEf1234567890GhIjKl"
    out = redact_sensitive_text(f"key={sk}", force=True)
    assert sk not in out


def test_invalid_regex_rejected():
    assert register_redaction_patterns([r"nvapi-[unclosed"], source="test") == 0
    out = redact_sensitive_text(f"x {NVAPI_KEY}", force=True)
    assert NVAPI_KEY in out  # nothing registered


def test_pattern_without_literal_prefix_rejected():
    # No literal anchor -> would defeat the pre-screen gate and could
    # match everything. Must be rejected.
    assert register_redaction_patterns([r".*secret.*"], source="test") == 0
    assert register_redaction_patterns([r"[A-Za-z0-9]{30,}"], source="test") == 0
    # One literal char is still too short.
    assert register_redaction_patterns([r"x[A-Za-z0-9]{30,}"], source="test") == 0


def test_duplicate_and_builtin_patterns_deduped():
    assert register_redaction_patterns([NVAPI_PATTERN], source="test") == 1
    assert register_redaction_patterns([NVAPI_PATTERN], source="test") == 0
    # A pattern already shipped in core is skipped too.
    builtin = redact_mod._PREFIX_PATTERNS[0]
    assert register_redaction_patterns([builtin], source="test") == 0
    # Same pattern twice in one call counts once.
    _reset_plugin_redaction_patterns()
    assert register_redaction_patterns([NVAPI_PATTERN, NVAPI_PATTERN], source="test") == 1


def test_non_string_and_empty_entries_skipped():
    assert register_redaction_patterns([None, "", "   ", 42], source="test") == 0
    assert register_redaction_patterns(None, source="test") == 0


def test_file_read_sentinel_uses_plugin_prefix_label():
    register_redaction_patterns([NVAPI_PATTERN], source="test")
    out = redact_sensitive_text(
        f"api_base_key: {NVAPI_KEY}", force=True, file_read=True,
    )
    assert NVAPI_KEY not in out
    # Non-reusable sentinel carries the vendor label, no secret bytes.
    assert "«redacted:nvapi-…»" in out


# ── PluginContext wiring ────────────────────────────────────────────────


def test_plugin_context_method_never_raises(monkeypatch):
    import hermes_cli.plugins as plugins_mod

    def _boom(patterns, source=""):
        raise RuntimeError("registry exploded")

    monkeypatch.setattr("agent.redact.register_redaction_patterns", _boom)

    manager = plugins_mod.PluginManager()
    manifest = plugins_mod.PluginManifest(name="test-redactor")
    ctx = plugins_mod.PluginContext(manifest, manager)
    assert ctx.register_redaction_patterns([NVAPI_PATTERN]) == 0


# ── Top-level alternation guard ─────────────────────────────────────────


def test_unprefixed_alternation_branch_rejected():
    # 'ab|.*' compiles and has the accepted 'ab' literal prefix, but the
    # '.*' branch is unprefixed — accepting it would redact everything.
    assert register_redaction_patterns([r"ab|.*"], source="test") == 0
    # One literal char on a branch is as short as on a whole pattern.
    assert register_redaction_patterns([r"ab|x[0-9]{20,}"], source="test") == 0
    # Empty branch matches everywhere.
    assert register_redaction_patterns([r"ab|"], source="test") == 0
    clean = "nothing here resembles a credential"
    assert redact_sensitive_text(clean, force=True) == clean


def test_multi_prefix_alternation_accepted_and_prescreened():
    # A vendor with two token prefixes registers them as one pattern.
    # Every branch carries its own literal prefix, so the pre-screen
    # guarantee holds per branch. Blanket-rejecting these silently
    # dropped the whole pattern and leaked both token forms.
    pattern = r"nvapi-[A-Za-z0-9_-]{20,}|nvkey_[A-Za-z0-9_-]{20,}"
    assert register_redaction_patterns([pattern], source="test") == 1
    # BOTH branch prefixes must reach the pre-screen tuple, or text
    # containing only the second form is skipped before the regex runs.
    assert "nvapi-" in redact_mod._PREFIX_SUBSTRINGS
    assert "nvkey_" in redact_mod._PREFIX_SUBSTRINGS
    first = "nvapi-AbCdEfGhIjKlMnOpQrStUvWx0123"
    second = "nvkey_AbCdEfGhIjKlMnOpQrStUvWx0123"
    out = redact_sensitive_text(f"a {first} b {second}", force=True)
    assert first not in out and second not in out


def test_grouped_alternation_and_literal_pipe_accepted():
    # Alternation inside a group after the prefix keeps the guarantee.
    assert register_redaction_patterns(
        [r"zq(?:tok|key)-[A-Za-z0-9]{20,}"], source="test"
    ) == 1
    # Escaped pipes and character-class pipes are literals, not branches.
    assert register_redaction_patterns([r"xy\|[A-Za-z0-9]{20,}"], source="test") == 1
    assert register_redaction_patterns([r"wv[|][A-Za-z0-9]{20,}"], source="test") == 1


def test_nested_unbounded_quantifiers_rejected():
    # (a+)+ backtracks catastrophically; registered patterns run on every
    # log line and tool output, so ReDoS shapes are rejected up front.
    assert register_redaction_patterns([r"ab(a+)+"], source="test") == 0
    assert register_redaction_patterns([r"ab(?:x*)*"], source="test") == 0
    assert register_redaction_patterns([r"ab(x{2,})+"], source="test") == 0
    # Nesting through an intermediate group with no separator between
    # the inner repeat and the iteration boundary is still nesting.
    assert register_redaction_patterns([r"ab((x+))*"], source="test") == 0
    assert register_redaction_patterns([r"ab((x+)x)*"], source="test") == 0
    clean = "nothing here resembles a credential"
    assert redact_sensitive_text(clean, force=True) == clean


def test_separator_repetition_accepted():
    # (?:A+sep)+ where sep is a required literal A can't match is the
    # unambiguous linear shape real vendor tokens use (Slack's
    # digit-dash-digit segments). Rejecting it silently dropped the
    # pattern and leaked the tokens.
    slack_shape = r"xoxb-(?:[0-9]+-)+[A-Za-z0-9]{10,}"
    assert register_redaction_patterns([slack_shape], source="test") == 1
    token = "xoxb-1234567890-0987654321-AbCdEfGhIjKl"
    out = redact_sensitive_text(f"auth: {token}", force=True)
    assert token not in out
    # Escaped-literal separators qualify too.
    assert register_redaction_patterns([r"qs(?:\d+\.)+[0-9]{4,}"], source="test") == 1
    # Nesting through an intermediate group keeps the separator safety.
    assert register_redaction_patterns([r"nb((x+)y)*[0-9]{8,}"], source="test") == 1


def test_bounded_and_sibling_quantifiers_accepted():
    # A single unbounded quantifier is fine, as are siblings and a
    # bounded quantifier inside an unbounded group.
    assert register_redaction_patterns([r"zr(?:tok)?-[A-Za-z0-9]{20,}"], source="test") == 1
    assert register_redaction_patterns([r"qm-[a-z]+[0-9]+"], source="test") == 1
    assert register_redaction_patterns([r"pv(?:x{1,5}y)+"], source="test") == 1
    # Quantifier chars inside a character class are literals, not repeats.
    assert register_redaction_patterns([r"tw[+*][A-Za-z0-9]{20,}"], source="test") == 1


# ── Plugin register() end-to-end (synthetic, written at test time) ──────


_SYNTHETIC_PLUGIN = f'''
NVAPI_PATTERN = r"{NVAPI_PATTERN}"


def register(ctx):
    ctx.register_redaction_patterns([NVAPI_PATTERN])
'''


def _load_synthetic_plugin(tmp_path):
    plugin_init = tmp_path / "synthetic_redactor.py"
    plugin_init.write_text(_SYNTHETIC_PLUGIN, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("synthetic_redactor", plugin_init)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_plugin_register_end_to_end(tmp_path):
    import hermes_cli.plugins as plugins_mod

    demo = _load_synthetic_plugin(tmp_path)
    manager = plugins_mod.PluginManager()
    manifest = plugins_mod.PluginManifest(name="synthetic-redactor")
    demo.register(plugins_mod.PluginContext(manifest, manager))

    out = redact_sensitive_text(
        f"NIM request failed: 401 for key {NVAPI_KEY}", force=True,
    )
    assert NVAPI_KEY not in out
    assert "nvapi-" in out  # label survives for debuggability


def test_registered_pattern_no_prose_false_positive(tmp_path):
    demo = _load_synthetic_plugin(tmp_path)
    register_redaction_patterns([demo.NVAPI_PATTERN], source="test")
    prose = "the nvapi-endpoint docs describe rate limits"
    assert redact_sensitive_text(prose, force=True) == prose


def test_registered_narrow_body_pattern_masks_underscore_suffix():
    """A plugin pattern whose body class is narrower than the built-in shared one
    gets the same per-pattern trailing guard on rebuild (#142852): the token is
    masked up to its own body's end instead of being missed wholesale."""
    assert register_redaction_patterns([r"zzkey-[A-Za-z0-9]{10,}"], source="test") == 1
    token = "zzkey-" + "K" * 12
    out = redact_sensitive_text(f"failed: {token}_RETRY", force=True)
    assert token not in out, out
    assert "_RETRY" in out  # delimiter-joined suffix survives the mask


@pytest.mark.parametrize("pattern,token,after", [
    (r"zzkey-[A-Za-z0-9]{10,}(?=[\s.,])", "zzkey-Ab3dE5gH7jK9mN1pQ3sT5vX7", " here"),  # delimiter lookahead
    (r"wwkey-[A-Za-z0-9+/]{20}", "wwkey-Ab3dE5gH7jK9mN1pQ3s", "/+next"),  # fixed length, body char after
])
def test_registered_pattern_keeps_matching_where_the_shared_guard_did(pattern, token, after):
    """The per-pattern guard may only accept more than the shared ``(?![A-Za-z0-9_-])``: a pattern
    whose last class is not its token body, or whose body is followed by a non-alnum body char,
    must still mask what it masked before (#142852)."""
    assert register_redaction_patterns([pattern], source="test") == 1
    out = redact_sensitive_text(f"failed: {token}{after}", force=True)
    assert token not in out, out


@pytest.mark.parametrize("pattern,text", [
    (r"qqkey-[a-z0-9-]{8}", "see qqkey-abcd-efg-hijk-lmno for details"),
    (r"qqkey_[a-z0-9_]{8}", "see qqkey_abcd_efg_hijk_lmno for details"),
])
def test_registered_bounded_body_does_not_mask_a_prefix_of_a_longer_run(pattern, text):
    """When the body class admits ``_``/``-``, the guard still rejects them after a bounded body,
    as the shared guard did: the 8-char window is a prefix of a longer run, not a token (#142852)."""
    assert register_redaction_patterns([pattern], source="test") == 1
    assert redact_sensitive_text(text, force=True) == text


def test_registered_pattern_with_a_bracket_in_a_comment_does_not_poison_the_registry():
    """A ``[`` inside a ``(?#...)`` comment is no class: the guard falls back to the shared one
    instead of raising, so this pattern and every later registration still apply (#142852)."""
    assert register_redaction_patterns([r"zzkey-[A-Za-z0-9]{10,}(?# [)"], source="a") == 1
    assert register_redaction_patterns([r"okkey-[A-Za-z0-9]{10,}"], source="b") == 1
    for token in ("zzkey-Ab3dE5gH7jK9mN1pQ3s", "okkey-Ab3dE5gH7jK9mN1pQ3s"):
        assert token not in redact_sensitive_text(f"x {token} y", force=True)


def test_ambiguous_or_flagged_separator_is_rejected():
    # A fixed delimiter does not resolve overlapping repeats within a segment.
    for pattern in (r"ab(?:a+a+-)+Z", r"ab(?:a+a+a+a+-)+Z",
                    r"ab(?:a+a?-)+Z", r"ab(?:a+a{1,2}-)+Z",
                    r"ab(?:(?=a+)a-)+Z"):
        assert register_redaction_patterns([pattern], source="test") == 0
    # The separator carve-out must not open the door to ambiguity: a
    # separator the inner repeat CAN match, an optional separator, a
    # wildcard or zero-width one, or alternation inside the repeated
    # group all stay rejected.
    assert register_redaction_patterns([r"ab(?:[0-9a-f]+a)+"], source="test") == 0
    assert register_redaction_patterns([r"ab(?:[0-9]+-?)+"], source="test") == 0
    assert register_redaction_patterns([r"ab(?:.+-)+"], source="test") == 0
    assert register_redaction_patterns([r"ab(?:x+$)+"], source="test") == 0
    assert register_redaction_patterns([r"ab(?:x+-|y)+"], source="test") == 0
    # A repeat of a safe repeat has no separator at the outer level.
    assert register_redaction_patterns([r"ab((?:[0-9]+-)+)+"], source="test") == 0
    # The disjointness test runs inner atoms under default flags. Inline
    # flags change what those atoms really match, so under (?i) a
    # "disjoint" separator can be absorbed by the inner class: with
    # r'ab(?i:[a-z]+A)+B' the checker sees [a-z] vs 'A' as disjoint, but
    # IGNORECASE overlaps them and a failing input explores exponentially
    # many partitions. Scoped, global, and negated flag forms all stay
    # rejected; a flags pattern WITHOUT nested repeats still registers.
    assert register_redaction_patterns([r"ab(?i:[a-z]+A)+B"], source="test") == 0
    assert register_redaction_patterns([r"ab(?i:[a-z]+A)+"], source="test") == 0
    assert register_redaction_patterns([r"(?i)ab(?:[a-z]+A)+"], source="test") == 0
    assert register_redaction_patterns([r"ab(?i:[0-9]+-)+[A-Za-z0-9]{10,}"], source="test") == 0
    assert register_redaction_patterns([r"ab(?-i:[a-z]+A)+B"], source="test") == 0
    assert register_redaction_patterns([r"ab(?mi:[a-z]+A)+B"], source="test") == 0
    # Flags without the nested-repeat shape are unaffected (Python itself
    # rejects global (?i) mid-pattern, so use the scoped form).
    assert register_redaction_patterns([r"zq(?i:tok)-[a-z0-9]{20,}"], source="test") == 1
    # Lookarounds and named groups are not flag constructs.
    assert register_redaction_patterns(
        [r"ab(?P<x>[0-9]+-)+[A-Za-z0-9]{10,}"], source="test"
    ) == 1
