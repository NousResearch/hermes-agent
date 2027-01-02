"""A known key prefix is masked after an escaped separator (``%22``, ``\\u0022``, ``\\n``), not after an escaped letter."""
import json

import pytest

from agent import redact
from agent.redact import redact_code_output, redact_sensitive_text, redact_terminal_output


@pytest.mark.parametrize("left", ["%22", "%0A", "%3D", "%2F", r"\u0022", r"\u201c", r"\U00000022", r"\n", r"\x22"])
@pytest.mark.parametrize("token", ["ghp_" + "FAKEfake0000" * 3, "hf_" + "QwErTy123456" * 3, "glpat-" + "AbCdEfGhIjKlMnOpQrSt"])
def test_encoded_left_neighbor_is_a_prefix_boundary(left, token):
    result = redact_sensitive_text(left + token, force=True)
    assert result.startswith(left) and token not in result
    assert token not in redact_sensitive_text(json.dumps({"t": "a\n" + token}), force=True, file_read=True)


@pytest.mark.parametrize("left", ["x", "abc", "%2", "%41", "%5F", r"\x41", r"\u0144", "%C5%84"])
def test_prefix_glued_to_letters_is_not_a_boundary(left):
    text = left + "ghp_" + "FAKEfake0000" * 3
    assert redact_sensitive_text(text, force=True) == text


@pytest.mark.parametrize("city", ["Gdańsk-Wrzeszcz-station", "Mińsk-Mazowiecki-station", "Słupsk-Glowny-station"])
def test_encoded_non_ascii_letter_before_sk_is_not_a_key(city):
    text = json.dumps({"city": city})
    assert redact_sensitive_text(text, force=True) == text


KEY = "ghp_" + "FAKEfake0000" * 3


def test_key_at_a_line_start_inside_a_json_string_is_masked_on_every_surface():
    """``json.dumps`` writes a line break as backslash + ``n``: the letter ``n`` is then the key's left neighbour."""
    text = json.dumps({"output": "first line\n" + KEY + "\nlast line"})
    for out in (redact_sensitive_text(text, force=True), redact_sensitive_text(text, force=True, file_read=True),
                redact_terminal_output(text, "curl -s https://api.example/v1/logs"), redact_code_output(text)):
        assert KEY not in out and KEY[10:] not in out
        assert json.loads(out)["output"].startswith("first line\n") and json.loads(out)["output"].endswith("\nlast line")


@pytest.mark.parametrize("left", ["%2D", "%2d", r"\x2D", r"\u002D", "%5F", r"\u005f"])
def test_encoded_hyphen_or_underscore_is_no_boundary(left):
    """As for the literal characters: ``scikit-learn`` style names stay whole."""
    text = "foo" + left + "sk-production-01"
    assert redact_sensitive_text(text, force=True) == text


@pytest.mark.parametrize("text", [
    "100%20sk-learn", r"C:\tools\networks\fc-list.txt", "a%2Fb%2Fghp_short", r"path\next_step\node_modules",
    # A backslash + letter is also a Windows path: a word-like name after it is no key.
    r"C:\projects\tsk-build-scripts\README.md", r"C:\work\rsk-documentation\index.html",
    r"C:\infra\tfc-infrastructure\main.tf", r"C:\repo\tfc-0123456789ab\notes.txt", json.dumps("pip install\nsk-learn-contrib-pkg"),
    "https://example.com/a%20b%2Fc?q=%22hello-world%22&next=%2Fhome",
    json.dumps({"note": "line one\nline two\ttabbed", "task_id": "t_d6e90fbe", "sk": "ab_12"}),
])
def test_escapes_without_a_key_leave_the_text_unchanged(text):
    assert redact_sensitive_text(text, force=True) == text


def test_plugin_pattern_is_masked_after_an_escape_and_forgotten_on_unload():
    key = "acme-" + "Q1W2E3R4T5Y6U7I8"
    text = json.dumps("a\n" + key)
    assert redact_sensitive_text(text, force=True) == text
    try:
        assert redact.register_redaction_patterns([r"acme-[A-Z0-9]{12,}"], source="test") == 1
        assert key not in redact_sensitive_text(text, force=True)
    finally:
        redact._reset_plugin_redaction_patterns()
    assert redact_sensitive_text(text, force=True) == text


def test_plugin_pattern_with_a_named_group_still_compiles_and_masks():
    key = "demo-abcd" + "Q1W2E3R4T5Y6U7I8"
    plain = json.dumps("demo-notes\ntwo lines, 50%20done")
    try:
        assert redact.register_redaction_patterns([r"demo-(?P<path>[a-z]{4})[A-Z0-9]{12,}"], source="test") == 1
        assert redact_sensitive_text(plain, force=True) == plain
        assert key not in redact_sensitive_text(json.dumps("a\n" + key), force=True)
        assert key not in redact_sensitive_text("%22" + key, force=True)
    finally:
        redact._reset_plugin_redaction_patterns()


UUID = "0f8fad5b-d9cb-469f-a165-70867728950e"


@pytest.mark.parametrize("ch", ["\n", "\t", "\r", "\b", "\f"])
@pytest.mark.parametrize("key", [
    "sk-lf-" + UUID, "pk-lf-" + UUID, "ctx7sk-" + UUID,  # UUID bodies have no long run of letters and digits
    "glpat-AbCd_EfGh-IjKl_MnOp", "GOCSPX-AbCd_EfGh-IjKl_MnOp-QrSt", "ya29.a0AbCd_EfGh-IjKl_MnOp-QrSt_UvWx",
    "1//0AbCd_EfGh-IjKl_MnOp-QrSt_UvWx",
])
def test_segmented_key_after_a_json_escaped_control_char_is_masked(ch, key):
    text = json.dumps({"output": "first line" + ch + key + ch + "last line"})
    for out in (redact_sensitive_text(text, force=True), redact_terminal_output(text, "cat out.json"), redact_code_output(text)):
        assert key not in out and key[8:] not in out
        assert json.loads(out)["output"].startswith("first line" + ch) and json.loads(out)["output"].endswith(ch + "last line")


@pytest.mark.parametrize("colour", ["[32m", "[0;32m", "[1;38;5;196m", "[m"])
def test_key_after_a_json_escaped_colour_code_is_masked(colour):
    """``json.dumps`` writes ESC as ``\\u001b``; the colour code's last letter is then the key's left neighbour."""
    text = json.dumps({"output": "\x1b" + colour + KEY + "\x1b[0m"})
    for out in (redact_sensitive_text(text, force=True), redact_terminal_output(text, "git log --color"), redact_code_output(text)):
        assert KEY not in out and KEY[10:] not in out
        assert json.loads(out)["output"].startswith("\x1b" + colour) and json.loads(out)["output"].endswith("\x1b[0m")


@pytest.mark.parametrize("text", [
    json.dumps({"output": "\x1b[32mhello\x1b[0m \x1b[1msk-learn\x1b[0m"}), r"\x1b[32mghp_short", r"\u001b[32" + KEY,
    "100%1b[32msk-learn", r"\u001b[31mfc-list.txt",
])
def test_escaped_colour_code_without_a_key_leaves_the_text_unchanged(text):
    assert redact_sensitive_text(text, force=True) == text


XOXD = "xoxd-" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4"  # its body class admits ``%``, so a match runs into the next escape
HF = "hf_" + "QwErTy123456" * 3


@pytest.mark.parametrize("text, kept", [
    ("%22" + XOXD + "%22" + KEY, "%22"),
    (" " + XOXD + "%22" + KEY, " "),
    (r"\nxoxd-learn-foo%22" + KEY, r"\nxoxd-learn-foo%22"),  # the word-like match is kept, the key inside it is not
    ("%22glpat-a-fc-" + "Qw1Er2Ty3Ui4Op5As6Df7Gh8Jk9Lz0", "%22"),  # one key, not ``glpat-a-`` plus a Firecrawl key
    ("a " + HF + " b%22" + KEY + r" c\n" + HF + "%2F" + KEY, "a "),
])
def test_keys_that_overlap_after_an_escape_are_masked_whole(text, kept):
    for out in (redact_sensitive_text(text, force=True), redact_terminal_output(text, "cat out.txt"), redact_code_output(text)):
        assert out.startswith(kept) and out != text
        assert not any(part in out for part in (KEY[10:], HF[10:], XOXD[10:], "a-fc-"))


def test_a_key_run_into_by_the_one_before_it_gets_one_mask():
    assert redact_sensitive_text("%22" + XOXD + "%22" + KEY + "%22", force=True) == "%22xoxd-a...0000%22"


def test_a_key_with_an_escaped_key_inside_it_keeps_one_mask_to_its_end():
    """Keys after escapes and keys at plain boundaries are taken from the same text: masking the inner one first
    would end the outer match at the mask and leave its tail readable."""
    cookie = XOXD + "%2F" + "fc-" + "Qw1Er2Ty3Ui4Op5As6Df" + "%2B" + "PrivateTail0123456789"
    for text in (" " + cookie, "%22" + cookie, json.dumps("a\n" + cookie)[1:-1]):
        assert redact_sensitive_text(text, force=True) == text[:-len(cookie)] + "xoxd-a...6789"
        assert "Tail" not in redact_terminal_output(text, "cat out.txt") + redact_code_output(text)


@pytest.mark.parametrize("sep", ["\n", "\t", "\x1b[0m "])
@pytest.mark.parametrize("left", ["%22", r"\n", r"\u0022"])
def test_a_control_char_elsewhere_does_not_cut_a_key_after_an_escape(left, sep):
    """A control character anywhere starts the pass for split keys, which runs first: it must not mask only the key
    inside the cookie."""
    cookie = XOXD + "/fc-" + "Qw1Er2Ty3Ui4Op5As6Df" + "%2B" + "PrivateTail0123456789"
    for text, want in ((left + cookie + sep + "next line", left + "xoxd-a...6789" + sep + "next line"),
                       ("first line" + sep + left + cookie, "first line" + sep + left + "xoxd-a...6789")):
        assert redact_sensitive_text(text, force=True) == want
        assert "Tail" not in redact_terminal_output(text, "cat out.txt") + redact_code_output(text)


@pytest.mark.parametrize("keys", [("glpat-AbCd-EfGh-IjKl-MnOpQ",), ("glpat-AbCd-EfGh-IjKl-MnOpQ", KEY), (KEY, HF, "glpat-AbCd-EfGh-IjKl-MnOpQ")])
def test_keys_inside_a_word_like_match_after_a_backslash_escape_are_masked(keys):
    """``xoxd-learn-foo`` after backslash + letter is kept as a word, but its match runs on through ``%22<key>``."""
    text = r"C:\data\nxoxd-learn-foo" + "".join("%22" + key for key in keys)
    for out in (redact_sensitive_text(text, force=True), redact_terminal_output(text, "cat out.txt"), redact_code_output(text)):
        assert out.startswith(r"C:\data\nxoxd-learn-foo%22") and not any(key[8:] in out for key in keys)
