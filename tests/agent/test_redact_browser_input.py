"""``fill_ref`` keeps being masked after the helper itself was reverted (#175792).

Sessions recorded while the helper existed still replay through this mask, so a
plain password typed into a saved ``fill_ref(...)`` call must not show in chat
(#72298's rule, applied to a helper that no longer exists).
"""
from agent.redact_browser_input import mask_typed_browser_text


def test_fill_ref_typed_value_is_masked_after_the_revert():
    out = mask_typed_browser_text("fill_ref('kfdqw', 'hunter2')")
    assert "hunter2" not in out
    assert "'***'" in out


def test_fill_ref_keyword_argument_is_masked():
    out = mask_typed_browser_text("fill_ref(ref='kfdqw', text='hunter2')")
    assert "hunter2" not in out


def test_fill_ref_reused_name_stays_masked():
    out = mask_typed_browser_text("pw = 'hunter2'\nfill_ref('kfdqw', pw)")
    assert "hunter2" not in out


def test_fill_input_masking_is_unchanged():
    out = mask_typed_browser_text("fill_input('#pass', 'hunter2')")
    assert "hunter2" not in out
    assert "'***'" in out
