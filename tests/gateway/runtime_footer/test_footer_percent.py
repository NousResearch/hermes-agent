import pytest

from gateway.runtime_footer import format_runtime_footer


@pytest.mark.parametrize("used, label", [(0, "0%"), (1, "<1%"), (5, "<1%"), (10, "1%"), (1200, "100%")])
def test_context_usage_distinguishes_empty_from_rounded_zero(used, label):
    assert format_runtime_footer(model=None, context_tokens=used, context_length=1000,
                                 fields=["context_pct"]) == label
