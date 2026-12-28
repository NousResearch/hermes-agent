"""The quote-preserving normalization keeps every character it does not normalize, once."""
from approval.detection.quote_preserving import normalize_preserving_quotes


def test_a_mis_nested_substitution_is_not_copied_twice():
    # The closer found for a quoted `$(` can lie past the end of the substitution around it.
    command = '$("$(")")$IFS end'
    assert normalize_preserving_quotes(command) == command
