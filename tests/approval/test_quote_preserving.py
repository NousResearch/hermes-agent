"""The quote-preserving normalization keeps every character it does not normalize, once."""
from approval.detection.patterns import _iter_shell_command_word_spans
from approval.detection.quote_preserving import normalize_preserving_quotes
from approval.detection.variant_passes import command_word_variants


def test_a_mis_nested_substitution_is_not_copied_twice():
    # The closer found for a quoted `$(` can lie past the end of the substitution around it.
    command = '$("$(")")$IFS end'
    assert normalize_preserving_quotes(command) == command


def test_a_command_start_inside_a_replaced_word_is_not_spliced_again():
    command = '"$(a'
    assert list(command_word_variants(command, _iter_shell_command_word_spans(command))) == ["$(a", "$(a"]
