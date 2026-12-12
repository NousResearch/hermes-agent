"""Regression test for #162585: unmatched literal '[' must not swallow prose into a later link."""

from plugins.platforms.slack.adapter import SlackAdapter, _standalone_format_mrkdwn


def test_unmatched_literal_bracket_does_not_swallow_later_markdown_link():
    text = (
        'Remove the instruction beginning “[Image: Studio photography strip” from the design. '
        '([Image block](https://example.com/design?node-id=4-9))'
    )
    expected = (
        'Remove the instruction beginning “[Image: Studio photography strip” from the design. '
        '(<https://example.com/design?node-id=4-9|Image block>)'
    )
    formatted = SlackAdapter.__new__(SlackAdapter).format_message(text)
    assert formatted == expected
    assert _standalone_format_mrkdwn(text) == expected
