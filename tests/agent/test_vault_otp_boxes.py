"""Digit-box recognition in ``build_otp_fills``.

Recharge's subscription-access widget splits the login code across four cloned
``autocomplete=one-time-code`` inputs that each declare ``maxlength="4"`` and ``size="1"`` inside a
single ``<form>``. ``classify_otp_controls`` admits them — the autocomplete token is authoritative —
but the digit-box test keyed on ``max_length == 1``, so it found no boxes at all, fell through to the
single-field branch, and wrote the whole code into box 1. The widget never completes and login cannot
finish, with no error shown: the fill still reports success.

These tests pin the accepted shape and, just as importantly, the refusals that keep the existing
single-field behaviour everywhere else. They go through the real path — an inspection dict, then
``classify_otp_controls``, then ``build_otp_fills`` — rather than constructing classified controls
directly, so a change to either step is caught here.
"""

from __future__ import annotations

from agent.vault_login_classifier import (
    LoginControl,
    build_otp_fills,
    classify_otp_controls,
)

CODE = "1234"


def inspected(index, *, max_length=None, autocomplete="one-time-code", form_index=0,
              name="", label="", type_="text"):
    """One control, described exactly as ``build_inspection_js`` reports it."""
    return LoginControl.from_dict({
        "autocomplete": autocomplete,
        "formIndex": form_index,
        "index": index,
        "label": label,
        "name": name,
        "type": type_,
        "maxLength": max_length,
    })


def fills_for(controls, code=CODE):
    """The real path: classify the inspected controls, then build the fills."""
    return build_otp_fills(classify_otp_controls(controls), code)


def values(out):
    return [fill["value"] for fill in out]


def indexes(out):
    return [fill["index"] for fill in out]


class TestClonedDigitBoxes:
    """Boxes that declare a maxlength other than 1 — the Recharge shape."""

    def test_each_box_receives_one_digit(self):
        boxes = [inspected(i, max_length=4) for i in (10, 11, 12, 13)]
        out = fills_for(boxes)
        assert values(out) == list(CODE)

    def test_the_boxes_are_filled_in_dom_order(self):
        boxes = [inspected(i, max_length=4) for i in (10, 11, 12, 13)]
        assert indexes(fills_for(boxes)) == [10, 11, 12, 13]

    def test_controls_supplied_out_of_order_are_sorted_by_dom_index(self):
        boxes = [inspected(i, max_length=4) for i in (13, 10, 12, 11)]
        out = fills_for(boxes)
        assert indexes(out) == [10, 11, 12, 13]
        assert values(out) == list(CODE)

    def test_a_six_box_widget_takes_a_six_digit_code(self):
        boxes = [inspected(i, max_length=4) for i in (0, 1, 2, 3, 4, 5)]
        out = fills_for(boxes, code="123456")
        assert values(out) == list("123456")


class TestExistingBehaviourIsUnchanged:
    """The single-field default, and the classic widget, must behave exactly as before."""

    def test_classic_single_character_boxes_still_split(self):
        boxes = [inspected(i, max_length=1) for i in (10, 11, 12, 13)]
        assert values(fills_for(boxes)) == list(CODE)

    def test_a_lone_code_field_named_like_one_takes_the_whole_code(self):
        out = fills_for([inspected(7, max_length=None, autocomplete="",
                                   name="verification_code")])
        assert values(out) == [CODE]

    def test_a_lone_maxlength_4_field_is_not_a_widget(self):
        out = fills_for([inspected(7, max_length=4)])
        assert values(out) == [CODE]

    def test_a_single_character_code_is_never_spread(self):
        out = fills_for([inspected(7, max_length=1)], code="9")
        assert values(out) == ["9"]


class TestRefusals:
    """A widget must be identified positively; a near miss never sprays digits."""

    def test_a_box_count_that_disagrees_with_the_code_is_refused(self):
        boxes = [inspected(i, max_length=4) for i in (10, 11, 12, 13)]
        out = fills_for(boxes, code="123456")
        assert len(out) == 1
        assert values(out) == ["123456"]

    def test_boxes_that_are_not_adjacent_in_the_dom_are_refused(self):
        boxes = [inspected(i, max_length=4) for i in (10, 11, 20, 21)]
        assert len(fills_for(boxes)) == 1

    def test_boxes_split_across_forms_are_refused(self):
        boxes = [inspected(10, max_length=4, form_index=0),
                 inspected(11, max_length=4, form_index=0),
                 inspected(12, max_length=4, form_index=1),
                 inspected(13, max_length=4, form_index=1)]
        assert len(fills_for(boxes)) == 1

    def test_boxes_that_are_not_clones_are_refused(self):
        boxes = [inspected(10, max_length=4), inspected(11, max_length=4),
                 inspected(12, max_length=1), inspected(13, max_length=4)]
        assert len(fills_for(boxes)) == 1

    def test_boxes_without_the_autocomplete_token_are_left_to_the_default(self):
        """A deliberate boundary: only the authoritative ``one-time-code`` token groups boxes.

        These four boxes *are* code controls — they are found by name — but nothing marks them as a
        digit widget, so the single-field default applies. Widening the grouping to guess from names
        alone is how digits end up sprayed across a page, so the narrower rule stands; this test
        pins it so a future loosening is a deliberate decision rather than an accident.
        """
        boxes = [inspected(i, max_length=4, autocomplete="", name="verification_code")
                 for i in (10, 11, 12, 13)]
        out = fills_for(boxes)
        assert len(out) == 1
        assert values(out) == [CODE]
