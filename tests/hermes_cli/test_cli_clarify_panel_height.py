"""Batch clarify panel stays inside the viewport so choices remain selectable.

The panel is an unsized Window. HSplit clips the tail, and the active
question's choices are that tail. A short terminal must still contain every
choice; a tall one must keep the full question text.
"""

import itertools
import shutil
from types import SimpleNamespace
from unittest.mock import patch

from cli import HermesCLI
from hermes_cli.cli_tui_mixin import clarify_panel_overflows


def _make_cli(questions, answers, choices, active):
    cli = HermesCLI.__new__(HermesCLI)
    cli._clarify_freetext = False
    cli._clarify_state = {
        "questions": [
            {"qid": f"q{i}", "question": question} for i, question in enumerate(questions)
        ],
        "answers": answers,
        "answer_meta": {},
        "active": active,
        "choices": list(choices),
        "selected": 0,
        "multi_select": False,
    }
    return cli


def _rendered(cli, columns, lines):
    size = shutil.os.terminal_size((columns, lines))
    with patch("hermes_cli.cli_tui_mixin.shutil.get_terminal_size", return_value=size):
        fragments = cli._get_clarify_display_fragments()
    return "".join(text for _style, text in fragments)


_QUESTION = ("Storage boundary for the signed graph. " * 12).strip()


class TestClarifyBatchPanelHeight:
    def test_short_terminal_keeps_active_choices_inside_the_viewport(self):
        cli = _make_cli(
            [_QUESTION, _QUESTION, _QUESTION + " ACTIVE_QUESTION_TAIL"],
            {"q0": "locked answer " * 20, "q1": "locked answer " * 20},
            ["CHOICE_ALPHA_TOKEN keep the graph", "CHOICE_BETA_TOKEN replace it"],
            active=2,
        )
        lines = 24
        rendered = _rendered(cli, 100, lines)
        available = lines - 6  # _PANEL_RESERVED_BELOW
        assert rendered.count("\n") <= available
        assert "CHOICE_ALPHA_TOKEN" in rendered
        assert "CHOICE_BETA_TOKEN" in rendered

    def test_tall_terminal_keeps_the_full_active_question(self):
        cli = _make_cli(
            [_QUESTION, _QUESTION, _QUESTION + " ACTIVE_QUESTION_TAIL"],
            {"q0": "short", "q1": "short"},
            ["CHOICE_ALPHA_TOKEN keep the graph"],
            active=2,
        )
        rendered = _rendered(cli, 100, 80)
        assert "ACTIVE_QUESTION_TAIL" in rendered
        assert "CHOICE_ALPHA_TOKEN" in rendered

    def test_selected_choice_stays_visible_when_choices_overflow(self):
        cli = _make_cli(
            [_QUESTION, _QUESTION],
            {},
            [f"CHOICE_{i}_TOKEN " + "long label " * 12 for i in range(4)],
            active=1,
        )
        cli._clarify_state["selected"] = 3
        lines = 16
        rendered = _rendered(cli, 100, lines)
        assert rendered.count("\n") <= lines - 6  # _PANEL_RESERVED_BELOW
        assert "CHOICE_3_TOKEN" in rendered

    def test_question_the_panel_must_cut_is_printed_in_full_above_it(self):
        plan = "FIRST_STEP check the disk. " + "Then move the next folder. " * 32
        question = {"qid": "q0", "question": plan, "choices": ["Approve", "Change it"]}
        cli = _make_cli([plan], {}, question["choices"], active=0)
        assert "FIRST_STEP" not in _rendered(cli, 80, 24)

        cli._clarify_line = SimpleNamespace(show=lambda *_args: True)
        cli._ring_bell = lambda **_kwargs: None
        cli._paint_now = lambda: None
        cli._poll_modal_queue = lambda *_args: None
        for lines, printed in ((24, True), (80, False)):
            size = shutil.os.terminal_size((80, lines))
            with patch("shutil.get_terminal_size", return_value=size), patch("cli._cprint") as out:
                cli._clarify_panel([question], ticket=None)
            assert (plan in "".join(str(c.args[0]) for c in out.call_args_list)) is printed

    def test_a_question_the_panel_cuts_is_always_flagged(self):
        """Whatever the size, the overflow check never says "fits" when the panel drops the opening words."""
        cut = 0
        choice_sets = ([], ["keep the signed graph in this store"] * 4, ["keep it", "drop the signed graph and build it again tomorrow"])
        for columns, words, count, multi, choices in itertools.product(
            (50, 60, 80), range(5, 130), (1, 3), (False, True), choice_sets):
            asked = [{"qid": f"q{i}", "question": f"START{i} " + "word " * words, "choices": choices} for i in range(count)]
            for active in sorted({0, count - 1}):
                cli = _make_cli([q["question"] for q in asked], {f"q{i}": [*choices, "yes"][-2:][0] for i in range(active)}, choices, active)
                cli._clarify_state["multi_select"], cli._clarify_state["selected_indices"] = multi, set()
                if f"START{active}" in _rendered(cli, columns, 24):
                    continue
                cut += 1
                size = shutil.os.terminal_size((columns, 24))
                with patch("hermes_cli.cli_tui_mixin.shutil.get_terminal_size", return_value=size):
                    assert clarify_panel_overflows(asked), (columns, words, count, multi, choices, active)
        assert cut
