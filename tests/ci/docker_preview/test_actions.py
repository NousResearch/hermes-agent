"""Step I/O: outputs cannot be smuggled through a newline; annotations are escaped."""
import pytest

from scripts.ci.docker_preview import actions
from tests.ci.docker_preview.fakes import read_outputs


def test_outputs_are_appended_as_key_value_lines(tmp_path):
    out = tmp_path / "out"
    out.write_text("earlier=1\n", encoding="utf-8")

    actions.write_outputs({"GITHUB_OUTPUT": str(out)}, {"pr": "1234", "empty": ""})
    actions.write_outputs({"GITHUB_OUTPUT": str(out)}, {"next": "x"})

    assert out.read_text(encoding="utf-8") == "earlier=1\npr=1234\nempty=\nnext=x\n"
    assert read_outputs(out) == {"earlier": "1", "pr": "1234", "empty": "", "next": "x"}


@pytest.mark.parametrize(("key", "value"), [("pr", "1\ninjected=2"), ("pr", "1\rinjected=2"), ("p\nr", "1"), ("p=r", "1"), ("", "1")])
def test_an_output_that_would_inject_another_is_refused(tmp_path, key, value):
    out = tmp_path / "out"

    with pytest.raises(ValueError):
        actions.write_outputs({"GITHUB_OUTPUT": str(out)}, {key: value})
    assert read_outputs(out) == {}


def test_outputs_without_github_output_fail(tmp_path):
    with pytest.raises(RuntimeError):
        actions.write_outputs({}, {"pr": "1"})


def test_annotation_escapes_data_and_properties(capsys):
    actions.annotate("error", "a: b, c", "50% done\nnext line\r")

    assert capsys.readouterr().out == "::error title=a%3A b%2C c::50%25 done%0Anext line%0D\n"


def test_summary_is_appended_when_the_step_has_one(tmp_path):
    summary = tmp_path / "summary.md"

    actions.append_summary({"GITHUB_STEP_SUMMARY": str(summary)}, "one")
    actions.append_summary({"GITHUB_STEP_SUMMARY": str(summary)}, "two")
    actions.append_summary({}, "nowhere")

    assert summary.exists()
    assert summary.read_text(encoding="utf-8") == "one\ntwo\n"
